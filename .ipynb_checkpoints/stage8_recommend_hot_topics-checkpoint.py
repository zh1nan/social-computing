# -*- coding: utf-8 -*-
"""
Stage8: 热点推荐（融合用户向量 v_fused vs 热点向量）

- 默认从 config.DEFAULT_USER_ID 读取 user_id
- 也支持命令行 --user_id 覆盖
- 热点向量做缓存：同一 update_time 不重复编码
"""

import os
import re
import json
import argparse
from datetime import datetime
import numpy as np
from tqdm import tqdm
import torch
from transformers import BertTokenizer, BertModel
from config import PROJECT_ROOT, MODEL_NAME, MAX_LENGTH, DEFAULT_USER_ID

# ===== 路径 =====
HOT_JSON_PATH = os.path.join(PROJECT_ROOT, "artifacts", "hot_data", "weibo_hot_list.json")

# 改：用户向量来源从 stage3 -> stage7（融合向量）
USER_VEC_DIR = os.path.join(PROJECT_ROOT, "artifacts", "user_vector_stage7_fused")

# 改：输出目录从 reco_stage5 -> reco_stage8
OUT_DIR = os.path.join(PROJECT_ROOT, "artifacts", "reco_stage8")
os.makedirs(OUT_DIR, exist_ok=True)

DEFAULT_TOPK = 10
DEFAULT_BATCH = 256


def safe_name(s: str) -> str:
    s = str(s)
    s = re.sub(r"[^\w\-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "unknown"


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, eps)


def load_user_vector(user_id: str) -> np.ndarray:
    # ✅ 改：默认读取融合向量 <uid>_vfused.npy
    path = os.path.join(USER_VEC_DIR, f"{user_id}_vfused.npy")
    if not os.path.exists(path):
        raise RuntimeError(
            f"找不到融合用户向量：{path}（请先跑 stage7_fuse_long_short.py）"
        )
    v = np.load(path).astype(np.float32).reshape(-1)
    return v


def load_hot_json(path: str):
    if not os.path.exists(path):
        raise RuntimeError(f"找不到热点文件：{path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    hot_list = data.get("list", [])
    update_time = data.get("update_time", "")
    hot_type = data.get("type", "weibo")
    return hot_type, update_time, hot_list


def load_bert():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = BertModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()
    return tokenizer, model, device


@torch.no_grad()
def encode_texts(texts, tokenizer, model, device, max_length: int, batch_size: int):
    vecs_all = []
    for i in tqdm(range(0, len(texts), batch_size), desc="BERT encode hot", unit="batch"):
        batch = texts[i:i + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        out = model(**encoded)

        last_hidden = out.last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1)

        masked = last_hidden * mask
        summed = masked.sum(dim=1)
        counts = mask.sum(dim=1)
        vec = summed / torch.clamp(counts, min=1e-9)

        vecs_all.append(vec.detach().cpu().numpy())

    return np.vstack(vecs_all).astype(np.float32)


def build_or_load_hot_cache(hot_type: str, update_time: str, hot_list: list,
                            tokenizer, model, device,
                            max_length: int, batch_size: int):
    update_safe = safe_name(update_time if update_time else "no_time")
    cache_prefix = f"cache_{hot_type}_hot_{update_safe}"

    cache_vec_path = os.path.join(OUT_DIR, f"{cache_prefix}_vectors.npy")
    cache_meta_path = os.path.join(OUT_DIR, f"{cache_prefix}_meta.json")

    if os.path.exists(cache_vec_path) and os.path.exists(cache_meta_path):
        with open(cache_meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        vecs = np.load(cache_vec_path).astype(np.float32)
        return meta, vecs, cache_vec_path, cache_meta_path, True

    titles = []
    metas = []
    for item in hot_list:
        title = str(item.get("title", "")).strip()
        if not title:
            continue
        titles.append(title)
        metas.append({
            "index": item.get("index", None),
            "title": title,
            "url": item.get("url", ""),
            "hot_value": item.get("hot_value", ""),
            "extra": item.get("extra", {}),
        })

    if not titles:
        raise RuntimeError("热点列表为空或没有有效 title")

    vecs = encode_texts(titles, tokenizer, model, device, max_length=max_length, batch_size=batch_size)
    vecs = l2_normalize(vecs, axis=1)

    meta = {
        "type": hot_type,
        "update_time": update_time,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "count": int(len(metas)),
        "model": MODEL_NAME,
        "max_length": int(max_length),
        "batch_size": int(batch_size),
        "items": metas,
    }

    np.save(cache_vec_path, vecs)
    with open(cache_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return meta, vecs, cache_vec_path, cache_meta_path, False


def recommend(user_vec: np.ndarray, hot_vecs: np.ndarray, meta: dict, topk: int):
    u = l2_normalize(user_vec.astype(np.float32).reshape(1, -1), axis=1)
    sims = (hot_vecs @ u.T).reshape(-1)

    k = min(topk, len(sims))
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]

    items = meta["items"]
    recs = []
    for rank, i in enumerate(idx, start=1):
        it = items[int(i)]
        recs.append({
            "rank": rank,
            "score": float(sims[int(i)]),
            "index": it.get("index", None),
            "title": it.get("title", ""),
            "hot_value": it.get("hot_value", ""),
            "url": it.get("url", ""),
        })
    return recs


def save_outputs(user_id: str, hot_type: str, update_time: str, recs: list):
    update_safe = safe_name(update_time if update_time else "no_time")
    out_json = os.path.join(OUT_DIR, f"{user_id}_{hot_type}_top{len(recs)}_{update_safe}.json")
    out_csv = os.path.join(OUT_DIR, f"{user_id}_{hot_type}_top{len(recs)}_{update_safe}.csv")

    payload = {
        "user_id": user_id,
        "type": hot_type,
        "update_time": update_time,
        "topk": len(recs),
        "results": recs,
        "user_vector_source": "stage7_fused",  # ✅ 新增：方便追溯
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    import csv
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rank", "score", "index", "title", "hot_value", "url"])
        w.writeheader()
        for r in recs:
            w.writerow(r)

    return out_json, out_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user_id", type=str, default=DEFAULT_USER_ID,
                    help="目标用户ID（默认来自 config.DEFAULT_USER_ID）")
    ap.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    ap.add_argument("--batch_size", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--max_length", type=int, default=MAX_LENGTH)
    ap.add_argument("--hot_json", type=str, default=HOT_JSON_PATH)
    args = ap.parse_args()

    user_id = args.user_id
    print(f"[INFO] user_id={user_id}")
    print(f"[INFO] hot_json={args.hot_json}")

    user_vec = load_user_vector(user_id)
    hot_type, update_time, hot_list = load_hot_json(args.hot_json)

    tokenizer, model, device = load_bert()
    print(f"[INFO] device={device}, model={MODEL_NAME}, max_length={args.max_length}, batch={args.batch_size}")
    print(f"[INFO] hot_type={hot_type}, update_time={update_time}, hot_count={len(hot_list)}")

    meta, hot_vecs, cache_vec_path, cache_meta_path, hit_cache = build_or_load_hot_cache(
        hot_type, update_time, hot_list,
        tokenizer, model, device,
        max_length=args.max_length, batch_size=args.batch_size
    )

    print(f"[INFO] cache={'HIT' if hit_cache else 'BUILT'} -> {cache_vec_path}")

    recs = recommend(user_vec, hot_vecs, meta, topk=args.topk)

    out_json, out_csv = save_outputs(user_id, hot_type, update_time, recs)
    print(f"[DONE] Top{len(recs)} saved:")
    print(f" - {out_json}")
    print(f" - {out_csv}")

    print("\n=== Top Recommendations ===")
    for r in recs:
        print(f"[{r['rank']:>2}] score={r['score']:.4f}  {r['title']}  (hot={r['hot_value']})")


if __name__ == "__main__":
    main()
