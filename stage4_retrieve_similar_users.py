# -*- coding: utf-8 -*-
"""
Stage4: 用 Stage3 得到的单用户向量，在离线用户向量库中检索 TopK 相似用户（余弦相似度）
- 使用 np.memmap / mmap_mode 方式读取 631万用户向量，避免爆内存
- 分块计算，支持大规模
输出:
- artifacts/user_vector_stage3/topk_similar_users_6960577067.json
"""

import os
import json
import numpy as np
from tqdm import tqdm

from config import PROJECT_ROOT

# 路径
USER_VEC_PATH = os.path.join(PROJECT_ROOT, "artifacts", "user_vector_stage3", "6960577067_vector.npy")
DB_VEC_PATH = os.path.join(PROJECT_ROOT, "artifacts", "user_profile_offline", "user_vectors.npy")
DB_IDS_PATH = os.path.join(PROJECT_ROOT, "artifacts", "user_profile_offline", "user_ids.txt")
OUT_PATH = os.path.join(PROJECT_ROOT, "artifacts", "user_vector_stage3", "topk_similar_users_6960577067.json")

TOPK = 50
CHUNK_USERS = 200_000  # 每次处理多少用户（RTX5090 + 32GB RAM 环境下很稳；想更快可增大）

def l2_normalize(v: np.ndarray, eps=1e-12) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / (n + eps) 

def main():
    q = np.load(USER_VEC_PATH).astype(np.float32)
    q = l2_normalize(q)

    db = np.load(DB_VEC_PATH, mmap_mode="r")  # shape: (N, 768)
    N, D = db.shape
    assert D == q.shape[0], f"dim mismatch: db={D}, q={q.shape[0]}"

    # 维护一个 topk 小根堆的等价结构：用数组保存当前 topk 的分数和索引
    top_scores = np.full((TOPK,), -1e9, dtype=np.float32)
    top_idx = np.full((TOPK,), -1, dtype=np.int64)

    # 分块计算余弦相似度：cos(a,b)=a·b (前提是都归一化)
    # 为了避免每块都归一化成本太大：这里对块向量做快速归一化
    for start in tqdm(range(0, N, CHUNK_USERS), desc="retrieval"):
        end = min(N, start + CHUNK_USERS)
        block = np.array(db[start:end], dtype=np.float32, copy=False)  # (M, D)

        # 归一化 block
        norms = np.linalg.norm(block, axis=1, keepdims=True) + 1e-12
        block = block / norms

        # dot 得到余弦相似度
        scores = block @ q  # (M,)

        # 取块内 topk
        if scores.shape[0] > TOPK:
            idx_part = np.argpartition(scores, -TOPK)[-TOPK:]
        else:
            idx_part = np.arange(scores.shape[0])
        blk_scores = scores[idx_part]
        blk_idx = idx_part + start

        # 合并进全局 topk
        merged_scores = np.concatenate([top_scores, blk_scores.astype(np.float32)])
        merged_idx = np.concatenate([top_idx, blk_idx.astype(np.int64)])

        keep = np.argpartition(merged_scores, -TOPK)[-TOPK:]
        top_scores = merged_scores[keep]
        top_idx = merged_idx[keep]

    # 排序输出
    order = np.argsort(-top_scores)
    top_scores = top_scores[order]
    top_idx = top_idx[order]

    # 取对应 user_id（只读 topk 行，避免把 ids 全读进内存）
    # 这里简单做一次全读也行（631万行文本大概几百MB），但我仍然用“按需读”写法
    need = set(int(i) for i in top_idx.tolist() if i >= 0)
    idx_to_uid = {}

    with open(DB_IDS_PATH, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in need:
                idx_to_uid[i] = line.strip()
            if len(idx_to_uid) == len(need):
                break

    results = []
    for score, idx in zip(top_scores.tolist(), top_idx.tolist()):
        uid = idx_to_uid.get(int(idx), None)
        results.append({"rank": len(results)+1, "user_index": int(idx), "user_id": uid, "cosine": float(score)})

    out = {
        "query_user_id": "6960577067",
        "topk": TOPK,
        "db_size": int(N),
        "dim": int(D),
        "results": results,
    }

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[DONE] saved -> {OUT_PATH}")
    print("[HINT] 你可以用 results 里 rank=1..10 的 user_id 做案例分析/解释性展示")

if __name__ == "__main__":
    main()
