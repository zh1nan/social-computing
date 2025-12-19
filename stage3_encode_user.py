# -*- coding: utf-8 -*-
"""
Stage3: 使用 BERT 将单个用户的 content_clean 编码为用户向量
功能特性:
只读 artifacts/cleaned_user/*.csv
只用 content_clean
"""
import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from transformers import BertTokenizer, BertModel

from config import PROJECT_ROOT

# ===================== 路径配置 =====================
IN_DIR = os.path.join(PROJECT_ROOT, "artifacts", "cleaned_user")
OUT_DIR = os.path.join(PROJECT_ROOT, "artifacts", "user_vector_stage3")
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_NAME = "bert-base-chinese"
MAX_LENGTH = 256
BATCH_SIZE = 128
# ===================================================


def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = BertModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()
    return tokenizer, model, device


@torch.no_grad()
def encode_texts(texts, tokenizer, model, device):
    all_vecs = []

    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="BERT encoding"):
        batch = texts[i:i + BATCH_SIZE]

        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        encoded = {k: v.to(device) for k, v in encoded.items()}
        outputs = model(**encoded)

        # Mean Pooling（masked）
        last_hidden = outputs.last_hidden_state  # (B, L, H)
        mask = encoded["attention_mask"].unsqueeze(-1)  # (B, L, 1)

        masked = last_hidden * mask
        summed = masked.sum(dim=1)
        counts = mask.sum(dim=1)

        vecs = summed / counts
        all_vecs.append(vecs.cpu().numpy())

    return np.vstack(all_vecs)


def main():
    files = [f for f in os.listdir(IN_DIR) if f.endswith("_clean.csv")]
    if not files:
        raise RuntimeError("未找到 cleaned_user csv 文件")

    tokenizer, model, device = load_model()
    print(f"[INFO] device = {device}")

    for fname in files:
        fpath = os.path.join(IN_DIR, fname)
        print(f"\n[INFO] Processing {fname}")

        df = pd.read_csv(fpath)
        if "content_clean" not in df.columns:
            print(f"[WARN] {fname} 没有 content_clean，跳过")
            continue

        texts = (
            df["content_clean"]
            .astype(str)
            .map(str.strip)
            .tolist()
        )
        texts = [t for t in texts if t]

        if not texts:
            print(f"[WARN] {fname} 没有有效文本")
            continue

        # 编码每条微博
        post_vecs = encode_texts(texts, tokenizer, model, device)

        # 用户向量：Mean Pooling
        user_vec = post_vecs.mean(axis=0)

        user_id = fname.replace("_clean.csv", "")
        npy_path = os.path.join(OUT_DIR, f"{user_id}_vector.npy")
        meta_path = os.path.join(OUT_DIR, f"{user_id}_meta.json")

        np.save(npy_path, user_vec)

        meta = {
            "user_id": user_id,
            "num_posts": len(texts),
            "dim": int(user_vec.shape[0]),
            "model": MODEL_NAME,
            "pooling": "mean",
            "source": "content_clean"
        }

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print(f"[DONE] user={user_id}, posts={len(texts)}, saved -> {npy_path}")

    print("\n[STAGE3 DONE] 用户向量已生成")


if __name__ == "__main__":
    main()
