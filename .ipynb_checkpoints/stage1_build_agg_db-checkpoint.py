# 主脚本：读CSV→清洗→编码→累计到SQLite，可断点续跑
# -*- coding: utf-8 -*-
import os
import math
import pandas as pd
import numpy as np
from tqdm import tqdm
import time
from config import STAGE1_DONE_LOG
from logger_utils import append_csv_done

from config import (
    DATA_DIR, CSV_FILES, AGG_DB_PATH,
    MODEL_NAME, MAX_LENGTH, BATCH_SIZE, CHUNK_SIZE,
    USE_LIKE_WEIGHT, LIKE_WEIGHT_ALPHA,
)
from text_cleaning import clean_weibo_text
from bert_embedder import BertMeanPoolEncoder
from agg_store_sqlite import UserAggStore

def like_weight(like_num) -> float:
    if not USE_LIKE_WEIGHT:
        return 1.0
    try:
        x = float(like_num)
    except Exception:
        x = 0.0
    # 1 + alpha * log(1+like)
    return 1.0 + LIKE_WEIGHT_ALPHA * math.log1p(max(0.0, x))

def build_agg_db():
    encoder = BertMeanPoolEncoder(MODEL_NAME, max_length=MAX_LENGTH)
    dim = encoder.model.config.hidden_size
    store = UserAggStore(AGG_DB_PATH, dim=dim)

    print(f"[INFO] device={encoder.device}, dim={dim}")
    print(f"[INFO] agg_db={AGG_DB_PATH}")

    for i, fname in enumerate(CSV_FILES, start=1):
        fpath = os.path.join(DATA_DIR, fname)
        if not os.path.exists(fpath):
            print(f"[WARN] missing file: {fpath}, skip")
            continue

        t0 = time.time()  # ✅ 计时：每个CSV开始

        rows_done = store.get_rows_done(fname)
        total_rows = None

        # 为了进度条更准确，先粗略估行数（可选，慢一点）
        try:
            with open(fpath, "rb") as f:
                total_rows = sum(1 for _ in f) - 1  # 减 header
        except Exception:
            total_rows = None

        desc = f"[{fname}]"
        pbar = tqdm(total=total_rows, initial=rows_done if total_rows else 0, desc=desc, unit="rows")

        reader = pd.read_csv(
            fpath,
            chunksize=CHUNK_SIZE,
            dtype={"user_id": str},
            usecols=["user_id", "content", "like_num"],
            encoding="utf-8",
            on_bad_lines="skip",
        )

        seen_rows = 0
        for chunk in reader:
            chunk_rows = len(chunk)

            if seen_rows + chunk_rows <= rows_done:
                seen_rows += chunk_rows
                if total_rows:
                    pbar.update(chunk_rows)
                continue

            if seen_rows < rows_done < seen_rows + chunk_rows:
                start = rows_done - seen_rows
                chunk = chunk.iloc[start:].copy()
                chunk_rows = len(chunk)
                seen_rows = rows_done
            else:
                seen_rows += chunk_rows

            texts = [clean_weibo_text(x) for x in chunk["content"].tolist()]
            user_ids = chunk["user_id"].astype(str).tolist()
            likes = chunk["like_num"].tolist()

            keep = [(u, t, l) for (u, t, l) in zip(user_ids, texts, likes) if t]
            if not keep:
                store.set_rows_done(fname, store.get_rows_done(fname) + chunk_rows)
                if total_rows:
                    pbar.update(chunk_rows)
                continue

            user_ids, texts, likes = zip(*keep)
            user_ids = list(user_ids)
            texts = list(texts)
            likes = list(likes)

            vecs = encoder.encode(texts, batch_size=BATCH_SIZE)

            batch_updates = {}
            for u, v, lk in zip(user_ids, vecs, likes):
                w = like_weight(lk)
                if u not in batch_updates:
                    batch_updates[u] = (v.copy(), 1, (v * w).copy(), float(w))
                else:
                    sum_add, c_add, wsum_add, wc_add = batch_updates[u]
                    sum_add += v
                    c_add += 1
                    wsum_add += v * w
                    wc_add += float(w)
                    batch_updates[u] = (sum_add, c_add, wsum_add, wc_add)

            store.upsert_batch(batch_updates)

            new_done = store.get_rows_done(fname) + chunk_rows
            store.set_rows_done(fname, new_done)

            if total_rows:
                pbar.update(chunk_rows)

        pbar.close()

        # ✅ 每个CSV完成后，写入完成日志
        final_done = store.get_rows_done(fname)
        elapsed = time.time() - t0
        append_csv_done(
            log_path=STAGE1_DONE_LOG,
            idx=i,
            total=len(CSV_FILES),
            fname=fname,
            rows_done=final_done,
            note=f"elapsed_sec={elapsed:.1f}"
        )
        print(f"[LOG] {fname} done -> {STAGE1_DONE_LOG}")


if __name__ == "__main__":
    build_agg_db()
