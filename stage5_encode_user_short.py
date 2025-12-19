# -*- coding: utf-8 -*-
"""
Stage5: 构建短期用户向量 v_short

输入：
- artifacts/cleaned_user/<user_id>_clean.csv（必须包含 content_clean）
- 时间列：默认自动猜测（完整日期/日期/created_at/crawl_time/时间/time）

输出：
- artifacts/user_vector_stage5_short/<uid>_vshort.npy
- artifacts/user_vector_stage5_short/<uid>_vshort_meta.json
"""

# ============================================================
# 参数设置区（消融实验友好：优先改这里）
# ============================================================

# --- 短期窗口 ---
RECENT_DAYS = 7          # 最近多少天（以窗口内最新 dt 为参考）
RECENT_POSTS = 50        # 最多取最近多少条（0 表示不限制）
MIN_POSTS = 10           # 少于该数量则不生成 v_short（meta 里写原因）

# --- 时间列（留空则自动猜测） ---
TIME_COL = ""            # 例如 "完整日期"；留空则从候选列自动选择

# --- 编码与聚合 ---
BATCH_SIZE = 256
USE_TIME_DECAY = False   # 是否对短期微博做时间衰减加权平均
TAU_DAYS = 3.0           # 时间衰减 tau（天），越小越偏向最新
L2_NORMALIZE = True      # 输出向量是否做 L2 归一化（推荐 True）

# ============================================================
# 下面通常不需要动
# ============================================================

import os
import json
import argparse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from config import PROJECT_ROOT, DEFAULT_USER_ID, MODEL_NAME, MAX_LENGTH
from bert_embedder import BertMeanPoolEncoder


# ---------- 路径 ----------
IN_DIR = os.path.join(PROJECT_ROOT, "artifacts", "cleaned_user")
OUT_DIR = os.path.join(PROJECT_ROOT, "artifacts", "user_vector_stage5_short")
os.makedirs(OUT_DIR, exist_ok=True)


# ---------- 时间列选择与解析 ----------
def pick_time_col(df: pd.DataFrame) -> str:
    for c in ["完整日期", "日期", "created_at", "crawl_time", "时间", "time"]:
        if c in df.columns:
            return c
    raise RuntimeError(
        "找不到时间列（尝试了: 完整日期/日期/created_at/crawl_time/时间/time），"
        f"现有列={list(df.columns)}"
    )


def parse_time_series(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    epoch_mask = s.str.match(r"^\d{10}(\.\d+)?$")
    out = pd.to_datetime(pd.Series([pd.NaT] * len(s)))

    if epoch_mask.any():
        out.loc[epoch_mask] = pd.to_datetime(s[epoch_mask].astype(float), unit="s", errors="coerce")

    rest = ~epoch_mask
    out.loc[rest] = pd.to_datetime(s[rest], errors="coerce")
    return out


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x)
    return x / max(float(n), eps)


# ---------- 短期窗口选择 ----------
def select_recent_texts(
    df: pd.DataFrame,
    recent_days: int,
    recent_posts: int,
    min_posts: int,
    time_col: str | None = None,
):
    if "content_clean" not in df.columns:
        raise RuntimeError("输入 CSV 缺少 content_clean（请先跑 clean_crawled_user_csv.py）")

    if time_col is None:
        time_col = pick_time_col(df)

    dt = parse_time_series(df[time_col])
    df2 = df.copy()
    df2["_dt"] = dt

    texts = df2["content_clean"].astype(str).map(str.strip)
    df2["_text"] = texts
    df2 = df2[(df2["_text"] != "") & (df2["_dt"].notna())].copy()

    if df2.empty:
        return [], [], {"time_col": time_col, "reason": "no_valid_dt_or_text"}

    # 以最新时间为 reference（更稳）
    t_max = df2["_dt"].max()
    t_min = t_max - timedelta(days=int(recent_days))
    df2 = df2[df2["_dt"] >= t_min].copy()

    if df2.empty:
        return [], [], {
            "time_col": time_col,
            "t_max": str(t_max),
            "t_min": str(t_min),
            "reason": "no_posts_in_recent_days",
        }

    df2 = df2.sort_values("_dt", ascending=False)
    if recent_posts > 0:
        df2 = df2.head(int(recent_posts)).copy()

    if len(df2) < int(min_posts):
        return [], [], {
            "time_col": time_col,
            "t_max": str(t_max),
            "t_min": str(t_min),
            "num_in_window": int(len(df2)),
            "reason": f"too_few_posts(<{min_posts})",
        }

    return (
        df2["_text"].tolist(),
        df2["_dt"].tolist(),
        {
            "time_col": time_col,
            "t_max": str(t_max),
            "t_min": str(t_min),
            "num_posts": int(len(df2)),
        },
    )


def build_time_decay_weights(times, tau_days: float) -> np.ndarray:
    if not times:
        return np.array([], dtype=np.float32)
    t0 = max(times)
    deltas = np.array([(t0 - t).total_seconds() / 86400.0 for t in times], dtype=np.float32)
    tau = max(float(tau_days), 1e-6)
    return np.exp(-deltas / tau).astype(np.float32)


def main():
    # CLI 仅用于覆盖“参数设置区”的默认值
    ap = argparse.ArgumentParser()
    ap.add_argument("--user_id", type=str, default=DEFAULT_USER_ID)

    ap.add_argument("--recent_days", type=int, default=RECENT_DAYS)
    ap.add_argument("--recent_posts", type=int, default=RECENT_POSTS)
    ap.add_argument("--min_posts", type=int, default=MIN_POSTS)
    ap.add_argument("--time_col", type=str, default=TIME_COL)

    ap.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    ap.add_argument("--use_time_decay", action="store_true", default=USE_TIME_DECAY)
    ap.add_argument("--tau_days", type=float, default=TAU_DAYS)
    ap.add_argument("--l2_normalize", action="store_true", default=L2_NORMALIZE)

    args = ap.parse_args()

    uid = args.user_id
    in_path = os.path.join(IN_DIR, f"{uid}_clean.csv")
    if not os.path.exists(in_path):
        raise RuntimeError(f"找不到输入文件：{in_path}")

    df = pd.read_csv(in_path, dtype=str, on_bad_lines="skip", encoding="utf-8", sep=None, engine="python")

    time_col = args.time_col.strip() or None
    texts, times, sel_meta = select_recent_texts(
        df,
        recent_days=args.recent_days,
        recent_posts=args.recent_posts,
        min_posts=args.min_posts,
        time_col=time_col,
    )

    out_vec_path = os.path.join(OUT_DIR, f"{uid}_vshort.npy")
    out_meta_path = os.path.join(OUT_DIR, f"{uid}_vshort_meta.json")

    meta = {
        "stage": "stage5_vshort",
        "user_id": uid,
        "model": MODEL_NAME,
        "max_length": int(MAX_LENGTH),
        "pooling": "mean_masked",
        "recent_days": int(args.recent_days),
        "recent_posts": int(args.recent_posts),
        "min_posts": int(args.min_posts),
        "use_time_decay": bool(args.use_time_decay),
        "tau_days": float(args.tau_days),
        "batch_size": int(args.batch_size),
        "l2_normalize": bool(args.l2_normalize),
        "selected": sel_meta,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if not texts:
        with open(out_meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"[WARN] v_short not built. meta -> {out_meta_path}")
        return

    encoder = BertMeanPoolEncoder(MODEL_NAME, max_length=int(MAX_LENGTH))
    print(f"[INFO] device={encoder.device}, encode_posts={len(texts)}")

    vecs = encoder.encode(texts, batch_size=int(args.batch_size))  # (N, dim)

    if args.use_time_decay:
        w = build_time_decay_weights(times, tau_days=float(args.tau_days))  # (N,)
        w = w / max(float(w.sum()), 1e-12)
        v_short = (vecs * w.reshape(-1, 1)).sum(axis=0)
        meta["agg"] = "time_decay_weighted_mean"
    else:
        v_short = vecs.mean(axis=0)
        meta["agg"] = "mean"

    v_short = v_short.astype(np.float32).reshape(-1)
    if args.l2_normalize:
        v_short = l2_normalize(v_short).astype(np.float32)

    meta["dim"] = int(v_short.shape[0])

    np.save(out_vec_path, v_short)
    with open(out_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[DONE] v_short -> {out_vec_path}")
    print(f"[DONE] meta   -> {out_meta_path}")


if __name__ == "__main__":
    main()
