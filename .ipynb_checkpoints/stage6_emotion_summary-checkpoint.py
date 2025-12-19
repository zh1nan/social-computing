# -*- coding: utf-8 -*-
"""
Stage6: 生成用户近期情绪摘要（结构化 JSON）

输入：
- artifacts/cleaned_user/<user_id>_clean.csv（必须包含 content_clean）
- 时间列：自动识别（完整日期/日期/created_at/crawl_time/时间/time）

输出：
- artifacts/user_emotion_stage6/<uid>_emotion.json
"""

# ============================================================
# 参数设置区（优先改这里，消融实验友好）
# ============================================================

# --- 近期窗口 ---
RECENT_DAYS = 3          # 最近多少天（以窗口内最新 dt 为参考）
RECENT_POSTS = 80        # 最多取最近多少条（0 表示不限制）
MIN_POSTS = 8            # 少于该数量也照样输出，但会标记 reason（你也可改成直接不做）

# --- 情感模型（HuggingFace transformers）---
# 你可以换成自己喜欢的中文情感模型名。要求：sequence classification，最好输出 3 类（正/中/负）
SENTIMENT_MODEL = "bardsai/finance-sentiment-zh-fast"  # 默认先给一个“可跑”的；建议你后续换三分类
USE_PIPELINE = True      # True: 用 transformers.pipeline；False: 走 AutoModel 手动推理（这里先实现 pipeline 版）

# --- 标签映射（把模型输出映射为 pos/neu/neg）---
# 不同模型 label 可能是 "LABEL_0" / "positive" / "neg" 等
# 你需要根据实际模型输出稍微改一下这个映射（第一次跑会在 meta 里记录原始 label）
LABEL_MAP = {
    "positive": "pos",
    "neutral": "neu",
    "negative": "neg",
}

# --- 输出代表性样本 ---
TOPK_EXTREME = 3         # 额外输出整体“最极端”的 K 条（按置信度/边际）
SNIPPET_MAX_CHARS = 120  # 文本片段截断长度

# ============================================================
# 通常不需要动
# ============================================================

import os
import json
import argparse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from config import PROJECT_ROOT, DEFAULT_USER_ID

OUT_DIR = os.path.join(PROJECT_ROOT, "artifacts", "user_emotion_stage6")
os.makedirs(OUT_DIR, exist_ok=True)

IN_DIR = os.path.join(PROJECT_ROOT, "artifacts", "cleaned_user")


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


def clip_text(t: str, n: int) -> str:
    t = "" if t is None else str(t).strip()
    if len(t) <= n:
        return t
    return t[:n].rstrip() + "…"


def select_recent_rows(df: pd.DataFrame, recent_days: int, recent_posts: int, time_col: str | None):
    if "content_clean" not in df.columns:
        raise RuntimeError("输入 CSV 缺少 content_clean（请先跑 clean_crawled_user_csv.py）")

    if time_col is None:
        time_col = pick_time_col(df)

    dt = parse_time_series(df[time_col])
    df2 = df.copy()
    df2["_dt"] = dt
    df2["_text"] = df2["content_clean"].astype(str).map(str.strip)

    df2 = df2[(df2["_text"] != "") & (df2["_dt"].notna())].copy()
    if df2.empty:
        return df2, {
            "time_col": time_col,
            "reason": "no_valid_dt_or_text"
        }

    t_max = df2["_dt"].max()
    t_min = t_max - timedelta(days=int(recent_days))
    df2 = df2[df2["_dt"] >= t_min].copy()

    if df2.empty:
        return df2, {
            "time_col": time_col,
            "t_max": str(t_max),
            "t_min": str(t_min),
            "reason": "no_posts_in_recent_days"
        }

    df2 = df2.sort_values("_dt", ascending=False)
    if recent_posts > 0:
        df2 = df2.head(int(recent_posts)).copy()

    meta = {
        "time_col": time_col,
        "t_max": str(t_max),
        "t_min": str(t_min),
        "num_posts": int(len(df2)),
    }
    if len(df2) < int(MIN_POSTS):
        meta["reason"] = f"too_few_posts(<{MIN_POSTS})"

    return df2, meta


def map_label(raw_label: str) -> str:
    if raw_label in LABEL_MAP:
        return LABEL_MAP[raw_label]
    # 兜底：尽量从字符串里猜（不靠谱但比直接炸好）
    s = str(raw_label).lower()
    if "pos" in s or "positive" in s:
        return "pos"
    if "neg" in s or "negative" in s:
        return "neg"
    if "neu" in s or "neutral" in s:
        return "neu"
    return "unk"


def run_pipeline_sentiment(texts):
    from transformers import pipeline
    clf = pipeline(
        task="text-classification",
        model=SENTIMENT_MODEL,
        truncation=True,
        top_k=1,   # 强制只返回 top1（不同版本兼容性更好）
    )
    out = clf(texts)

    # 统一成：每条文本 -> {"label":..., "score":...}
    normalized = []
    for p in out:
        # 情况1：p 已经是 dict
        if isinstance(p, dict):
            normalized.append(p)
            continue

        # 情况2：p 是 list（例如 top_k=None 或 return_all_scores 风格）
        if isinstance(p, list) and len(p) > 0:
            best = max(p, key=lambda x: float(x.get("score", 0.0)))
            normalized.append(best)
            continue

        # 情况3：异常兜底
        normalized.append({"label": "unk", "score": 0.0})

    return normalized


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user_id", type=str, default=DEFAULT_USER_ID)
    ap.add_argument("--recent_days", type=int, default=RECENT_DAYS)
    ap.add_argument("--recent_posts", type=int, default=RECENT_POSTS)
    ap.add_argument("--time_col", type=str, default="")  # 手动指定时间列名
    args = ap.parse_args()

    uid = args.user_id
    in_path = os.path.join(IN_DIR, f"{uid}_clean.csv")
    if not os.path.exists(in_path):
        raise RuntimeError(f"找不到输入文件：{in_path}")

    df = pd.read_csv(in_path, dtype=str, on_bad_lines="skip", encoding="utf-8", sep=None, engine="python")

    time_col = args.time_col.strip() or None
    df_win, win_meta = select_recent_rows(df, args.recent_days, args.recent_posts, time_col)

    out_path = os.path.join(OUT_DIR, f"{uid}_emotion.json")

    meta = {
        "stage": "stage6_emotion",
        "user_id": uid,
        "recent_days": int(args.recent_days),
        "recent_posts": int(args.recent_posts),
        "model": SENTIMENT_MODEL,
        "label_map": LABEL_MAP,
        "window": win_meta,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if df_win.empty:
        payload = {
            "meta": meta,
            "distribution": {"pos": 0, "neu": 0, "neg": 0, "unk": 0},
            "counts": {"pos": 0, "neu": 0, "neg": 0, "unk": 0},
            "examples": [],
            "extreme_examples": [],
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[WARN] no data in window. -> {out_path}")
        return

    texts = df_win["_text"].tolist()
    dts = df_win["_dt"].tolist()

    if not USE_PIPELINE:
        raise RuntimeError("当前脚本只实现 pipeline 版。若你想要手写推理版，我也可以给你补上。")

    preds = run_pipeline_sentiment(texts)

    rows = []
    raw_labels = []
    for t, dt, p in zip(texts, dts, preds):
        raw_label = p.get("label", "")
        score = float(p.get("score", 0.0))
        lab = map_label(raw_label)
        raw_labels.append(raw_label)
        rows.append({
            "dt": str(dt),
            "text": clip_text(t, SNIPPET_MAX_CHARS),
            "raw_label": raw_label,
            "label": lab,
            "score": score,
        })

    # 统计分布
    counts = {"pos": 0, "neu": 0, "neg": 0, "unk": 0}
    for r in rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    total = max(1, len(rows))
    dist = {k: round(v / total, 4) for k, v in counts.items()}

    # 代表样本：每类挑 score 最高的一条
    best_by_label = {}
    for r in rows:
        lab = r["label"]
        if lab not in best_by_label or r["score"] > best_by_label[lab]["score"]:
            best_by_label[lab] = r

    examples = []
    for lab in ["pos", "neu", "neg", "unk"]:
        if lab in best_by_label:
            examples.append(best_by_label[lab])

    # 极端样本：整体按 score 排序，取 TopK
    extreme_examples = sorted(rows, key=lambda x: x["score"], reverse=True)[:int(TOPK_EXTREME)]

    # 总体情绪（很简单的规则，你后续也可升级成带强度）
    overall = max(dist.items(), key=lambda kv: kv[1])[0]  # 占比最高
    mood_strength = float(max(dist.values()))  # 简单强度：最大占比

    payload = {
        "meta": meta | {
            "raw_label_set": sorted(list(set(raw_labels))),
            "overall_mood": overall,
            "mood_strength": round(mood_strength, 4),
        },
        "distribution": dist,
        "counts": counts,
        "examples": examples,
        "extreme_examples": extreme_examples,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[DONE] emotion summary -> {out_path}")
    print(f"[INFO] overall_mood={overall}, dist={dist}, counts={counts}")


if __name__ == "__main__":
    main()
