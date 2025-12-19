# -*- coding: utf-8 -*-
"""
Stage7: 融合长期向量 v_long 与短期向量 v_short 得到 v_fused

输入：
- Stage3: artifacts/user_vector_stage3/<uid>_vector.npy
- Stage5: artifacts/user_vector_stage5_short/<uid>_vshort.npy  (可选：若不存在则退化为 long-only)
- Stage6: artifacts/user_emotion_stage6/<uid>_emotion.json     (可选：用于轻微调节 alpha 或输出解释字段)

输出：
- artifacts/user_vector_stage7_fused/<uid>_vfused.npy
- artifacts/user_vector_stage7_fused/<uid>_vfused_meta.json
"""

# ============================================================
# 参数设置区（优先改这里，消融实验友好）
# ============================================================

# 只用长期：ALPHA_MODE="const", ALPHA_CONST=1.0
# 只用短期：ALPHA_MODE="const", ALPHA_CONST=0.0
# 融合（固定权重）：ALPHA_MODE="const", ALPHA_CONST=0.7/0.8
# 融合（按活跃度）：ALPHA_MODE="activity", 调 ACTIVITY_K

# --- 输出是否做 L2 归一化（推荐 True，后续点积=余弦） ---
L2_NORMALIZE = True

# --- alpha 策略：决定长期/短期的权重 ---
# 可选： "const" | "activity"
ALPHA_MODE = "activity"

# 1) const 模式：alpha 固定
ALPHA_CONST = 0.5  # long 权重（越大越偏长期）

# 2) activity 模式：alpha 由短期窗口内的帖子数 m 决定
# alpha = 1 / (1 + m / K)
ACTIVITY_K = 10.0  # K 越大 -> 更偏长期；越小 -> 更信任短期

# --- 当短期向量不可用时的退化行为 ---
# True: 直接 v_fused=v_long, alpha=1
# False: 直接报错（不推荐）
FALLBACK_TO_LONG_ONLY = True

# --- 可选：情绪对 alpha 的轻微调节（默认不开启，gamma=0 最稳） ---
USE_EMOTION_ADJUST = False
GAMMA = 0.0  # 建议先 0.0；后续实验可试 0.05/0.1
# 调节方向：mood_strength 越大（越偏某一类），越偏向短期（alpha 变小）
# alpha_final = clamp(alpha_base - GAMMA * mood_strength, 0, 1)

# ============================================================
# 通常不需要动
# ============================================================

import os
import json
import argparse
from datetime import datetime

import numpy as np

from config import PROJECT_ROOT, DEFAULT_USER_ID


# ---------- 路径 ----------
VLONG_DIR = os.path.join(PROJECT_ROOT, "artifacts", "user_vector_stage3")
VSHORT_DIR = os.path.join(PROJECT_ROOT, "artifacts", "user_vector_stage5_short")
EMO_DIR = os.path.join(PROJECT_ROOT, "artifacts", "user_emotion_stage6")

OUT_DIR = os.path.join(PROJECT_ROOT, "artifacts", "user_vector_stage7_fused")
os.makedirs(OUT_DIR, exist_ok=True)


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def l2_norm(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = v.astype(np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / max(n, eps)).astype(np.float32)


def load_vec(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise RuntimeError(f"missing vector: {path}")
    return np.load(path).astype(np.float32).reshape(-1)


def load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def compute_alpha(mode: str, alpha_const: float, m_posts: int) -> float:
    mode = str(mode).strip().lower()
    if mode == "const":
        return clamp(alpha_const)
    if mode == "activity":
        m = max(0.0, float(m_posts))
        k = max(float(ACTIVITY_K), 1e-6)
        a = 1.0 / (1.0 + m / k)
        return clamp(a)
    raise RuntimeError(f"unknown ALPHA_MODE={mode}, expected const/activity")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user_id", type=str, default=DEFAULT_USER_ID)
    args = ap.parse_args()

    uid = args.user_id

    vlong_path = os.path.join(VLONG_DIR, f"{uid}_vector.npy")
    vshort_path = os.path.join(VSHORT_DIR, f"{uid}_vshort.npy")
    vshort_meta_path = os.path.join(VSHORT_DIR, f"{uid}_vshort_meta.json")
    emo_path = os.path.join(EMO_DIR, f"{uid}_emotion.json")

    out_vec_path = os.path.join(OUT_DIR, f"{uid}_vfused.npy")
    out_meta_path = os.path.join(OUT_DIR, f"{uid}_vfused_meta.json")

    # ---- 1) 读长期向量 ----
    if not os.path.exists(vlong_path):
        raise RuntimeError(f"找不到 v_long：{vlong_path}（请先跑 stage3_encode_user.py）")
    v_long = load_vec(vlong_path)

    # ---- 2) 读短期向量（可选） ----
    v_short = None
    vshort_meta = load_json(vshort_meta_path)

    if os.path.exists(vshort_path):
        v_short = load_vec(vshort_path)
    else:
        # 如果 Stage5 写了 meta 但没生成 npy，也算“短期不可用”
        v_short = None

    # 维度检查
    if v_short is not None and v_short.shape[0] != v_long.shape[0]:
        raise RuntimeError(f"dim mismatch: v_long={v_long.shape[0]}, v_short={v_short.shape[0]}")

    # ---- 3) 基于短期窗口帖子数计算 alpha ----
    m_posts = int(vshort_meta.get("selected", {}).get("num_posts", 0)) if isinstance(vshort_meta, dict) else 0
    alpha_base = compute_alpha(ALPHA_MODE, ALPHA_CONST, m_posts)

    # ---- 4) 可选：情绪对 alpha 的轻微调节（默认关） ----
    emo = load_json(emo_path)
    mood_strength = None
    overall_mood = None
    alpha_final = alpha_base

    if USE_EMOTION_ADJUST and emo:
        # 兼容我之前 stage6 输出：meta 里有 mood_strength/overall_mood
        meta_emo = emo.get("meta", {}) if isinstance(emo, dict) else {}
        mood_strength = meta_emo.get("mood_strength", None)
        overall_mood = meta_emo.get("overall_mood", None)

        if mood_strength is not None:
            try:
                ms = float(mood_strength)
                alpha_final = clamp(alpha_base - float(GAMMA) * ms)
            except Exception:
                alpha_final = alpha_base

    # ---- 5) 融合 or 退化 ----
    meta = {
        "stage": "stage7_fuse",
        "user_id": uid,
        "paths": {
            "v_long": vlong_path,
            "v_short": vshort_path,
            "v_short_meta": vshort_meta_path,
            "emotion": emo_path,
        },
        "alpha_mode": ALPHA_MODE,
        "alpha_base": float(alpha_base),
        "alpha_final": float(alpha_final),
        "m_posts_short_window": int(m_posts),
        "use_emotion_adjust": bool(USE_EMOTION_ADJUST),
        "gamma": float(GAMMA),
        "emotion_overall_mood": overall_mood,
        "emotion_mood_strength": mood_strength,
        "l2_normalize": bool(L2_NORMALIZE),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if v_short is None:
        if not FALLBACK_TO_LONG_ONLY:
            raise RuntimeError(f"短期向量不可用：{vshort_path}（请先跑 Stage5，或开启 fallback）")
        v_fused = v_long.copy()
        meta["fallback"] = "long_only_due_to_missing_vshort"
        meta["alpha_final"] = 1.0
    else:
        # v = alpha * v_long + (1-alpha) * v_short
        a = float(alpha_final)
        v_fused = a * v_long + (1.0 - a) * v_short
        meta["fallback"] = ""

    v_fused = v_fused.astype(np.float32).reshape(-1)

    if L2_NORMALIZE:
        v_fused = l2_norm(v_fused)

    meta["dim"] = int(v_fused.shape[0])

    np.save(out_vec_path, v_fused)
    with open(out_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[DONE] v_fused -> {out_vec_path}")
    print(f"[DONE] meta   -> {out_meta_path}")
    print(f"[INFO] alpha_base={alpha_base:.4f}, alpha_final={meta['alpha_final']:.4f}, m_posts={m_posts}")


if __name__ == "__main__":
    main()
