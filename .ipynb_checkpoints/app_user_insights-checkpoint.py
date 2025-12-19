# -*- coding: utf-8 -*-
"""
小应用：目标用户画像可视化
- 词云（优先 content_clean）
- 一天内最活跃小时（hour-of-day）
- 发帖密集程度：每日发帖数 + 7天滚动平均

输入：
- 默认读取 data/user/<user_id>.csv
- 若存在 artifacts/cleaned_user/<user_id>_clean.csv 则优先使用（因为有 content_clean）

输出：
- artifacts/user_insights/<user_id>_wordcloud.png
- artifacts/user_insights/<user_id>_active_hours.png
- artifacts/user_insights/<user_id>_posting_density.png
"""

import os
import re
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import PROJECT_ROOT, DEFAULT_USER_ID

OUT_DIR = os.path.join(PROJECT_ROOT, "artifacts", "user_insights")
os.makedirs(OUT_DIR, exist_ok=True)

RE_WS = re.compile(r"\s+")
RE_URL = re.compile(r"http[s]?://\S+|www\.\S+")
RE_WEBLINK = re.compile(r"网页链接|显示地图|展开全文|转发理由:?", re.IGNORECASE)

# --------- 尝试导入 jieba / wordcloud（没有就给出提示并降级） ----------
HAS_JIEBA = True
HAS_WORDCLOUD = True
try:
    import jieba
except Exception:
    HAS_JIEBA = False

try:
    from wordcloud import WordCloud
except Exception:
    HAS_WORDCLOUD = False


def pick_text_col(df: pd.DataFrame) -> str:
    # 优先 content_clean
    for c in ["content_clean", "正文", "微博正文", "content", "text", "内容"]:
        if c in df.columns:
            return c
    # 兜底：选最长的 object 列
    obj_cols = [c for c in df.columns if df[c].dtype == "object"]
    if not obj_cols:
        raise RuntimeError("找不到文本列（content_clean/正文/content 等都没有）")
    best = max(obj_cols, key=lambda c: df[c].astype(str).map(len).head(200).mean())
    return best


def pick_time_col(df: pd.DataFrame) -> str:
    # 你的爬虫数据里常见：完整日期、日期；历史数据里有 created_at
    for c in ["完整日期", "日期", "created_at", "crawl_time", "时间", "time"]:
        if c in df.columns:
            return c
    raise RuntimeError("找不到时间列（完整日期/日期/created_at/crawl_time 等）")


def parse_time_series(s: pd.Series) -> pd.Series:
    # 尽量兼容：ISO、"YYYY-MM-DD HH:MM:SS"、"YYYY-MM-DDTHH:MM:SS"、epoch 秒
    s = s.astype(str).str.strip()
    # epoch?
    epoch_mask = s.str.match(r"^\d{10}(\.\d+)?$")
    out = pd.to_datetime(pd.Series([pd.NaT]*len(s)))
    if epoch_mask.any():
        out.loc[epoch_mask] = pd.to_datetime(s[epoch_mask].astype(float), unit="s", errors="coerce")
    # 剩余按常规解析
    rest = ~epoch_mask
    out.loc[rest] = pd.to_datetime(s[rest], errors="coerce")
    return out


def normalize_text_for_wc(text: str) -> str:
    if text is None:
        return ""
    t = str(text)
    t = t.replace("\r", " ").replace("\n", " ").replace("\u2028", " ").replace("\u2029", " ")
    t = RE_URL.sub(" ", t)
    t = RE_WEBLINK.sub(" ", t)
    t = RE_WS.sub(" ", t).strip()
    return t


def tokenize_cn(texts):
    # 有 jieba：用 jieba 分词；没有：用“连续中文片段/英文词”兜底
    if HAS_JIEBA:
        for t in texts:
            t = normalize_text_for_wc(t)
            for w in jieba.cut(t, cut_all=False):
                w = w.strip()
                if len(w) < 2:
                    continue
                if re.fullmatch(r"\d+", w):
                    continue
                yield w
    else:
        for t in texts:
            t = normalize_text_for_wc(t)
            for w in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z]{2,}", t):
                yield w


def build_wordcloud(user_id: str, texts):
    out_path = os.path.join(OUT_DIR, f"{user_id}_wordcloud.png")

    tokens = list(tokenize_cn(texts))
    if not tokens:
        print("[WARN] 没有可用于词云的 token（可能文本全为空）")
        return None

    freq = pd.Series(tokens).value_counts().to_dict()

    if not HAS_WORDCLOUD:
        print("[ERROR] 缺少 wordcloud 包，无法生成词云。")
        print("你可以安装：pip install wordcloud")
        print("先给你生成一个 Top50 词条柱状图替代。")
        top = pd.Series(freq).sort_values(ascending=False).head(50)
        plt.figure()
        top.sort_values().plot(kind="barh")
        plt.title(f"Top50 Words (fallback) - {user_id}")
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()
        return out_path

    # 词云对中文字体敏感：尽量找系统里常见中文字体
    font_candidates = [
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    font_path = None
    for fp in font_candidates:
        if os.path.exists(fp):
            font_path = fp
            break

    wc = WordCloud(
        width=1200,
        height=800,
        background_color="white",
        font_path=font_path  # 找不到中文字体也能跑，但中文可能显示成方块
    ).generate_from_frequencies(freq)

    plt.figure()
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return out_path


def plot_active_hours(user_id: str, dt: pd.Series):
    out_path = os.path.join(OUT_DIR, f"{user_id}_active_hours.png")
    hours = dt.dropna().dt.hour
    if hours.empty:
        print("[WARN] 没有有效时间，无法画活跃小时图")
        return None
    cnt = hours.value_counts().reindex(range(24), fill_value=0).sort_index()

    plt.figure()
    cnt.plot(kind="bar")
    plt.title(f"Active Hours (Hour-of-day) - {user_id}")
    plt.xlabel("Hour")
    plt.ylabel("Posts")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return out_path


def plot_posting_density(user_id: str, dt: pd.Series):
    out_path = os.path.join(OUT_DIR, f"{user_id}_posting_density.png")
    d = dt.dropna()
    if d.empty:
        print("[WARN] 没有有效时间，无法画发帖密度图")
        return None

    daily = d.dt.floor("D").value_counts().sort_index()
    # 补齐缺失日期
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_idx, fill_value=0)
    roll7 = daily.rolling(7, min_periods=1).mean()

    plt.figure()
    plt.plot(daily.index, daily.values, label="Posts per day")
    plt.plot(roll7.index, roll7.values, label="7-day rolling avg")
    plt.title(f"Posting Density Over Time - {user_id}")
    plt.xlabel("Date")
    plt.ylabel("Posts")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return out_path


def load_user_df(user_id: str) -> pd.DataFrame:
    # 优先 cleaned_user（有 content_clean）
    p_clean = os.path.join(PROJECT_ROOT, "artifacts", "cleaned_user", f"{user_id}_clean.csv")
    p_raw = os.path.join(PROJECT_ROOT, "data", "user", f"{user_id}.csv")

    if os.path.exists(p_clean):
        path = p_clean
    elif os.path.exists(p_raw):
        path = p_raw
    else:
        raise RuntimeError(f"找不到用户文件：\n- {p_clean}\n- {p_raw}")

    # 分隔符可能不标准，尽量宽容
    df = pd.read_csv(path, dtype=str, on_bad_lines="skip", encoding="utf-8", sep=None, engine="python")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user_id", type=str, default=DEFAULT_USER_ID,
                    help=f"目标用户ID（默认读取 config.DEFAULT_USER_ID={DEFAULT_USER_ID}）")
    args = ap.parse_args()
    user_id = args.user_id

    df = load_user_df(user_id)
    print(f"[INFO] loaded rows={len(df)} cols={len(df.columns)}")

    text_col = pick_text_col(df)
    time_col = pick_time_col(df)
    print(f"[INFO] text_col={text_col}, time_col={time_col}")

    texts = df[text_col].astype(str).map(str.strip)
    texts = texts[texts != ""].tolist()

    dt = parse_time_series(df[time_col])

    # 1) 词云
    wc_path = build_wordcloud(user_id, texts)
    if wc_path:
        print(f"[DONE] wordcloud -> {wc_path}")

    # 2) 活跃小时
    ah_path = plot_active_hours(user_id, dt)
    if ah_path:
        print(f"[DONE] active_hours -> {ah_path}")

    # 3) 发帖密集度
    dens_path = plot_posting_density(user_id, dt)
    if dens_path:
        print(f"[DONE] posting_density -> {dens_path}")

    print("[ALL DONE]")
    print(f"outputs in: {OUT_DIR}")
    if not HAS_WORDCLOUD:
        print("[NOTE] wordcloud 包缺失：pip install wordcloud")
    if not HAS_JIEBA:
        print("[NOTE] jieba 包缺失：pip install jieba（可选，但中文词云更好）")


if __name__ == "__main__":
    main()
