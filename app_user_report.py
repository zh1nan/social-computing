# -*- coding: utf-8 -*-
"""
生成个人个性化报告（PDF）
- 自动填充：用户昵称/用户名、Top高频词(3~4个)、最活跃时间段
- 自动插入图片：词云、活跃小时图、发帖密集度图
输入：
- 优先 artifacts/cleaned_user/<uid>_clean.csv（有 content_clean）
- 否则 data/user/<uid>.csv
- 图片来自 artifacts/user_insights/<uid>_*.png（请先跑 app_user_insights.py）
输出：
- artifacts/user_reports/<uid>_personal_report.pdf
"""

import os
import re
import argparse
import glob
import pandas as pd
from collections import Counter
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont

from config import PROJECT_ROOT, DEFAULT_USER_ID

# ===== 用户名目录 =====
WEIBO_CRAWLER_ROOT = os.path.join(PROJECT_ROOT, "src", "weibo-crawler", "weibo")

# ===== 输出目录 =====
OUT_DIR = os.path.join(PROJECT_ROOT, "artifacts", "user_reports")
os.makedirs(OUT_DIR, exist_ok=True)

# ===== 图片目录（由 app_user_insights.py 生成）=====
INSIGHTS_DIR = os.path.join(PROJECT_ROOT, "artifacts", "user_insights")

RE_WS = re.compile(r"\s+")
RE_URL = re.compile(r"http[s]?://\S+|www\.\S+")
RE_WEBLINK = re.compile(r"网页链接|显示地图|展开全文|转发理由:?", re.IGNORECASE)

# 轻量停用词（只用于报告“Top词”）
STOP = set([
    "转发", "理由", "网页链接", "展开全文",
    "哈哈", "哈哈哈", "哈哈哈哈", "啊", "啊啊", "嗯", "嗯嗯",
    "的", "了", "是", "我", "你", "他", "她", "它", "我们", "你们", "他们",
    "一个", "这个", "那个", "真的", "不是", "没有", "可以", "因为", "所以",
])

def load_user_df(user_id: str) -> pd.DataFrame:
    p_clean = os.path.join(PROJECT_ROOT, "artifacts", "cleaned_user", f"{user_id}_clean.csv")
    p_raw = os.path.join(PROJECT_ROOT, "data", "user", f"{user_id}.csv")
    if os.path.exists(p_clean):
        path = p_clean
    elif os.path.exists(p_raw):
        path = p_raw
    else:
        raise RuntimeError(f"找不到用户CSV：\n- {p_clean}\n- {p_raw}")

    df = pd.read_csv(path, dtype=str, on_bad_lines="skip", encoding="utf-8", sep=None, engine="python")
    return df

def pick_text_col(df: pd.DataFrame) -> str:
    for c in ["content_clean", "正文", "微博正文", "content", "text", "内容"]:
        if c in df.columns:
            return c
    obj_cols = [c for c in df.columns if df[c].dtype == "object"]
    if not obj_cols:
        raise RuntimeError("找不到文本列")
    return max(obj_cols, key=lambda c: df[c].astype(str).map(len).head(200).mean())

def pick_time_col(df: pd.DataFrame) -> str:
    for c in ["完整日期", "日期", "created_at", "crawl_time", "时间", "time"]:
        if c in df.columns:
            return c
    raise RuntimeError("找不到时间列（完整日期/日期/created_at/crawl_time 等）")

def parse_time_series(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    epoch_mask = s.str.match(r"^\d{10}(\.\d+)?$")
    out = pd.to_datetime(pd.Series([pd.NaT]*len(s)))
    if epoch_mask.any():
        out.loc[epoch_mask] = pd.to_datetime(s[epoch_mask].astype(float), unit="s", errors="coerce")
    rest = ~epoch_mask
    out.loc[rest] = pd.to_datetime(s[rest], errors="coerce")
    return out

def get_name_from_crawler_dir(user_id: str) -> str | None:
    # 匹配：.../weibo/<用户名>/<user_id>.csv
    pattern = os.path.join(WEIBO_CRAWLER_ROOT, "*", f"{user_id}.csv")
    hits = glob.glob(pattern)
    if not hits:
        return None

    # 多个命中就选“最新修改”的那个（更稳）
    hits.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    p = hits[0]
    parent = os.path.basename(os.path.dirname(p)).strip()
    return parent or None

def guess_user_name(df: pd.DataFrame, user_id: str) -> str:
    # 1) 优先：从 weibo-crawler 目录结构读用户名
    name = get_name_from_crawler_dir(user_id)
    if name:
        return name

    # 2) 退回 CSV 里猜（兜底）
    candidates = ["用户昵称", "昵称", "screen_name", "name", "源用户昵称"]
    for c in candidates:
        if c in df.columns:
            vals = df[c].dropna().astype(str).map(str.strip)
            vals = vals[vals != ""]
            if not vals.empty:
                return vals.value_counts().index[0]

    # 3) 再退：用 user_id
    return f"用户 {user_id}"


def normalize_for_words(text: str) -> str:
    t = str(text)
    t = t.replace("\r", " ").replace("\n", " ")
    t = RE_URL.sub(" ", t)
    t = RE_WEBLINK.sub(" ", t)
    t = RE_WS.sub(" ", t).strip()
    return t

def extract_top_words(texts, topk=4):
    # 不强依赖 jieba：用“连续中文片段/英文词”凑一个够用的 Top 词
    c = Counter()
    for t in texts:
        t = normalize_for_words(t)
        for w in re.findall(r"[\u4e00-\u9fff]{2,6}|[A-Za-z]{2,}", t):
            if w in STOP:
                continue
            c[w] += 1
    return c.most_common(topk)

def most_active_period(dt: pd.Series) -> str:
    d = dt.dropna()
    if d.empty:
        return "未知（时间缺失）"
    h = d.dt.hour
    # 四段：深夜/上午/下午/晚上
    buckets = {
        "深夜(0-5)，你真是一个越夜越清醒的修仙冠军": ((h >= 0) & (h <= 5)).sum(),
        "上午(6-11)，你真是一个元气满满的早起冲浪手": ((h >= 6) & (h <= 11)).sum(),
        "下午(12-17)，你真是一个忙里偷闲的摸鱼艺术家": ((h >= 12) & (h <= 17)).sum(),
        "晚上(18-23)，你真是一个每晚准时批奏折的互联网阅卷官": ((h >= 18) & (h <= 23)).sum(),
    }
    return max(buckets.items(), key=lambda kv: kv[1])[0]

def draw_wrapped(c, text, x, y, max_width, line_height):
    # 先按 \n 分段，每一段单独画
    for para in text.split("\n"):
        cur = ""
        for ch in para:
            cur += ch
            if len(cur) >= max_width:
                c.drawString(x, y, cur)
                y -= line_height
                cur = ""
        if cur:
            c.drawString(x, y, cur)
            y -= line_height
        # 段落之间空一行
        y -= int(line_height * 0.5)
    return y


def make_pdf(user_id: str):
    df = load_user_df(user_id)
    text_col = pick_text_col(df)
    time_col = pick_time_col(df)

    texts = df[text_col].astype(str).map(str.strip)
    texts = texts[texts != ""].tolist()

    dt = parse_time_series(df[time_col])

    name = guess_user_name(df, user_id)
    top_words = extract_top_words(texts, topk=4)
    top_words_str = "、".join([w for w, _ in top_words]) if top_words else "（无）"
    active_period = most_active_period(dt)

    total_posts = int(pd.Series(dt.dropna()).shape[0]) if not dt.dropna().empty else len(texts)
    date_min = dt.dropna().min()
    date_max = dt.dropna().max()
    date_span = "未知"
    if pd.notna(date_min) and pd.notna(date_max):
        date_span = f"{date_min.date()} ~ {date_max.date()}"

    # 图片路径
    img_wc = os.path.join(INSIGHTS_DIR, f"{user_id}_wordcloud.png")
    img_hour = os.path.join(INSIGHTS_DIR, f"{user_id}_active_hours.png")
    img_den = os.path.join(INSIGHTS_DIR, f"{user_id}_posting_density.png")

    out_pdf = os.path.join(OUT_DIR, f"{user_id}_personal_report.pdf")

    # 注册中文字体（无需额外字体文件）
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))

    W, H = A4
    m = 1.6 * cm

    c = canvas.Canvas(out_pdf, pagesize=A4)
    c.setTitle(f"{user_id}_personal_report")

    # 标题
    c.setFont("STSong-Light", 18)
    c.drawString(m, H - m, "个人画像报告")

    c.setFont("STSong-Light", 11)
    c.drawString(m, H - m - 0.8*cm, f"用户：{name}（ID: {user_id}）")
    c.drawString(m, H - m - 1.35*cm, f"数据范围：{date_span}    发帖条数：{total_posts}")

    # 模板摘要
    c.setFont("STSong-Light", 12)
    y = H - m - 2.2*cm
    summary = (
        f"你的主题词是：{top_words_str}。\n"
        f"你最活跃的时间段为：{active_period}。\n"
        "下方给出词云与时间分布图，直观展示你的内容偏好与活跃规律"
    )

    y = draw_wrapped(c, summary, m, y, max_width=42, line_height=15)

    # 三张图排版：上 1 张词云，下面两张并排
    y_img_top = y - 0.3*cm
    wc_h = 9.0*cm
    wc_w = W - 2*m

    def draw_img(path, x, y_top, w, h, label):
        c.setFont("STSong-Light", 11)
        c.drawString(x, y_top + 0.2*cm, label)
        if os.path.exists(path):
            c.drawImage(ImageReader(path), x, y_top - h, width=w, height=h, preserveAspectRatio=True, anchor='sw')
        else:
            c.setFont("STSong-Light", 10)
            c.drawString(x, y_top - 0.6*cm, f"[缺失图片] {path}")

    draw_img(img_wc, m, y_img_top, wc_w, wc_h, "图1：Top词可视化")

    # 下方两图
    y2 = y_img_top - wc_h - 1.0*cm
    w2 = (W - 2*m - 0.8*cm) / 2
    h2 = 6.5*cm
    draw_img(img_hour, m, y2, w2, h2, "图2：一天内活跃小时分布")
    draw_img(img_den, m + w2 + 0.8*cm, y2, w2, h2, "图3：发帖密集程度（按日）")
      # 页脚
    c.setFont("STSong-Light", 9)
    c.drawString(m, 0.9*cm, "微博用户个人画像。")

    c.showPage()
    c.save()
    return out_pdf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user_id", type=str, default=DEFAULT_USER_ID, help="目标用户ID（默认来自 config.DEFAULT_USER_ID）")
    args = ap.parse_args()
    pdf_path = make_pdf(args.user_id)
    print(f"[DONE] PDF report -> {pdf_path}")

if __name__ == "__main__":
    main()
