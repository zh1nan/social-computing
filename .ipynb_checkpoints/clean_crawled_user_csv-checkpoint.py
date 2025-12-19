# 清洗爬到的单个用户帖子 CSV# -*- coding: utf-8 -*-
import os
import json
import re
import pandas as pd
from tqdm import tqdm
from datetime import datetime

from config import PROJECT_ROOT

# ===================== 路径 =====================
IN_DIR = os.path.join(PROJECT_ROOT, "data", "user")
OUT_DIR = os.path.join(PROJECT_ROOT, "artifacts", "cleaned_user")
os.makedirs(OUT_DIR, exist_ok=True)

PROGRESS_PATH = os.path.join(OUT_DIR, "clean_user_progress.json")
DONE_LOG = os.path.join(OUT_DIR, "clean_user_done.log")

# 读文件分块大小（单用户一般不大，2万行很稳）
CHUNK_SIZE = 20000

# 可能的“正文列”名
CANDIDATE_TEXT_COLS = [
    "content", "text", "weibo", "weibo_content", "微博正文", "正文", "内容"
]
# =================================================


# ===================== 用户文本清洗（独立于数据集清洗） =====================
RE_SHORT_URL = re.compile(r"http[s]?://t\.cn/[A-Za-z0-9]+")
RE_URL = re.compile(r"http[s]?://\S+|www\.\S+")

RE_FORWARD_PREFIX = re.compile(r"(//\s*@[\w\-_\u4e00-\u9fff]+:)+")
RE_FORWARD_ONCE = re.compile(r"//\s*@[\w\-_\u4e00-\u9fff]+:")

# “网页链接/占位词/排版噪声”——针对你贴的样例
RE_PLACEHOLDER = re.compile(
    r"(网页\W*链接|显示地图|微博视频号|链接|查看图片|展开全文|全文|转发微博|分享图片|"
    r"实拍|实况|图修\s*\d*|图\s*\d*|频\s*\d*|频|视频|直播|网页链接"
    r"上班|下班|进妆|出妆|送机|接机|repo|REPO|"
    r"中奖记录|记录|扩！|扩)",
    flags=re.IGNORECASE,
)

# 绝大多数标点（保留 # @ ）
RE_PUNCT = re.compile(r"""[，,。\.．!！\?？:：;；"'“”‘’（）()\[\]【】{}<>《》…~`·•|\\/]+""")
# 清掉“孤立点号/多个点号串”
RE_DOT_RUN = re.compile(r"(?:\s*[\.．·•]\s*){1,}")


RE_WHITESPACE = re.compile(r"\s+")
RE_REPEAT_PUNC = re.compile(r"([!！。.\-—_])\1{2,}")

# 纯日期/时间行（很多追星流水账会有）
RE_DATE_LINE = re.compile(
    r"^\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{4}\.\d{1,2}\.\d{1,2}|\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}).*$"
)
# 行内日期：2024.5.30 / 2024-10-14 / 2024/10/14 / 2024-10-14T15:10:05
RE_INLINE_DATE = re.compile(r"\b\d{4}[-/.]\d{1,2}([-/\.]\d{1,2})?(T\d{2}:\d{2}:\d{2})?\b")

# 类似 9.28 / 1.5 / 12.17 这种“月.日/日.日”碎片（追星流水账常见）
RE_INLINE_MD = re.compile(r"\b\d{1,2}\.\d{1,2}\b")

# 装饰性编号/数字emoji
RE_DIGIT_EMOJI = re.compile(r"[\d️⃣⃣️]+")
RE_BOX_NUM = re.compile(r"[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]+")

# 话题 #xxx# ——明确保留（不删）
RE_HASHTAG = re.compile(r"#([^#\s]{1,40})#")

def _split_lines(text: str):
    return [ln.strip() for ln in re.split(r"[\r\n]+", text) if ln.strip()]

def _is_list_like(lines):
    # 很多短行，通常是活动清单/记录
    if len(lines) < 8:
        return False
    short_lines = sum(1 for ln in lines if len(ln) <= 20)
    return short_lines / max(1, len(lines)) > 0.45

def clean_user_text(text: str, max_keep_lines: int = 14, max_chars: int = 900) -> str:
    if text is None:
        return ""
    text = str(text)

    # 1) 彻底干掉换行/特殊换行符
    text = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ").replace("\u2028", " ").replace("\u2029", " ")

    text = text.strip()
    if not text:
        return ""

    # 2) 抽取话题（保留）
    hashtags = RE_HASHTAG.findall(text)
    seen = set()
    uniq_hashtags = []
    for h in hashtags:
        h = h.strip()
        if h and h not in seen:
            seen.add(h)
            uniq_hashtags.append(h)

    # 3) 先删“网页链接/占位词”（避免它们干扰后续分割）
    text = RE_PLACEHOLDER.sub(" ", text)

    # 4) 去链接
    text = RE_SHORT_URL.sub(" ", text)
    text = RE_URL.sub(" ", text)

    # 5) 去转发链条格式
    text = RE_FORWARD_PREFIX.sub(" ", text)
    text = RE_FORWARD_ONCE.sub(" ", text)
    text = text.replace("转发理由:", " ")

    # 6) 去行内日期碎片
    text = RE_INLINE_DATE.sub(" ", text)
    text = RE_INLINE_MD.sub(" ", text)

    # 7) 清理装饰编号
    text = RE_DIGIT_EMOJI.sub(" ", text)
    text = RE_BOX_NUM.sub(" ", text)

    # 8) 统一空白
    text = RE_WHITESPACE.sub(" ", text).strip()

    if not text:
        return ""

    # ——后面保持你原来的“伪行/截断/拼接”逻辑即可——
    tokens = text.split(" ")
    lines = [" ".join(tokens[i:i+12]).strip() for i in range(0, len(tokens), 12)]
    lines = [ln for ln in lines if ln]

    cleaned_lines = []
    for ln in lines:
        ln = RE_PLACEHOLDER.sub(" ", ln)
        ln = RE_SHORT_URL.sub(" ", ln)
        ln = RE_URL.sub(" ", ln)
        ln = RE_WHITESPACE.sub(" ", ln).strip()
        if not ln:
            continue
        if RE_DATE_LINE.match(ln):
            continue
        cleaned_lines.append(ln)

    if _is_list_like(cleaned_lines):
        cleaned_lines = cleaned_lines[:max_keep_lines]

    out = " ".join(cleaned_lines)
    out = RE_REPEAT_PUNC.sub(r"\1\1", out)
    out = RE_WHITESPACE.sub(" ", out).strip()

    if uniq_hashtags:
        topic_prefix = " ".join([f"#{h}#" for h in uniq_hashtags[:8]])
        out = (topic_prefix + " " + out).strip()

    if len(out) > max_chars:
        out = out[:max_chars].rstrip()

    out = RE_PUNCT.sub(" ", out)
    out = RE_DOT_RUN.sub(" ", out)
    out = RE_WHITESPACE.sub(" ", out).strip()

    return out

# ========================================================================


def load_progress():
    if os.path.exists(PROGRESS_PATH):
        with open(PROGRESS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_progress(prog: dict):
    with open(PROGRESS_PATH, "w", encoding="utf-8") as f:
        json.dump(prog, f, ensure_ascii=False, indent=2)

def append_done(fname: str, rows_done: int, out_path: str, text_col: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{ts}\tDONE\t{fname}\trows={rows_done}\ttext_col={text_col}\tout={out_path}\n"
    with open(DONE_LOG, "a", encoding="utf-8") as f:
        f.write(line)

def detect_text_col(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    for c in CANDIDATE_TEXT_COLS:
        if c in cols:
            return c

    obj_cols = [c for c in cols if df[c].dtype == "object"]
    if not obj_cols:
        raise RuntimeError(f"找不到文本列。现有列：{cols}")

    best = None
    best_score = -1
    for c in obj_cols:
        s = df[c].astype(str).map(len).head(200).mean()
        if s > best_score:
            best_score = s
            best = c
    return best

def read_csv_flexible(path: str, chunksize: int):
    # 兼容分隔符不稳定的“csv”
    return pd.read_csv(
        path,
        chunksize=chunksize,
        dtype=str,
        sep=None,
        engine="python",
        encoding="utf-8",
        on_bad_lines="skip",
    )

def clean_one_user_file(fname: str, prog: dict):
    in_path = os.path.join(IN_DIR, fname)
    if not os.path.exists(in_path):
        print(f"[WARN] missing: {in_path}")
        return

    out_name = fname.replace(".csv", "_clean.csv")
    out_path = os.path.join(OUT_DIR, out_name)

    rows_done = int(prog.get(fname, 0))
    write_header = (not os.path.exists(out_path)) or rows_done == 0
    mode = "w" if write_header else "a"

    print(f"[INFO] clean user file: {fname} (resume rows_done={rows_done}) -> {out_path}")

    reader = read_csv_flexible(in_path, CHUNK_SIZE)

    seen_rows = 0
    text_col = None

    pbar = tqdm(initial=rows_done, desc=f"[clean {fname}]", unit="rows")

    for chunk in reader:
        chunk_rows = len(chunk)

        if seen_rows + chunk_rows <= rows_done:
            seen_rows += chunk_rows
            pbar.update(chunk_rows)
            continue

        if seen_rows < rows_done < seen_rows + chunk_rows:
            start = rows_done - seen_rows
            chunk = chunk.iloc[start:].copy()
            chunk_rows = len(chunk)
            seen_rows = rows_done
        else:
            seen_rows += chunk_rows

        if text_col is None:
            text_col = detect_text_col(chunk)
            print(f"[INFO] detected text column = {text_col}")

        # 清洗：新增 content_clean（不改原列）
        chunk["content_clean"] = [clean_user_text(x) for x in chunk[text_col].tolist()]

        if "正文" in chunk.columns:
            chunk["正文"] = chunk["正文"].astype(str).str.replace(r"[\r\n\u2028\u2029]+", " ", regex=True)

        chunk.to_csv(out_path, index=False, mode=mode, header=write_header, encoding="utf-8")
        mode = "a"
        write_header = False

        rows_done += chunk_rows
        prog[fname] = rows_done
        save_progress(prog)

        pbar.update(chunk_rows)

    pbar.close()
    if text_col is None:
        text_col = "UNKNOWN"

    append_done(fname, prog.get(fname, 0), out_path, text_col)
    print(f"[DONE] {fname} cleaned. log -> {DONE_LOG}")

def main():
    if not os.path.isdir(IN_DIR):
        raise RuntimeError(f"输入目录不存在：{IN_DIR}")

    files = [f for f in os.listdir(IN_DIR) if f.lower().endswith(".csv")]
    if not files:
        print(f"[WARN] {IN_DIR} 下没有 csv 文件")
        return

    prog = load_progress()

    for fname in sorted(files):
        clean_one_user_file(fname, prog)

    print("[ALL DONE]")
    print(" - outputs:", OUT_DIR)
    print(" - progress:", PROGRESS_PATH)
    print(" - done log:", DONE_LOG)

if __name__ == "__main__":
    main()
