# -*- coding: utf-8 -*-
"""
Stage4 Case Study:
读取 topk_similar_users_*.json 的 rank=1~5 user_id，
回到 data/*.csv 里抓他们的原始微博内容做对比分析，输出 Markdown 报告。

输出:
- artifacts/user_vector_stage3/case_study_top5_6960577067.md
"""

import os
import json
import re
import pandas as pd
from tqdm import tqdm
from datetime import datetime

from config import PROJECT_ROOT, CSV_FILES, DATA_DIR

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TOPK_JSON = os.path.join(PROJECT_ROOT, "artifacts", "user_vector_stage3", "topk_similar_users_6960577067.json")
OUT_MD = os.path.join(PROJECT_ROOT, "artifacts", "user_vector_stage3", "case_study_top5_6960577067.md")

# 每个用户最多抽多少条微博做对比
MAX_POSTS_PER_USER = 50
# 读 CSV 分块
CHUNK_SIZE = 200_000

# 轻量“人类可读”清洗（不是你训练清洗，只为了阅读）
RE_URL = re.compile(r"http[s]?://\S+|www\.\S+")
RE_FORWARD = re.compile(r"//\s*@[\w\-_\u4e00-\u9fff]+:")
RE_WS = re.compile(r"\s+")
def pretty_text(s: str, max_len=220) -> str:
    if s is None:
        return ""
    s = str(s)
    s = s.replace("\r", " ").replace("\n", " ").replace("\u2028", " ").replace("\u2029", " ")
    s = RE_FORWARD.sub(" ", s)
    s = RE_URL.sub(" ", s)
    s = RE_WS.sub(" ", s).strip()
    if len(s) > max_len:
        s = s[:max_len] + "…"
    return s

def guess_cols(df):
    cols = set(df.columns)
    # 优先用你的历史数据集字段：user_id/content
    if "user_id" in cols and "content" in cols:
        return "user_id", "content"
    # 兼容你爬虫数据列
    if "源用户id" in cols and "源微博正文" in cols:
        return "源用户id", "源微博正文"
    if "user_id" in cols and "正文" in cols:
        return "user_id", "正文"
    # 最后兜底：尝试中文正文列
    for tc in ["content", "正文", "微博正文", "内容", "text"]:
        for uc in ["user_id", "源用户id", "uid"]:
            if uc in cols and tc in cols:
                return uc, tc
    raise RuntimeError(f"无法识别列名，现有列={list(df.columns)}")

def list_data_csvs():
    # 只遍历参与训练的文件（config.CSV_FILES）
    paths = []
    for fname in CSV_FILES:
        fpath = os.path.join(DATA_DIR, fname)
        if os.path.exists(fpath):
            paths.append(fpath)
        else:
            print(f"[WARN] train file missing, skip: {fpath}")
    return paths


def main():
    if not os.path.exists(TOPK_JSON):
        raise RuntimeError(f"找不到 TopK JSON：{TOPK_JSON}（先跑 stage4_retrieve_similar_users.py）")

    with open(TOPK_JSON, "r", encoding="utf-8") as f:
        topk = json.load(f)

    query_uid = topk.get("query_user_id", "6960577067")
    # 取 rank=1~5
    results = topk["results"][:5]
    target_uids = [r["user_id"] for r in results if r.get("user_id")]

    # 同时也抓 query 用户在 data/user 里（如果你想对照“新用户原文”）
    # 这里先只做“相似老用户”的对照，query 用户你已经有 cleaned_user 文件可看

    # 准备容器
    collected = {uid: [] for uid in target_uids}
    hit_counts = {uid: 0 for uid in target_uids}

    csv_paths = list_data_csvs()
    if not csv_paths:
        raise RuntimeError(f"{DATA_DIR} 下没有形如 2020-01.csv 的月度文件")

    # 逐月扫描（按块）
    for path in csv_paths:
        # 如果都收满了就提前停
        if all(len(collected[uid]) >= MAX_POSTS_PER_USER for uid in target_uids):
            break

        fname = os.path.basename(path)
        try:
            # 先读一小块拿列名
            head = pd.read_csv(path, nrows=5, dtype=str, on_bad_lines="skip")
            uid_col, text_col = guess_cols(head)
        except Exception as e:
            print(f"[WARN] skip {fname}: {e}")
            continue

        # 分块读
        try:
            reader = pd.read_csv(
                path,
                chunksize=CHUNK_SIZE,
                dtype=str,
                usecols=[uid_col, text_col],
                on_bad_lines="skip",
                encoding="utf-8",
            )
        except Exception:
            # 有些文件列复杂就不强制 usecols，退化读取
            reader = pd.read_csv(
                path,
                chunksize=CHUNK_SIZE,
                dtype=str,
                on_bad_lines="skip",
                encoding="utf-8",
            )

        for chunk in tqdm(reader, desc=f"[scan {fname}]", unit="chunk"):
            if uid_col not in chunk.columns or text_col not in chunk.columns:
                continue

            # 只保留目标 uid 的行
            sub = chunk[chunk[uid_col].isin(target_uids)]
            if sub.empty:
                continue

            for uid, txt in zip(sub[uid_col].tolist(), sub[text_col].tolist()):
                if uid not in collected:
                    continue
                if len(collected[uid]) >= MAX_POSTS_PER_USER:
                    continue
                t = pretty_text(txt)
                if not t:
                    continue
                collected[uid].append({"month": fname, "text": t})
                hit_counts[uid] += 1

            if all(len(collected[uid]) >= MAX_POSTS_PER_USER for uid in target_uids):
                break

    # 写报告
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = []
    lines.append(f"# Top5 相似用户案例分析（query={query_uid}）")
    lines.append("")
    lines.append(f"- 生成时间：{now}")
    lines.append(f"- TopK 来源：`{TOPK_JSON}`")
    lines.append(f"- 月度数据扫描目录：`{DATA_DIR}`（仅扫描存在的 YYYY-MM.csv）")
    lines.append("")

    lines.append("## 相似用户列表（rank=1~5）")
    for r in results:
        lines.append(f"- rank={r['rank']}  user_id={r.get('user_id')}  cosine={r.get('cosine'):.4f}")
    lines.append("")

    for r in results:
        uid = r.get("user_id")
        lines.append(f"## rank={r['rank']} user_id={uid}（cosine={r.get('cosine'):.4f}）")
        posts = collected.get(uid, [])
        if not posts:
            lines.append("> 未在当前 data/ 下的月度 CSV 中命中该用户的微博（可能该月不在你的子集里）。")
            lines.append("")
            continue

        # 简单统计：最常出现的词片段（非常粗糙，但够做课堂展示）
        text_all = " ".join(p["text"] for p in posts)
        # 抓话题 #xx#
        tags = re.findall(r"#([^#\s]{1,40})#", text_all)
        tag_top = {}
        for t in tags:
            tag_top[t] = tag_top.get(t, 0) + 1
        tag_sorted = sorted(tag_top.items(), key=lambda x: -x[1])[:8]
        if tag_sorted:
            lines.append("出现较多的话题（粗统计）： " + ", ".join([f"#{t}#×{c}" for t, c in tag_sorted]))
            lines.append("")

        lines.append(f"抽样微博（最多 {MAX_POSTS_PER_USER} 条）：")
        for i, p in enumerate(posts, 1):
            lines.append(f"{i}. ({p['month']}) {p['text']}")
        lines.append("")

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"[DONE] report -> {OUT_MD}")


if __name__ == "__main__":
    main()
