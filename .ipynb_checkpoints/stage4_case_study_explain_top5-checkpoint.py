# -*- coding: utf-8 -*-
"""
Case study: Top5 相似用户“为什么像”（自动提取话题/@/关键词，并与 query 对比）
- 只扫描 config.CSV_FILES（参与训练的文件）
- 不依赖 jieba，关键词用 char ngram TF-IDF（对中文也能用）
输出:
- artifacts/user_vector_stage3/case_study_explain_top5_6960577067.md
"""

import os
import json
import re
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer

from config import PROJECT_ROOT, CSV_FILES, DATA_DIR

TOPK_JSON = os.path.join(PROJECT_ROOT, "artifacts", "user_vector_stage3", "topk_similar_users_6960577067.json")
OUT_MD = os.path.join(PROJECT_ROOT, "artifacts", "user_vector_stage3", "case_study_explain_top5_6960577067.md")

# 每个用户最多抽多少条微博（建议 80~200）
MAX_POSTS_PER_USER = 120
CHUNK_SIZE = 200_000

# 抽样文本最大长度（用于报告展示，别太长）
SHOW_LEN = 200

RE_WS = re.compile(r"\s+")
RE_URL = re.compile(r"http[s]?://\S+|www\.\S+")
RE_HASHTAG = re.compile(r"#([^#\s]{1,40})#")
RE_AT = re.compile(r"@([\w\-_·\u4e00-\u9fff]{1,30})")
RE_REPEAT_A = re.compile(r"(啊)\1{1,}")

def pretty(s: str) -> str:
    if s is None:
        return ""
    s = str(s)
    s = s.replace("\r", " ").replace("\n", " ").replace("\u2028", " ").replace("\u2029", " ")
    s = RE_URL.sub(" ", s)
    s = RE_WS.sub(" ", s).strip()
    return s

def clip(s: str, n=SHOW_LEN) -> str:
    s = pretty(s)
    return s if len(s) <= n else s[:n] + "…"

def list_train_csv_paths():
    paths = []
    for fname in CSV_FILES:
        p = os.path.join(DATA_DIR, fname)
        if os.path.exists(p):
            paths.append(p)
        else:
            print(f"[WARN] missing train file: {p}")
    return paths

def detect_uid_text_cols(df: pd.DataFrame):
    cols = set(df.columns)
    if "user_id" in cols and "content" in cols:
        return "user_id", "content"
    # 兜底：尽量匹配
    uid_candidates = ["user_id", "uid", "源用户id"]
    text_candidates = ["content", "正文", "微博正文", "内容", "text"]
    uid_col = next((c for c in uid_candidates if c in cols), None)
    text_col = next((c for c in text_candidates if c in cols), None)
    if not uid_col or not text_col:
        raise RuntimeError(f"无法识别列名，现有列={list(df.columns)}")
    return uid_col, text_col

def collect_posts_for_uids(target_uids, csv_paths):
    collected = {uid: [] for uid in target_uids}
    # 扫描训练文件，命中就收集，收满就提前停
    for path in csv_paths:
        if all(len(collected[u]) >= MAX_POSTS_PER_USER for u in target_uids):
            break

        fname = os.path.basename(path)
        try:
            head = pd.read_csv(path, nrows=5, dtype=str, on_bad_lines="skip", encoding="utf-8")
            uid_col, text_col = detect_uid_text_cols(head)
        except Exception as e:
            print(f"[WARN] skip {fname}: {e}")
            continue

        reader = pd.read_csv(
            path, chunksize=CHUNK_SIZE, dtype=str,
            usecols=[uid_col, text_col],
            on_bad_lines="skip", encoding="utf-8"
        )

        for chunk in tqdm(reader, desc=f"[scan {fname}]", unit="chunk"):
            sub = chunk[chunk[uid_col].isin(target_uids)]
            if sub.empty:
                continue
            for uid, txt in zip(sub[uid_col].tolist(), sub[text_col].tolist()):
                if len(collected[uid]) >= MAX_POSTS_PER_USER:
                    continue
                t = pretty(txt)
                if not t:
                    continue
                collected[uid].append({"month": fname, "text": t})
            if all(len(collected[u]) >= MAX_POSTS_PER_USER for u in target_uids):
                break
    return collected

def top_hashtags(texts, k=10):
    c = Counter()
    for t in texts:
        c.update(RE_HASHTAG.findall(t))
    return c.most_common(k)

def top_ats(texts, k=10):
    c = Counter()
    for t in texts:
        c.update(RE_AT.findall(t))
    return c.most_common(k)

def build_tfidf_keywords(user_texts_map, k=15):
    """
    用字符 ngram 的 TF-IDF 取每个用户的 top 关键词
    不依赖分词，中文可用
    """
    uids = list(user_texts_map.keys())
    docs = [" ".join(user_texts_map[uid]) for uid in uids]

    # ======== 关键词提取：用“词/片段”而不是 char ngram ========
    RE_FORWARD = re.compile(r"(//\s*@[\w\-_·\u4e00-\u9fff]{1,30}:)+")
    RE_URL2 = re.compile(r"http[s]?://\S+|www\.\S+")
    RE_WEBLINK = re.compile(r"网页链接|显示地图|展开全文|转发理由:?", re.IGNORECASE)
    
    # 把明显没信息量的 token 扔掉（你可以继续扩充）
    STOP_TOKENS = set([
        "转发", "理由", "转发理由", "网页链接", "展开全文",
        "哈哈", "哈哈哈", "哈哈哈哈", "啊", "啊啊", "嗯", "嗯嗯",
        "的", "了", "是", "我", "你", "他", "她", "它", "我们", "你们", "他们",
    ])
    
    def normalize_for_keywords(text: str) -> str:
        text = str(text)
        text = text.replace("\r", " ").replace("\n", " ")
        text = RE_FORWARD.sub(" ", text)
        text = RE_URL2.sub(" ", text)
        text = RE_WEBLINK.sub(" ", text)
        text = RE_REPEAT_A.sub("啊", text)

        # 只保留：中文/英文/数字/#/@，其他当分隔符
        # text = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9#@]+", " ", text)
        text = re.sub(r"[^\u4e00-\u9fffA-Za-z#@]+", " ", text)

        text = RE_WS.sub(" ", text).strip()
        return text
    
    def tokenize(text: str):
        text = normalize_for_keywords(text)
    
        tokens = []
    
        # 1) 话题：#xxx# 作为整体 token（很有信息量）
        for t in RE_HASHTAG.findall(text):
            t = t.strip()
            if 2 <= len(t) <= 20:
                tokens.append(f"TAG_{t}")
    
        # 2) @用户：也可保留（但容易引入粉丝团名字；你也可以选择不加）
        for u in RE_AT.findall(text):
            u = u.strip()
            if 2 <= len(u) <= 20:
                tokens.append(f"AT_{u}")
    
        # 3) 正文 token：用正则抓“连续中文片段/英文词/数字”
        # 连续中文 2~6 个字比较像词；英文>=2；数字>=2（避免 1.5 这种碎片）
        for m in re.findall(r"[\u4e00-\u9fff]{2,6}|[A-Za-z]{2,}", text):
            if m in STOP_TOKENS:
                continue
            # 过滤全是数字、或过短
            if len(m) < 2:
                continue
            tokens.append(m)
    
        return tokens
    
    vec = TfidfVectorizer(
        tokenizer=tokenize,
        token_pattern=None,     # 重要：用了 tokenizer 就要关掉默认 token_pattern
        ngram_range=(1, 2),     # 词 + 词对（能抓到“新冠 疫情”“春晚 联排”这种）
        min_df=2,
        max_df=0.6,             # 太常见的词直接当背景噪声
        max_features=30000
    )

    X = vec.fit_transform(docs)  # (U, F)
    feats = np.array(vec.get_feature_names_out())

    uid2kw = {}
    for i, uid in enumerate(uids):
        row = X.getrow(i)
        if row.nnz == 0:
            uid2kw[uid] = []
            continue
        idx = row.indices
        val = row.data
        top = np.argsort(-val)[:k]
        uid2kw[uid] = [(feats[idx[j]], float(val[j])) for j in top]
    return uid2kw

def overlap_keywords(kws_a, kws_b, k=10):
    set_a = {w for w, _ in kws_a}
    set_b = {w for w, _ in kws_b}
    inter = list(set_a & set_b)
    inter.sort()
    return inter[:k]

def main():
    if not os.path.exists(TOPK_JSON):
        raise RuntimeError(f"缺少 {TOPK_JSON}，先生成 TopK 检索结果")

    topk = json.load(open(TOPK_JSON, "r", encoding="utf-8"))
    query_uid = topk.get("query_user_id", "6960577067")

    # 先拿前 20 当候选，后面选“能命中训练文件”的前 5 个
    candidates = [r for r in topk["results"][:20] if r.get("user_id")]
    candidate_uids = list(dict.fromkeys([r["user_id"] for r in candidates]))

    csv_paths = list_train_csv_paths()
    collected = collect_posts_for_uids(candidate_uids, csv_paths)

    picked = []
    for r in candidates:
        uid = r["user_id"]
        if collected.get(uid):
            picked.append(r)
        if len(picked) >= 5:
            break
    if not picked:
        picked = candidates[:5]

    picked_uids = [r["user_id"] for r in picked]

    # 读 query 用户的 cleaned_user 内容（用于对比）
    query_clean_path = os.path.join(PROJECT_ROOT, "artifacts", "cleaned_user", f"{query_uid}_clean.csv")
    if os.path.exists(query_clean_path):
        dfq = pd.read_csv(query_clean_path, dtype=str, on_bad_lines="skip")
        qtexts = dfq.get("content_clean", pd.Series([], dtype=str)).astype(str).map(str.strip).tolist()
        qtexts = [t for t in qtexts if t]
        qtexts = [pretty(t) for t in qtexts[:MAX_POSTS_PER_USER]]
    else:
        qtexts = []

    # 准备 TF-IDF：包含 query + top5
    user_texts_map = {}
    user_texts_map[f"QUERY::{query_uid}"] = qtexts if qtexts else []
    for uid in picked_uids:
        user_texts_map[uid] = [p["text"] for p in collected.get(uid, [])]

    uid2kw = build_tfidf_keywords(user_texts_map, k=20)

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = []
    lines.append(f"# Top5 相似用户：为什么像（query={query_uid}）")
    lines.append("")
    lines.append(f"- 生成时间：{now}")
    lines.append(f"- 扫描训练文件：{', '.join(CSV_FILES)}")
    lines.append(f"- 每个用户抽样微博上限：{MAX_POSTS_PER_USER}")
    lines.append("")

    lines.append("## 相似用户（优先选能在训练文件命中的前 5 个）")
    for r in picked:
        lines.append(f"- rank={r['rank']} user_id={r['user_id']} cosine={r['cosine']:.4f}  命中微博={len(collected.get(r['user_id'], []))}")
    lines.append("")

    # Query 摘要
    if qtexts:
        lines.append("## Query 用户摘要（来自 artifacts/cleaned_user 的 content_clean）")
        q_tags = top_hashtags(qtexts, 10)
        q_ats = top_ats(qtexts, 10)
        q_kw = uid2kw.get(f"QUERY::{query_uid}", [])[:15]
        if q_tags:
            lines.append("话题Top： " + ", ".join([f"#{t}#×{c}" for t, c in q_tags]))
        if q_ats:
            lines.append("@用户Top： " + ", ".join([f"@{u}×{c}" for u, c in q_ats]))
        if q_kw:
            lines.append("关键词Top（char ngram）： " + ", ".join([w for w, _ in q_kw[:12]]))
        lines.append("示例微博：")
        for i, t in enumerate(qtexts[:5], 1):
            lines.append(f"{i}. {clip(t)}")
        lines.append("")
    else:
        lines.append("## Query 用户摘要")
        lines.append("> 未找到 query 的 cleaned_user 文件，跳过对比摘要。")
        lines.append("")

    # 每个相似用户：摘要 + 与 query 的关键词交集
    q_kw_list = uid2kw.get(f"QUERY::{query_uid}", [])
    for r in picked:
        uid = r["user_id"]
        posts = collected.get(uid, [])
        texts = [p["text"] for p in posts]
        lines.append(f"## rank={r['rank']} user_id={uid}（cosine={r['cosine']:.4f}）")
        if not texts:
            lines.append("> 在训练文件子集中未命中该用户微博。")
            lines.append("")
            continue

        tags = top_hashtags(texts, 10)
        ats = top_ats(texts, 10)
        kws = uid2kw.get(uid, [])[:15]
        if tags:
            lines.append("话题Top： " + ", ".join([f"#{t}#×{c}" for t, c in tags]))
        if ats:
            lines.append("@用户Top： " + ", ".join([f"@{u}×{c}" for u, c in ats]))
        if kws:
            lines.append("关键词Top（char ngram）： " + ", ".join([w for w, _ in kws[:12]]))

        if q_kw_list and kws:
            inter = overlap_keywords(q_kw_list, kws, k=15)
            if inter:
                lines.append("与 Query 关键词交集（解释“为什么像”的线索）： " + ", ".join(inter))
        lines.append("抽样微博：")
        for i, p in enumerate(posts[:8], 1):
            lines.append(f"{i}. ({p['month']}) {clip(p['text'])}")
        lines.append("")

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[DONE] report -> {OUT_MD}")

if __name__ == "__main__":
    main()
