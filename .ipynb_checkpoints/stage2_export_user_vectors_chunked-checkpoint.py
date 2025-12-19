# -*- coding: utf-8 -*-
"""
Stage2 (chunked): 从 Stage1 的 SQLite 聚合库分批导出用户向量，避免一次性载入内存导致 Killed

输出（默认路径与现有工程保持一致）：
- artifacts/user_profile_offline/user_ids.txt
- artifacts/user_profile_offline/user_vectors.npy   (memmap 写入)
- artifacts/user_profile_offline/meta.json
- artifacts/user_profile_offline/export_progress.json  (断点续跑)
"""

import os
import json
import sqlite3
import time
from typing import Optional, Tuple

import numpy as np
from tqdm import tqdm

from config import AGG_DB_PATH, PROJECT_ROOT, USE_LIKE_WEIGHT

OUT_DIR = os.path.join(PROJECT_ROOT, "artifacts", "user_profile_offline")
os.makedirs(OUT_DIR, exist_ok=True)

IDS_PATH = os.path.join(OUT_DIR, "user_ids.txt")
VEC_PATH = os.path.join(OUT_DIR, "user_vectors.npy")
META_PATH = os.path.join(OUT_DIR, "meta.json")
PROGRESS_PATH = os.path.join(OUT_DIR, "export_progress.json")


BATCH_USERS = 100_000          # 每批导出多少用户（可根据机器内存调：50k/100k/200k）
DTYPE = np.float32            # 与 Stage1 存储基本一致（一般是 float32）
TABLE_NAME = "user_agg"       # 你的 UserAggStore 默认表名大概率就是这个；不一致可改


def _load_progress() -> dict:
    if os.path.exists(PROGRESS_PATH):
        with open(PROGRESS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "last_user_id": "",   # 游标：上一次导出的最后一个 user_id
        "written": 0,         # 已写入向量的用户数（行号）
        "total": None,
        "dim": None,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _save_progress(p: dict):
    with open(PROGRESS_PATH, "w", encoding="utf-8") as f:
        json.dump(p, f, ensure_ascii=False, indent=2)


def _detect_schema(conn: sqlite3.Connection) -> Tuple[int, str, str, str]:
    """
    返回 (dim, sum_col, count_col, wsum_col, wcount_col) 中的列名（根据实际表结构探测）
    你如果确定列名，也可以直接写死。
    """
    cur = conn.execute(f"PRAGMA table_info({TABLE_NAME})")
    cols = [r[1] for r in cur.fetchall()]  # name 在第2列
    # 常见列名猜测
    sum_col = "sum_vec" if "sum_vec" in cols else ("vec_sum" if "vec_sum" in cols else None)
    count_col = "count" if "count" in cols else ("n" if "n" in cols else None)
    wsum_col = "wsum_vec" if "wsum_vec" in cols else ("wvec_sum" if "wvec_sum" in cols else None)
    wcount_col = "wcount" if "wcount" in cols else ("w_n" if "w_n" in cols else None)

    if sum_col is None or count_col is None:
        raise RuntimeError(f"[export] 无法识别聚合列名。表 {TABLE_NAME} 列={cols}")

    # 通过拿一条记录的 blob 长度推 dim
    row = conn.execute(
        f"SELECT {sum_col} FROM {TABLE_NAME} WHERE {sum_col} IS NOT NULL LIMIT 1"
    ).fetchone()
    if not row or row[0] is None:
        raise RuntimeError("[export] SQLite 里没有可用的向量 blob")
    blob = row[0]
    # 推断 dim：blob 字节数 / 4 (float32) 或 /8(float64)
    if len(blob) % 4 == 0:
        dim = len(blob) // 4
    elif len(blob) % 8 == 0:
        dim = len(blob) // 8
    else:
        raise RuntimeError(f"[export] 无法从 blob 推断维度，blob_bytes={len(blob)}")

    return dim, sum_col, count_col, wsum_col, wcount_col


def _count_users(conn: sqlite3.Connection) -> int:
    row = conn.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}").fetchone()
    return int(row[0])


def _open_memmap(total: int, dim: int, resume_written: int) -> np.memmap:
    """
    创建或打开 .npy memmap 文件，并保证 shape=(total, dim)
    """
    if os.path.exists(VEC_PATH):
        mm = np.load(VEC_PATH, mmap_mode="r+")
        if mm.shape != (total, dim):
            raise RuntimeError(f"[export] 现有 {VEC_PATH} shape={mm.shape} 与期望 {(total, dim)} 不一致")
        return mm
    # 新建 memmap（np.lib.format.open_memmap 会写正确的 npy header）
    mm = np.lib.format.open_memmap(
        VEC_PATH,
        mode="w+",
        dtype=DTYPE,
        shape=(total, dim),
    )
    # 如果是续跑但文件不存在，说明你删除了 vec 文件：那 ids 也应重来
    if resume_written != 0:
        print("[WARN] vectors 文件不存在但 progress 显示已写入，建议删除 progress 重新导出。")
    return mm


def _open_ids_file(resume_written: int):
    """
    ids 文件按行追加，和 memmap 行号严格对齐。
    """
    if resume_written == 0:
        return open(IDS_PATH, "w", encoding="utf-8")
    # 续跑：追加
    return open(IDS_PATH, "a", encoding="utf-8")


def _blob_to_vec(blob: bytes, dim: int) -> np.ndarray:
    # 优先按 float32 解析
    if len(blob) == dim * 4:
        v = np.frombuffer(blob, dtype=np.float32)
        return v.astype(DTYPE, copy=False)
    # 备选 float64
    if len(blob) == dim * 8:
        v = np.frombuffer(blob, dtype=np.float64).astype(DTYPE)
        return v
    # 兜底：按 float32 截断/报错
    raise RuntimeError(f"[export] blob 大小异常: bytes={len(blob)}, dim={dim}")


def export_chunked():
    t0 = time.time()
    conn = sqlite3.connect(AGG_DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA temp_store=MEMORY;")

    dim, sum_col, count_col, wsum_col, wcount_col = _detect_schema(conn)
    total = _count_users(conn)

    prog = _load_progress()
    if prog.get("total") is None:
        prog["total"] = total
    if prog.get("dim") is None:
        prog["dim"] = dim

    last_user_id = prog.get("last_user_id", "")
    written = int(prog.get("written", 0))

    if prog["total"] != total or prog["dim"] != dim:
        raise RuntimeError(f"[export] progress 与当前库不一致：progress(total={prog['total']},dim={prog['dim']}) "
                           f"db(total={total},dim={dim})")

    mm = _open_memmap(total=total, dim=dim, resume_written=written)
    f_ids = _open_ids_file(resume_written=written)

    print(f"[INFO] agg_db={AGG_DB_PATH}")
    print(f"[INFO] total_users={total}, dim={dim}, batch={BATCH_USERS}")
    print(f"[INFO] resume: written={written}, last_user_id={last_user_id!r}")
    print(f"[INFO] out: {IDS_PATH}")
    print(f"[INFO] out: {VEC_PATH}")

    pbar = tqdm(total=total, initial=written, desc="[export users]", unit="users")

    while True:
        # 用 user_id 排序 + 游标分页（要求 user_id 有索引/主键，通常是）
        sql = (f"SELECT user_id, {sum_col}, {count_col}, {wsum_col}, {wcount_col} "
               f"FROM {TABLE_NAME} "
               f"WHERE user_id > ? "
               f"ORDER BY user_id "
               f"LIMIT ?")
        rows = conn.execute(sql, (last_user_id, BATCH_USERS)).fetchall()
        if not rows:
            break

        for (uid, sum_blob, cnt, wsum_blob, wcnt) in rows:
            if uid is None:
                continue

            # 选择导出加权还是非加权向量
            if USE_LIKE_WEIGHT and (wsum_blob is not None) and (wcnt is not None) and float(wcnt) > 0:
                v_sum = _blob_to_vec(wsum_blob, dim)
                v = v_sum / float(wcnt)
            else:
                v_sum = _blob_to_vec(sum_blob, dim)
                c = float(cnt) if cnt is not None else 0.0
                if c <= 0:
                    continue
                v = v_sum / c

            # 写入 memmap
            mm[written, :] = v
            # 写入 ids
            f_ids.write(str(uid) + "\n")

            written += 1
            last_user_id = uid
            pbar.update(1)

        # 刷盘 + 存进度（断点续跑的关键）
        mm.flush()
        f_ids.flush()

        prog["written"] = written
        prog["last_user_id"] = last_user_id
        prog["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save_progress(prog)

    pbar.close()
    f_ids.close()
    mm.flush()
    conn.close()

    meta = {
        "agg_db": AGG_DB_PATH,
        "total_users_db": total,
        "exported_users": written,
        "dim": dim,
        "dtype": str(DTYPE),
        "use_like_weight": bool(USE_LIKE_WEIGHT),
        "table": TABLE_NAME,
        "vectors_path": VEC_PATH,
        "ids_path": IDS_PATH,
        "progress_path": PROGRESS_PATH,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[DONE] exported_users={written}/{total} -> {VEC_PATH}")
    print(f"[DONE] ids -> {IDS_PATH}")
    print(f"[DONE] meta -> {META_PATH}")


if __name__ == "__main__":
    export_chunked()
