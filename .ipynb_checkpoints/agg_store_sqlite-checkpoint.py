# -*- coding: utf-8 -*-
import sqlite3
import numpy as np
from typing import Dict, Tuple

def _to_blob(vec: np.ndarray) -> bytes:
    return vec.astype(np.float32).tobytes()

def _from_blob(blob: bytes, dim: int) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32, count=dim)

class UserAggStore:
    """
    在 SQLite 里做用户向量累计：
    - sum_vec: 向量和
    - count: 条数
    - wsum_vec: 加权向量和（可选）
    - wcount: 权重和
    并记录每个文件处理到哪里，支持断点续跑。
    """
    def __init__(self, db_path: str, dim: int):
        self.db_path = db_path
        self.dim = dim
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_tables()

    def _init_tables(self):
        self.conn.execute("""
        CREATE TABLE IF NOT EXISTS user_agg (
            user_id TEXT PRIMARY KEY,
            sum_vec BLOB NOT NULL,
            count INTEGER NOT NULL,
            wsum_vec BLOB NOT NULL,
            wcount REAL NOT NULL
        );
        """)
        self.conn.execute("""
        CREATE TABLE IF NOT EXISTS progress (
            file_name TEXT PRIMARY KEY,
            rows_done INTEGER NOT NULL
        );
        """)
        self.conn.commit()

    def get_rows_done(self, file_name: str) -> int:
        cur = self.conn.execute("SELECT rows_done FROM progress WHERE file_name = ?", (file_name,))
        row = cur.fetchone()
        return int(row[0]) if row else 0

    def set_rows_done(self, file_name: str, rows_done: int):
        self.conn.execute("""
        INSERT INTO progress(file_name, rows_done) VALUES(?, ?)
        ON CONFLICT(file_name) DO UPDATE SET rows_done=excluded.rows_done
        """, (file_name, rows_done))
        self.conn.commit()

    def upsert_batch(
        self,
        batch_updates: Dict[str, Tuple[np.ndarray, int, np.ndarray, float]],
    ):
        """
        batch_updates[user_id] = (sum_add, count_add, wsum_add, wcount_add)
        """
        cur = self.conn.cursor()
        cur.execute("BEGIN;")

        for user_id, (sum_add, count_add, wsum_add, wcount_add) in batch_updates.items():
            # 先查旧值
            row = cur.execute(
                "SELECT sum_vec, count, wsum_vec, wcount FROM user_agg WHERE user_id=?",
                (user_id,)
            ).fetchone()

            if row is None:
                cur.execute(
                    "INSERT INTO user_agg(user_id, sum_vec, count, wsum_vec, wcount) VALUES(?,?,?,?,?)",
                    (user_id, _to_blob(sum_add), int(count_add), _to_blob(wsum_add), float(wcount_add))
                )
            else:
                old_sum = _from_blob(row[0], self.dim)
                old_count = int(row[1])
                old_wsum = _from_blob(row[2], self.dim)
                old_wcount = float(row[3])

                new_sum = old_sum + sum_add
                new_count = old_count + int(count_add)
                new_wsum = old_wsum + wsum_add
                new_wcount = old_wcount + float(wcount_add)

                cur.execute(
                    "UPDATE user_agg SET sum_vec=?, count=?, wsum_vec=?, wcount=? WHERE user_id=?",
                    (_to_blob(new_sum), new_count, _to_blob(new_wsum), new_wcount, user_id)
                )

        cur.execute("COMMIT;")

    def iter_users(self):
        """
        逐条遍历，避免一次性拉爆内存
        """
        cur = self.conn.execute("SELECT user_id, sum_vec, count, wsum_vec, wcount FROM user_agg")
        for user_id, sum_blob, count, wsum_blob, wcount in cur:
            yield user_id, sum_blob, int(count), wsum_blob, float(wcount)

    def close(self):
        self.conn.close()
