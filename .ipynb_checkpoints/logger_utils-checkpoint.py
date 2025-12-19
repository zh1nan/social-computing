# -*- coding: utf-8 -*-
import os
from datetime import datetime

def append_csv_done(log_path: str, idx: int, total: int, fname: str, rows_done: int, note: str = ""):
    """
    追加一行完成日志：
    例如：2025-12-17 23:20:11  [1/13] DONE 2019-12.csv rows=47134 note=...
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{ts}\t[{idx}/{total}]\tDONE\t{fname}\trows={rows_done}"
    if note:
        line += f"\tnote={note}"
    line += "\n"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line)
