# -*- coding: utf-8 -*-
import os

# src 目录（config.py 所在目录）
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
# 项目根目录：.../social_computing
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
# 数据目录：.../social_computing/data
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
# 产物目录：.../social_computing/artifacts/user_profile_offline
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts", "user_profile_offline")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# 13 个文件：2019-12.csv ~ 2020-12.csv
# CSV_FILES = [
#     "2019-12.csv",
#     "2020-01.csv", "2020-02.csv", "2020-03.csv", "2020-04.csv", "2020-05.csv", "2020-06.csv",
#     "2020-07.csv", "2020-08.csv", "2020-09.csv", "2020-10.csv", "2020-11.csv", "2020-12.csv",
# ]
CSV_FILES = [
    "2019-12.csv",
    "2020-01.csv",  "2020-05.csv", "2020-06.csv",
    "2020-07.csv", "2020-08.csv",  "2020-10.csv", "2020-11.csv", 
]
# CSV_FILES = [
#     "2019-12.csv",
# ]

# SQLite 累计库（断点续跑）
AGG_DB_PATH = os.path.join(ARTIFACTS_DIR, "user_agg.sqlite")

# 用户id
# DEFAULT_USER_ID = "6960577067"
DEFAULT_USER_ID = "6960577067"


# 最终向量库输出
USER_IDS_PATH = os.path.join(ARTIFACTS_DIR, "user_ids.txt")
USER_VECTORS_NPY = os.path.join(ARTIFACTS_DIR, "user_vectors.npy")
META_JSON = os.path.join(ARTIFACTS_DIR, "meta.json")
STAGE1_DONE_LOG = os.path.join(ARTIFACTS_DIR, "stage1_done.log")


# 模型配置
MODEL_NAME = "bert-base-chinese"
MAX_LENGTH = 256
BATCH_SIZE = 512
CHUNK_SIZE = 2000

# 聚合策略：加权（按 like_num）
USE_LIKE_WEIGHT = True
LIKE_WEIGHT_ALPHA = 1.0
L2_NORMALIZE = True
