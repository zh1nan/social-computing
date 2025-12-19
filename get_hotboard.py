import json
import os
from uapi import UapiClient
from uapi.errors import UapiError

# ========= 路径设置 =========
# 当前脚本所在目录：.../social_computing/src
SRC_DIR = os.path.dirname(os.path.abspath(__file__))

# 项目根目录：.../social_computing
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))

# 热点数据输出目录
HOT_DIR = os.path.join(PROJECT_ROOT, "artifacts", "hot_data")
os.makedirs(HOT_DIR, exist_ok=True)

OUT_PATH = os.path.join(HOT_DIR, "weibo_hot_list.json")
# ===========================

client = UapiClient("https://uapis.cn")

try:
    # 1. 获取数据
    result = client.misc.get_misc_hotboard(type="weibo")
    print("获取成功，正在保存...")

    # 2. 保存为 JSON 文件
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    print(f"文件已保存为: {OUT_PATH}")

except UapiError as exc:
    print(f"API error: {exc}")
except Exception as e:
    print(f"保存文件失败: {e}")
