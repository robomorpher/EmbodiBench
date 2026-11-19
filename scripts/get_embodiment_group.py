import os
from pathlib import Path
from argparse import ArgumentParser
import random
import csv
from collections import defaultdict

def save_pairs(txt_path, pairs):
    with open(txt_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # 确保写入字符串
        writer.writerows([[str(a), str(b)] for a, b in pairs])

parser = ArgumentParser()
parser.add_argument("project_name", type=str)
parser.add_argument("target_num", type=int)
args = parser.parse_args()
project_name = args.project_name
target_num = args.target_num

current_file_path = Path(__file__).resolve()
parent_directory = current_file_path.parent
random_embodiment_dir = (parent_directory / f"../MorphGen/embodiments/{project_name}").resolve()

root = Path(random_embodiment_dir)
assert root.is_dir(), f"Missing: {root}"

# 一次性索引所有 robo 目录及其 single_arm_*.urdf
# （用 scandir/iterdir 列出目录；再对每个目录做一次 glob）

robot_num = len([p for p in root.iterdir() if p.is_dir() and p.name.startswith("robo")])

success_list = []

# 预构建：每个 robo 目录 -> 其 urdf 列表（Path）
for idx in range(robot_num):
    d = Path(random_embodiment_dir) / f"robo{idx}"
    urdfs = list(d.glob("single_arm.urdf"))
    if urdfs:
        success_list.append(idx)  # 只保留非空目录

assert len(success_list) > 0, "0 single_arm.urdf"

# 随机采样
result_list = []
for _ in range(target_num):
    left_idx = random.randrange(robot_num)  
    while not left_idx in success_list:
        left_idx = random.randrange(robot_num)  
        
    right_idx = random.randrange(robot_num)
    while not right_idx in success_list:
        right_idx = random.randrange(robot_num)  
    result_list.append([left_idx, right_idx])

# 保存
out_txt = root / "embodiment_group.txt"  # 与你原路径等价
out_txt.parent.mkdir(parents=True, exist_ok=True)
save_pairs(out_txt, result_list)
print(f"Saved {len(result_list)} pairs to {out_txt}")
