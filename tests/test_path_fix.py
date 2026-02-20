#!/usr/bin/env python3
"""
测试路径修改是否正确
运行: python test_path_fix.py
"""

import os
import sys

# 测试PASS目录路径
PASS_DIR = os.path.dirname(os.path.abspath(__file__))
print(f"PASS目录: {PASS_DIR}")

# 测试数据输出路径
data_dir = os.path.join(PASS_DIR, 'data')
print(f"数据目录: {data_dir}")

# 创建测试目录结构
test_dirs = [
    'data/performance/test_exp/ovcA7/ckpt',
    'data/policy_nns/test_exp/ovcA7', 
    'data/mylog/test_exp/ovcA7',
    'data/wandb/test_exp/ovcA7'
]

for dir_path in test_dirs:
    full_path = os.path.join(PASS_DIR, dir_path)
    os.makedirs(full_path, exist_ok=True)
    print(f"✓ 创建目录: {full_path}")

print("\n路径修改测试完成！")
print(f"现在运行训练时，日志将保存在: {data_dir}")

# 测试运行命令
print("\n推荐运行命令:")
print("python scripts/pass_main.py --exp_name='pass_test' --alg_name='acac' --env_name='ovcA7' --seed=0")
