#!/bin/bash
# 快速对比脚本：使用较少的episodes快速验证

# 可以通过环境变量指定GPU: GPU=3 bash scripts/quick_compare.sh
GPU=${GPU:-0}

echo "=================================="
echo "快速训练对比实验"
echo "=================================="
echo ""
echo "配置:"
echo "  - 环境: ovcA7 (Overcooked Map A)"
echo "  - 训练episodes: 500"
echo "  - 评估频率: 50 episodes"
echo "  - 并行环境: 4"
echo "  - GPU: $GPU"
echo "  - 预计时间: 10-15分钟"
echo ""

cd "$(dirname "$0")/.."

python scripts/compare_training.py \
    --env_name=ovcA7 \
    --total_epi=500 \
    --seed=0 \
    --n_env=4 \
    --eval_freq=50 \
    --eval_num_epi=10 \
    --device=cuda \
    --gpu=$GPU

echo ""
echo "=================================="
echo "实验完成！"
echo "=================================="
