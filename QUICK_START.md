# 快速开始：训练对比

## 立即运行

```bash
# 使用GPU 8，训练1000 episodes（约30-60分钟）
python scripts/compare_training.py \
    --env_name=ovcA7 \
    --total_epi=1000 \
    --seed=0 \
    --n_env=4 \
    --device=cuda \
    --gpu=8

# 快速测试（500 episodes，约15-20分钟）
python scripts/compare_training.py \
    --env_name=ovcA7 \
    --total_epi=500 \
    --seed=0 \
    --gpu=8

# 使用其他GPU
python scripts/compare_training.py \
    --env_name=ovcA7 \
    --total_epi=1000 \
    --gpu=3  # 使用GPU 3
```

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--env_name` | ovcA7 | 环境名称 |
| `--total_epi` | 1000 | 训练episodes |
| `--seed` | 0 | 随机种子 |
| `--n_env` | 4 | 并行环境数 |
| `--device` | cuda | 设备 |
| `--gpu` | None | GPU编号 |

## 输出示例

```
================================================================================
训练对比实验
================================================================================
环境: ovcA7
训练episodes: 1000
随机种子: 0
并行环境数: 4
GPU: 8

[1/2] 训练原版ACAC...
...
训练完成: Baseline_ACAC
  平均训练回报: 47.32 ± 3.45

[2/2] 训练Goal-Conditioned ACAC...
...
训练完成: Goal_Conditioned_ACAC
  平均训练回报: 51.28 ± 3.12

================================================================================
性能对比
================================================================================

训练性能:
  原版ACAC:           47.32 ± 3.45
  Goal-Conditioned:   51.28 ± 3.12
  改善:               +8.37%

结果已保存到: data/comparison_results/comparison_ovcA7_seed0.json
```

## 查看GPU使用情况

```bash
# 查看所有GPU
nvidia-smi

# 查看GPU 8
nvidia-smi -i 8
```

## 故障排除

### GPU内存不足
```bash
# 减少并行环境数
--n_env=2
```

### 训练太慢
```bash
# 减少episodes
--total_epi=500
```
