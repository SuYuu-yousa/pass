# 训练对比使用指南

## 概述

本指南说明如何在真实Overcooked环境中对比**原版ACAC**和**Goal-Conditioned ACAC**的性能。

**当前框架完全支持原版ACAC**，通过`use_goal_conditioned=false`参数即可使用。

---

## 快速开始

### 方法1: 使用快速对比脚本（推荐）

```bash
# 快速测试（500 episodes，约10-15分钟）
cd /remote-home/share/dmb_nas/chenlingrui/MARL/MARL/PASS
bash scripts/quick_compare.sh
```

**配置**:
- 环境: ovcA7 (Overcooked Map A)
- 训练episodes: 500
- 评估频率: 每50 episodes
- 并行环境: 4
- 预计时间: 10-15分钟

### 方法2: 使用Python脚本（自定义参数）

```bash
# 基本用法
python scripts/compare_training.py \
    --env_name=ovcA7 \
    --total_epi=1000 \
    --seed=0

# 完整参数
python scripts/compare_training.py \
    --env_name=ovcA7 \
    --total_epi=1000 \
    --seed=0 \
    --n_env=4 \
    --eval_freq=100 \
    --eval_num_epi=10 \
    --device=cuda
```

---

## 参数说明

### 关键参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--env_name` | ovcA7 | 环境名称（ovcA7/ovcB7/ovcC7） |
| `--total_epi` | 1000 | 训练episode数 |
| `--seed` | 0 | 随机种子 |
| `--n_env` | 4 | 并行环境数 |
| `--eval_freq` | 100 | 评估频率 |
| `--eval_num_epi` | 10 | 每次评估的episode数 |
| `--device` | cuda | 设备（cuda/cpu） |

### 环境选项

```bash
# Overcooked Map A（默认）
--env_name=ovcA7

# Overcooked Map B
--env_name=ovcB7

# Overcooked Map C
--env_name=ovcC7
```

---

## 输出说明

### 训练过程输出

```
==================================================
开始训练: Baseline_ACAC
==================================================

开始训练 1000 episodes...
Episode 100/1000: Return=45.2, Steps=200
Episode 200/1000: Return=48.5, Steps=200
...

训练完成: Baseline_ACAC
  平均训练回报: 47.32 ± 3.45
  平均评估回报: 49.12 ± 2.87
```

### 性能对比输出

```
==================================================
性能对比
==================================================

训练性能:
  原版ACAC:           47.32 ± 3.45
  Goal-Conditioned:   51.28 ± 3.12
  改善:               +8.37%

评估性能:
  原版ACAC:           49.12 ± 2.87
  Goal-Conditioned:   52.45 ± 2.65
  改善:               +6.78%

统计显著性:
  t统计量: 2.3456
  p值: 0.0234
  结论: 差异显著 (p < 0.05)
```

### 结果文件

结果自动保存到：
```
data/comparison_results/comparison_ovcA7_seed0.json
```

包含：
- 训练回报曲线
- 评估回报曲线
- 统计指标
- 实验配置

---

## 实验建议

### 快速验证（10-20分钟）
```bash
python scripts/compare_training.py \
    --env_name=ovcA7 \
    --total_epi=500 \
    --n_env=4
```

### 标准实验（30-60分钟）
```bash
python scripts/compare_training.py \
    --env_name=ovcA7 \
    --total_epi=2000 \
    --n_env=8 \
    --eval_freq=100
```

### 完整实验（2-4小时）
```bash
python scripts/compare_training.py \
    --env_name=ovcA7 \
    --total_epi=10000 \
    --n_env=8 \
    --eval_freq=200
```

### 多种子实验（推荐）
```bash
# 运行多个随机种子
for seed in 0 1 2 3 4; do
    python scripts/compare_training.py \
        --env_name=ovcA7 \
        --total_epi=2000 \
        --seed=$seed \
        --n_env=8
done
```

---

## 预期结果

### 根据PHASE1评估标准

**目标**:
- 训练收敛速度: 不低于baseline的90%
- 最终性能: 不低于baseline的95%
- Goal影响度: 不同Goal下策略KL散度 > 0.1

**预期性能**:
```
Environment: Overcooked-A (ovcA7)
Baseline ACAC: 平均回报 ~45 (1000 episodes)
Goal-Conditioned ACAC: 平均回报 > 42.75 (目标: 95%以上)
理想情况: 平均回报 > 47 (提升 > 4%)
```

---

## 故障排除

### 问题1: CUDA内存不足
```bash
# 解决方案1: 减少并行环境数
--n_env=2

# 解决方案2: 使用CPU
--device=cpu
```

### 问题2: 训练速度慢
```bash
# 解决方案1: 增加并行环境
--n_env=8

# 解决方案2: 减少评估频率
--eval_freq=200
```

### 问题3: 环境创建失败
```bash
# 检查环境是否正确安装
python -c "import gym; env = gym.make('Overcooked-MA-v1'); print('OK')"
```

---

## 高级用法

### 自定义Goal生成器

修改`scripts/compare_training.py`中的Goal生成器类型：

```python
# 第45行附近
if use_goal:
    args.goal_generator_type = "random"  # 可选: "static", "round_robin", "observation"
```

### 调整超参数

```bash
python scripts/compare_training.py \
    --env_name=ovcA7 \
    --total_epi=2000 \
    --a_lr=0.0005 \
    --c_lr=0.001 \
    --goal_dim=128 \
    --num_goals=12
```

### 保存训练模型

在`compare_training.py`中添加：

```python
# 训练完成后
torch.save(model.controller.state_dict(), 
           f'models/{run_name}_controller.pth')
```

---

## 结果分析

### 查看结果文件

```bash
# 查看JSON结果
cat data/comparison_results/comparison_ovcA7_seed0.json | jq .

# 提取关键指标
cat data/comparison_results/comparison_ovcA7_seed0.json | \
    jq '{baseline: .baseline.mean_train_return, goal: .goal_conditioned.mean_train_return}'
```

### 绘制训练曲线

```python
import json
import matplotlib.pyplot as plt

# 加载结果
with open('data/comparison_results/comparison_ovcA7_seed0.json') as f:
    results = json.load(f)

# 绘制曲线
plt.plot(results['baseline']['train_returns'], label='Baseline')
plt.plot(results['goal_conditioned']['train_returns'], label='Goal-Conditioned')
plt.xlabel('Episode')
plt.ylabel('Return')
plt.legend()
plt.savefig('comparison_curve.png')
```

---

## 常见问题

### Q1: 当前框架是否支持原版ACAC？
**A**: 是的，完全支持。通过`use_goal_conditioned=false`即可使用原版ACAC。

### Q2: 需要多长时间？
**A**: 
- 快速测试（500 episodes）: 10-15分钟
- 标准实验（2000 episodes）: 30-60分钟
- 完整实验（10000 episodes）: 2-4小时

### Q3: 如何确保公平对比？
**A**: 脚本自动确保：
- 相同的随机种子
- 相同的环境配置
- 相同的超参数（除了Goal相关）
- 相同的训练episodes

### Q4: Goal-Conditioned版本应该表现更好吗？
**A**: 理论上是的，但需要注意：
- 需要足够的训练时间学习Goal-策略映射
- Goal生成策略需要合理
- 在复杂协作场景中优势更明显

---

## 参考

- `docs/PHASE1_FINAL_EVALUATION_REPORT.md` - PHASE1评估报告
- `docs/EVALUATION_STANDARDS.md` - 评估标准
- `scripts/compare_training.py` - 对比脚本源码
- `scripts/params/default.json` - 默认配置

---

**最后更新**: 2025-12-16
