# 多 Seed 实验运行指南

## 目标

在 Map B (random start) 上用 3 个 seed 验证 PASS subtask vs ACAC 的优势是否稳定。

## 服务器环境

上次跑实验的路径：
```
/root/autodl-tmp/
├── acac/          # ACAC 代码 + 数据
├── pass/          # PASS 代码 (对应本地 Pass/)
└── M3HF/          # M3HF 环境依赖
```

## 第 0 步：同步代码到服务器

把本地 `Pass/` 目录同步到服务器（注意新增了 `baselines/`, `results/`, `docs/`，以及修改了 `scripts/run_original_acac_BR7.py`）：

```bash
# 在本地执行（路径按实际调整）
scp -r Pass/ root@<server>:/root/autodl-tmp/pass/
# 或者用 rsync 增量同步
rsync -avz --exclude='*.tar' --exclude='*.pt' Pass/ root@<server>:/root/autodl-tmp/pass/
```

## 第 1 步：确认环境

```bash
# SSH 到服务器后
cd /root/autodl-tmp/pass/scripts

# 确认 conda 环境（上次用的环境名，可能是 acac）
conda activate acac   # 或你实际的环境名

# 快速验证 import 没问题
python -c "
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname('.'), '..'))
sys.path.insert(0, os.path.join(os.path.dirname('.'), '..', '..', 'acac'))
sys.path.insert(0, os.path.join(os.path.dirname('.'), '..', '..', 'M3HF'))
from acac.acac_marl.algs.acac import AgentCentricActorCritic
from pass_marl.algs.pass_acac import PASS_ACAC
print('All imports OK')
"

# 确认 GPU
nvidia-smi
```

## 第 2 步：运行实验

### 方案 A：多卡并行（推荐，4 卡约 20 小时跑完全部）

```bash
cd /root/autodl-tmp/pass/scripts
chmod +x run_multiseed_BR7_parallel.sh

# 用 nohup 防止 SSH 断开后中断
nohup bash run_multiseed_BR7_parallel.sh > ../logs/multiseed_BR7_all.log 2>&1 &

# 查看进度
tail -f ../logs/multiseed_BR7_all.log
# 或查看单个实验
tail -f ../logs/acac_BR7_3a_s1.log
```

### 方案 B：单卡顺序（只有 1 卡，约 60 小时）

```bash
cd /root/autodl-tmp/pass/scripts
chmod +x run_multiseed_BR7.sh

nohup bash run_multiseed_BR7.sh > ../logs/multiseed_BR7_all.log 2>&1 &
```

### 方案 C：手动单个跑（灵活控制）

```bash
cd /root/autodl-tmp/pass/scripts

# ACAC seed=1
CUDA_VISIBLE_DEVICES=0 python run_original_acac_BR7.py --seed 1 \
    2>&1 | tee ../logs/acac_BR7_3a_s1.log

# PASS seed=1
CUDA_VISIBLE_DEVICES=0 python pass_main.py \
    --config params/v3_acac_params_BR7_subtask.json \
    --seed 1 --save_dir pass_ovcBR7_3a_subtask_s1 \
    2>&1 | tee ../logs/pass_BR7_3a_subtask_s1.log
```

**注意：seed=0 已经跑过了。** 如果想复用旧结果，只跑 seed 1 和 2：
```bash
nohup bash run_multiseed_BR7.sh acac 1 > ../logs/run_acac_s1.log 2>&1 &
# 等完成后
nohup bash run_multiseed_BR7.sh acac 2 > ../logs/run_acac_s2.log 2>&1 &
# ... 同理 pass
```

## 第 3 步：检查结果

```bash
# 查看各 seed 的最终 return
for f in ../logs/*BR7*.log; do
    echo "=== $f ==="
    grep "Train/ReturnAverage" "$f" | tail -1
    grep "Episodes" "$f" | tail -1
done
```

## 常见报错及解决

### 1. `ModuleNotFoundError: No module named 'acac'`

**原因**：sys.path 找不到 acac 目录。

**解决**：确认服务器目录结构是：
```
/root/autodl-tmp/
├── acac/acac/acac_marl/...
├── pass/scripts/run_original_acac_BR7.py
└── M3HF/gym_macro_overcooked/...
```
脚本中 `sys.path.insert(0, '../../acac')` 要求 acac/ 和 pass/ 是同级目录。如果不是，手动修改路径：
```python
sys.path.insert(0, '/root/autodl-tmp/acac')
```

### 2. `ModuleNotFoundError: No module named 'gym_macro_overcooked'`

**原因**：M3HF 的环境包不在 path 里。

**解决**：
```bash
# 方法 1：加 sys.path（脚本已有）
# 确认 M3HF 和 pass 同级

# 方法 2：pip install
cd /root/autodl-tmp/M3HF && pip install -e .
```

### 3. `RuntimeError: CUDA out of memory`

**原因**：3090 显存 24GB，n_env=8 时通常够用，但如果多个实验共享同一张卡会 OOM。

**解决**：
```bash
# 确认没有其他进程占用 GPU
nvidia-smi

# 如果必须共享，减少 n_env
# 在 config 或命令行中加 --n_env 4（没有现成参数，需改 json）
```

### 4. `RuntimeWarning: divide by zero encountered in log` (models.py:103)

**这是正常的**，ACAC 初始化时 eps=0 导致 log(0)，不影响训练。所有之前的实验都有这个 warning。

### 5. `BrokenPipeError` / `EOFError` / 训练中途崩溃

**原因**：ACAC 在 Map B random start 上经常崩溃（seed=0 时 ACAC 崩了 43 次）。这是 ACAC 本身的不稳定性，恰好是 PASS 要解决的问题。

**解决**：
- PASS 的崩溃率很低（seed=0 只崩了 1 次），正常跑即可
- ACAC 崩溃后会自动重试（如果用了 resume 机制），否则需要手动重启
- 检查 log 中 `Crashes` 计数，作为实验数据的一部分记录下来

### 6. SSH 断开导致实验中断

**解决**：
```bash
# 方法 1：用 nohup（推荐，脚本里已建议）
nohup bash run_multiseed_BR7_parallel.sh &

# 方法 2：用 tmux/screen
tmux new -s exp
bash run_multiseed_BR7_parallel.sh
# Ctrl+B D 断开, tmux attach -t exp 重连
```

### 7. `--seed` 参数不生效 (run_original_acac_BR7.py)

**原因**：如果用的是旧版脚本（seed 硬编码为 0）。

**解决**：确认文件已同步。新版第 41-44 行应该是：
```python
import argparse
_p = argparse.ArgumentParser()
_p.add_argument('--seed', type=int, default=0)
_a, _ = _p.parse_known_args()
seed = _a.seed
```

## 跑完后需要带回的数据

下次对话时把以下内容提供给我：
```bash
# 每个 seed 的最终 return 和 best return
for f in ../logs/*BR7*.log; do
    echo "=== $(basename $f) ==="
    grep "Train/ReturnAverage" "$f" | tail -3
    grep "Train/ReturnMax" "$f" | tail -1
    grep "Episodes" "$f" | tail -1
done
```
