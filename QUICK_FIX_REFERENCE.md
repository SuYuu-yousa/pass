# Quick Fix Reference

## Problem
`IndexError: list index out of range` when running PASS framework training comparison.

## Solution
5 files were modified to fix data structure inconsistencies introduced when adding Goal support:

### 1. envs_runner.py - Line 277
```python
raw_valids = env_return[9]  # Changed from env_return[-3]
```

### 2. memory.py - Lines 30-45
```python
self.ZERO_GOAL = [0] * self.n_agent
# Added ZERO_GOAL to ZERO_PADDING tuple (13th element)
```

### 3. envs_runner.py - Line 102 (worker function)
```python
child.send((last_obs, h_state, last_action, last_valid, avail_actions, current_goals))
# Added current_goals to reset response
```

### 4. envs_runner.py - Lines 327 & 351
```python
# Updated to receive and use goals from reset
reset_goals = parent.recv()[5]  # 6th element
self.goals[idx] = reset_goals
```

### 5. learner_acac.py - Line 562
```python
# Added edge case handling for episodes with 1 step
if end_step_idx > 1:
    value[:end_step_idx] = torch.cat([initial_value[epi_idx], bootstrap[epi_idx][:end_step_idx-1]], dim=0)
else:
    value[:end_step_idx] = initial_value[epi_idx]
```

### 6. compare_training.py - Line 41
```python
# Create save directories
os.makedirs(os.path.join('data/policy_nns', args.save_dir), exist_ok=True)
os.makedirs(os.path.join('data/train_data', args.save_dir), exist_ok=True)
os.makedirs(os.path.join('data/performance', args.save_dir, 'ckpt'), exist_ok=True)
```

## Test Command
```bash
cd /remote-home/share/dmb_nas/chenlingrui/MARL/MARL/PASS
source /root/anaconda3/bin/activate pass
python scripts/compare_training.py --env_name=ovcA7 --total_epi=200 --seed=0 --n_env=4 --device=cuda --gpu=8
```

## Status
✅ **FIXED** - Training now runs successfully for thousands of episodes.

See `SOLUTION_SUMMARY.md` for detailed explanation and `BUG_FIXES.md` for technical details.
