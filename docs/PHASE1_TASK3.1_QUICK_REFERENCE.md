# PHASE1 任务3.1 快速参考

## 修改的文件

### 1. acac/acac_marl/cores/acac/envs_runner.py

**位置**: worker函数

**修改1**: 在reset时初始化Goal（约第75行）
```python
current_goals = [0] * env.n_agent
last_goals = current_goals
```

**修改2**: 在发送经验时包含Goal（约第52行）
```python
child.send((
    obs, action_start, avail_actions, actions, rewards, joint_reward,
    next_obs, next_avail_actions, terminate, mac_valid, joint_mac_valid, 
    exp_valid, last_goals  # 新增：第13个元素
))
```

**修改3**: Goal更新逻辑（约第60行）
```python
if any(a_st > 0 for a_st in action_start):
    current_goals = current_goals  # 占位符
last_goals = current_goals
```

---

### 2. acac/acac_marl/cores/acac/learner_acac.py

**修改1**: _sep_joint_exps方法（约第180行）
```python
# 修改前：12个元素
for o, a_st, avail_a, a, r, j_r, n_o, n_avail_a, t, mac_v, j_mac_v, exp_v in chain(*joint_exps):

# 修改后：13个元素
for o, a_st, avail_a, a, r, j_r, n_o, n_avail_a, t, mac_v, j_mac_v, exp_v, goal in chain(*joint_exps):
    cen_exps.append([..., goal])  # 添加goal
    for i in range(self.n_agent):
        dec_exps[i].append([..., goal[i]])  # 添加goal[i]
```

**修改2**: _squeeze_cen_exp方法（约第220行）
```python
# 解包时添加goal_b
jobs_b, action_start_b, jaction_start_b, reward_b, next_jobs_b, terminate_b, mac_valid_b, j_mac_valid_b, exp_valid_b, goal_b = zip(*cen_batch)

# 转换为tensor
squ_goal_b = torch.tensor([g for g in goal_b], dtype=torch.long).view(batch_size, trace_len, -1)

# 添加到返回值
squ_cen_batch = [squ_jobs_b, squ_action_start_b, squ_jaction_start_b, squ_reward_b, 
                 squ_next_jobs_b, squ_terminate_b, squ_mac_valid_b, squ_j_mac_valid_b, 
                 squ_exp_valid_b, squ_goal_b]  # 新增
```

**修改3**: _squeeze_dec_exp方法（约第260行）
```python
# 解包时添加goal_b
obs_b, action_start_b, jaction_start_b, action_b, reward_b, next_obs_b, terminate_b, mac_valid_b, j_mac_valid_b, exp_valid_b, goal_b = zip(*dec_batch)

# 转换为tensor
squ_goal_b = torch.tensor([g for g in goal_b], dtype=torch.long).view(batch_size, trace_len)

# 添加到返回值
squ_dec_batch = [squ_obs_b, squ_action_start_b, squ_jaction_start_b, squ_action_b, 
                 squ_reward_b, squ_next_obs_b, squ_terminate_b, squ_mac_valid_b, 
                 squ_j_mac_valid_b, squ_exp_valid_b, squ_goal_b]  # 新增
```

**修改4**: 训练循环batch解包（约第350行和第380行）
```python
# 中心化batch解包
jobs, action_start, jaction_start, reward, next_jobs, terminate, mac_valid, j_mac_valid, exp_valid, goal_cen = cen_batch

# 分布式batch解包
obs, action_start, jaction_start, action, reward, next_obs, terminate, mac_valid, j_mac_valid, exp_valid, goal_agent = dec_batches[agent_idx]
```

---

## 数据类型速查

| 阶段 | 变量名 | 类型 | Shape | 说明 |
|------|--------|------|-------|------|
| Worker | `last_goals` | `list[int]` | `[n_agent]` | 所有智能体的Goal |
| joint_exps | `goal` | `list[int]` | `[n_agent]` | 经验元组的第13个元素 |
| cen_exps | `goal` | `list[int]` | `[n_agent]` | 中心化经验的最后一个元素 |
| dec_exps | `goal[i]` | `int` | scalar | 单个智能体的Goal |
| cen_batch | `goal_cen` | `torch.Tensor` | `[batch, trace_len, n_agent]` | 中心化batch的Goal |
| dec_batch | `goal_agent` | `torch.Tensor` | `[batch, trace_len]` | 分布式batch的Goal |

---

## 验证测试

### 运行测试
```bash
# 基础功能测试
python tests/test_buffer_goal_storage.py

# 端到端验证
python tests/test_task3_1_end_to_end.py
```

### 预期输出
```
✓ 经验元组结构正确
✓ Goal转换为tensor正确
✓ Goal squeeze操作维度正确
✓ 分布式经验中Goal的提取正确
✓ Goal一致性验证通过
✓ _sep_joint_exps 处理正确
✓ _squeeze_cen_exp 处理正确
✓ _squeeze_dec_exp 处理正确

PHASE1 任务3.1完成！✓
```

---

## 常见问题

### Q1: 为什么Goal是list而不是tensor？
**A**: 在worker阶段，Goal需要通过multiprocessing.Pipe传输，使用Python原生类型更简单可靠。在learner阶段才转换为tensor用于训练。

### Q2: 为什么中心化和分布式的Goal维度不同？
**A**: 中心化Critic需要所有智能体的Goal来计算联合价值函数，而分布式Actor/Critic只需要自己的Goal。

### Q3: 如何修改Goal生成逻辑？
**A**: 修改`envs_runner.py`中的Goal更新逻辑（约第60行），当前是占位符实现。

### Q4: Goal的dtype为什么是long？
**A**: Goal ID用于embedding lookup，PyTorch的embedding层要求输入为long类型。

### Q5: 如何验证修改是否正确？
**A**: 运行两个测试脚本，确保所有测试通过。也可以运行完整训练验证不会crash。

---

## 下一步

任务3.1完成后，可以继续：

1. **任务3.2**: 实现Goal生成器
2. **任务3.3**: 修改Actor使用Goal
3. **任务3.4**: 修改Critic使用Goal

所有后续任务都依赖于当前任务建立的Goal数据管道。
