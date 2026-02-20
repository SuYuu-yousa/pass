# PHASE1 任务3.1 实现说明

## 任务目标
修改经验存储结构以支持Goal信息

## 当前ACAC的经验存储机制

### 数据流
```
Worker (envs_runner.py)
  ↓ child.send(经验元组)
Controller
  ↓ joint_exps (嵌套列表)
Learner (_sep_joint_exps)
  ↓ cen_exps, dec_exps
Learner (_squeeze_cen_exp, _squeeze_dec_exp)
  ↓ 训练batch
```

### 当前经验元组结构（12个元素）
```python
(o, a_st, avail_a, a, r, j_r, n_o, n_avail_a, t, mac_v, j_mac_v, exp_v)
```

其中：
- `o`: 观测 (list of tensors, 每个智能体一个)
- `a_st`: 动作开始标记 (list of tensors)
- `avail_a`: 可用动作
- `a`: 动作
- `r`: 奖励
- `j_r`: 联合奖励
- `n_o`: 下一个观测
- `n_avail_a`: 下一个可用动作
- `t`: 终止标记
- `mac_v`: 宏动作有效性
- `j_mac_v`: 联合宏动作有效性
- `exp_v`: 经验有效性

## 修改策略

### 方案：最小侵入式修改

**原则**：
1. 保持现有数据流不变
2. 在元组中添加Goal信息
3. 使用占位符Goal（因为还没有Goal生成器）

### 修改点

#### 1. 经验元组结构（13个元素）
```python
(o, a_st, avail_a, a, r, j_r, n_o, n_avail_a, t, mac_v, j_mac_v, exp_v, goal)
```

新增：
- `goal`: Goal索引 (list of ints, 每个智能体一个)

#### 2. envs_runner.py
在 `worker` 函数中，发送经验时添加Goal信息：
```python
# 当前（第52行）
child.send((last_obs, 
            last_mac_start,
            action, 
            accu_rewards, 
            accu_joint_reward,
            obs, 
            avail_actions, 
            terminate, 
            valid, 
            max(valid)))

# 修改为
child.send((last_obs, 
            last_mac_start,
            action, 
            accu_rewards, 
            accu_joint_reward,
            obs, 
            avail_actions, 
            terminate, 
            valid, 
            max(valid),
            current_goals))  # 新增
```

#### 3. learner_acac.py - _sep_joint_exps
```python
# 当前（第325行）
for o, a_st, _avail_a, a, r, j_r, n_o, _n_avail_a, t, mac_v, j_mac_v, exp_v in chain(*joint_exps):

# 修改为
for o, a_st, _avail_a, a, r, j_r, n_o, _n_avail_a, t, mac_v, j_mac_v, exp_v, goal in chain(*joint_exps):
```

然后在 `cen_exps` 和 `dec_exps` 中添加Goal信息。

#### 4. _squeeze_cen_exp 和 _squeeze_dec_exp
处理Goal信息，将其转换为tensor并传递给训练循环。

## 占位符Goal策略

在没有Goal生成器的情况下，使用以下策略：

### 方案A：固定Goal（推荐）
```python
# 所有智能体使用相同的固定Goal（如"Idle"）
current_goals = [0] * env.n_agent
```

### 方案B：随机Goal
```python
# 随机分配Goal（用于测试）
current_goals = [random.randint(0, num_goals-1) for _ in range(env.n_agent)]
```

### 方案C：轮换Goal
```python
# 定期切换Goal
if step % goal_switch_interval == 0:
    current_goals = [(current_goals[i] + 1) % num_goals for i in range(env.n_agent)]
```

**当前实现选择**：方案A（固定Goal），因为：
1. 最简单，不引入额外复杂性
2. 不影响训练稳定性
3. 为后续集成真实Goal生成器做准备

## 语义正确性考虑

### 1. Goal的时序语义
- **问题**：Goal应该在什么时候更新？
- **答案**：在宏动作开始时（`mac_start=1`）
- **实现**：在worker中，当检测到新的宏动作开始时，更新Goal

### 2. Goal的持久性
- **问题**：Goal在宏动作执行期间是否保持不变？
- **答案**：是的，Goal在整个宏动作期间保持不变
- **实现**：只在 `mac_start=1` 时更新Goal，其他时候保持

### 3. Goal与经验的对应
- **问题**：Goal应该对应哪个状态？
- **答案**：Goal对应当前状态 `o`（不是下一个状态 `n_o`）
- **实现**：在发送经验时，使用 `last_goal`（与 `last_obs` 对应）

## 与现有代码的衔接

### 1. 与Actor的衔接
```python
# Actor forward需要goal_indices
action_logits, h = actor(obs, goal_indices, h=h)
```

在训练循环中，从经验中提取goal_indices并传递给Actor。

### 2. 与Critic的衔接
```python
# Critic forward需要all_goal_indices
state_value, h = critic(x, v, all_goal_indices, h=h)
```

在训练循环中，从经验中提取all_goal_indices并传递给Critic。

### 3. 数据类型一致性
- Goal在worker中是 `list[int]`
- 在learner中转换为 `torch.Tensor` (long)
- 传递给网络时保持 long 类型

## 实现步骤

1. ✓ 分析现有经验存储结构
2. 修改 `envs_runner.py` 添加Goal发送
3. 修改 `learner_acac.py` 的 `_sep_joint_exps`
4. 修改 `_squeeze_cen_exp` 处理Goal
5. 修改 `_squeeze_dec_exp` 处理Goal
6. 创建验证测试

## 测试策略

### 单元测试
- 测试Goal信息是否正确添加到经验元组
- 测试Goal信息是否正确传递到训练batch

### 集成测试
- 测试完整的数据流：worker → learner → 训练
- 验证Goal信息的维度和类型

## 注意事项

1. **向后兼容性**：修改后的代码应该能够通过添加Goal参数来工作
2. **最小修改**：只修改必要的部分，不改变现有逻辑
3. **占位符清晰**：使用注释标记占位符Goal，便于后续替换
4. **类型一致性**：确保Goal的类型在整个数据流中一致

## 后续工作

任务3.1完成后，需要：
1. 任务3.2：修改训练流程，将Goal传递给Actor和Critic
2. 任务3.3：创建模拟Goal生成器，替换占位符Goal
