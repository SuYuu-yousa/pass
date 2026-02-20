# PHASE1 任务 2.1 完成报告

## 任务概述
修改 Actor 网络以接收 Goal 输入，实现 Goal-Conditioned Policy。

## 完成时间
2025-12-16

## 实现内容

### 1. 文件修改

```
acac/acac_marl/cores/acac/models.py  # 添加 GoalConditionedGRUActor 类
tests/test_goal_conditioned_actor.py  # 测试脚本
```

### 2. GoalConditionedGRUActor 类

#### 设计思路

**原始 Actor 架构**：
```
Input: obs [batch, seq_len, obs_dim]
  ↓
Time Embedding (optional)
  ↓
GRU Encoder → [batch, seq_len, rnn_layer_size]
  ↓
MLP Head → [batch, seq_len, action_dim]
  ↓
Output: action_logits
```

**Goal-Conditioned Actor 架构**：
```
Input: obs [batch, seq_len, obs_dim] + goal_indices [batch, seq_len]
  ↓
Time Embedding (optional)
  ↓
GRU Encoder → [batch, seq_len, rnn_layer_size]
  ↓
Goal Embedding → [batch, seq_len, goal_dim]
  ↓
Concatenate [encoder_output, goal_embedding]
  ↓
MLP Head → [batch, seq_len, action_dim]
  ↓
Output: action_logits
```

#### 关键设计决策

1. **Goal 嵌入位置**：在 Encoder 之后拼接
   - ✅ 优点：Encoder 可以共享（与原始 Actor 兼容）
   - ✅ 优点：Goal 信息在决策层融合，更灵活
   - ❌ 缺点：Goal 不影响 RNN 的隐状态

2. **输入格式**：支持两种 goal_indices 格式
   - `[batch]`：所有时间步使用相同 Goal
   - `[batch, seq_len]`：每个时间步可以有不同 Goal

3. **参数增加**：
   - Goal Embedding: `num_goals × goal_dim = 12 × 64 = 768` 参数
   - MLP 输入层: `(rnn_layer_size + goal_dim) × mlp_layer_size[1]`
   - 总增加: ~2,816 参数（相比原始 Actor 增加 23.45%）

### 3. 核心代码

#### 初始化
```python
class GoalConditionedGRUActor(nn.Module):
    def __init__(self, input_dim, output_dim, goal_dim=64, num_goals=12, ...):
        super().__init__()
        
        # Goal embedding layer
        self.goal_embedding = GoalEmbedding(num_goals, goal_dim)
        
        # Encoder (processes obs+time_emb)
        self.encoder = GRUEncoder(input_dim, mlp_layer_size, rnn_layer_size)
        
        # MLP head (processes encoder output + goal embedding)
        self.fc3 = Linear(rnn_layer_size + goal_dim, mlp_layer_size[1])
        self.fc4 = Linear(mlp_layer_size[1], output_dim)
```

#### 前向传播
```python
def forward(self, x, goal_indices, h=None, eps=0.0, test_mode=False, time_emb=None):
    # 1. Add time embedding (optional)
    if time_emb is not None:
        time_emb_feat = self.time_embedding(time_emb)
        x = torch.cat([x, time_emb_feat], dim=-1)
    
    # 2. Encode observation
    x, h = self.encoder(x, h)  # [batch, seq_len, rnn_layer_size]
    
    # 3. Embed goal
    if goal_indices.dim() == 1:
        goal_indices = goal_indices.unsqueeze(1).expand(-1, x.size(1))
    goal_feat = self.goal_embedding(goal_indices)  # [batch, seq_len, goal_dim]
    
    # 4. Concatenate
    x = torch.cat([x, goal_feat], dim=-1)
    
    # 5. MLP head
    x = F.leaky_relu(self.fc3(x))
    x = self.fc4(x)
    action_logits = F.log_softmax(x, dim=-1)
    
    return action_logits, h
```

## 验证结果

### 测试覆盖

✅ **基础功能测试**
- 初始化正常
- 单步前向传播维度正确
- 序列前向传播维度正确

✅ **功能验证测试**
- 不同 Goal 产生不同的动作分布
- 梯度正常反向传播到所有参数
- Goal Embedding 梯度正常
- 支持时间嵌入

✅ **集成测试**
- 与 GoalSpace 配合使用正常
- 参数量增加合理（23.45%）

### 运行结果

```bash
$ python tests/test_goal_conditioned_actor.py

============================================================
✓✓✓ 所有测试通过! ✓✓✓
============================================================

验证点检查:
  [✓] Actor 能接收 Goal 输入
  [✓] 网络维度匹配正确
  [✓] 梯度能正常反向传播
  [✓] 不同 Goal 产生不同策略
  [✓] 支持时间嵌入
  [✓] 与 GoalSpace 集成正常

PHASE1 任务 2.1 完成! ✓
```

### 关键测试结果

1. **不同 Goal 产生不同策略**：
   ```
   Goal 0 动作分布: [0.104, 0.182, 0.061, 0.027, 0.255]
   Goal 1 动作分布: [0.129, 0.387, 0.050, 0.003, 0.174]
   ```
   ✅ 动作分布有显著差异

2. **梯度传播**：
   ```
   Goal embedding 梯度范数: 0.243028
   ```
   ✅ Goal Embedding 参与训练

3. **参数增加**：
   ```
   原始 Actor: 12,010 参数
   Goal-Conditioned Actor: 14,826 参数
   增加: 2,816 参数 (23.45%)
   ```
   ✅ 参数增加合理

## 使用示例

### 基本使用
```python
from acac.acac_marl.cores.acac.models import GoalConditionedGRUActor
from pass_framework.goal_space import GoalSpace

# 初始化
goal_space = GoalSpace(goal_dim=64)
actor = GoalConditionedGRUActor(
    input_dim=100,
    output_dim=10,
    goal_dim=goal_space.goal_dim,
    num_goals=goal_space.num_goals
)

# 前向传播
obs = torch.randn(32, 1, 100)
goal_indices = torch.tensor([goal_space.get_goal_index("Chop_Ingredient")] * 32)
action_logits, h = actor(obs, goal_indices)
```

### 与训练循环集成
```python
# 采样动作
for step in range(max_steps):
    # 获取当前 Goal
    current_goal = goal_generator.get_goal(agent_id)
    goal_idx = goal_space.get_goal_index(current_goal)
    
    # 采样动作
    action_logits, h = actor(obs, torch.tensor([goal_idx]), h=h)
    action = torch.multinomial(torch.exp(action_logits), 1)
    
    # 环境交互
    next_obs, reward, done, info = env.step(action)
```

## 验证点检查

根据 PHASE1_DETAILED_PLAN.md 的要求：

- [✓] **Actor 能接收 Goal 输入**：通过 `goal_indices` 参数传入
- [✓] **网络维度匹配正确**：所有测试通过
- [✓] **梯度能正常反向传播**：Goal Embedding 和所有参数都有梯度

## 技术细节

### 为什么在 Encoder 之后拼接 Goal？

**方案 A：在 Encoder 之前拼接**
```python
x = torch.cat([obs, goal_feat], dim=-1)
x, h = encoder(x, h)
```
- ✅ Goal 影响 RNN 隐状态
- ❌ 需要重新训练 Encoder
- ❌ 不能共享原始 Actor 的 Encoder

**方案 B：在 Encoder 之后拼接（采用）**
```python
x, h = encoder(obs, h)
x = torch.cat([x, goal_feat], dim=-1)
```
- ✅ 可以共享原始 Actor 的 Encoder
- ✅ Goal 在决策层融合，更灵活
- ✅ 参数增加更少
- ❌ Goal 不影响 RNN 隐状态（但对于宏动作环境影响不大）

### 为什么支持两种 goal_indices 格式？

1. **固定 Goal**：`[batch]`
   - 整个 episode 使用相同 Goal
   - 适合 LLM 低频更新的场景

2. **动态 Goal**：`[batch, seq_len]`
   - 每个时间步可以有不同 Goal
   - 适合 Goal 频繁切换的场景
   - 支持离线训练时的 Goal 序列

### 性能考虑

- **额外计算**：Goal Embedding 查表 + 一次拼接操作
- **时间复杂度**：O(1)，可忽略
- **内存占用**：增加 ~11 KB（2,816 参数 × 4 字节）

## 与 PASS 框架的关系

### 上层（LLM）
```python
# LLM 分配 Goal
goals = llm.generate_goals(global_state)  # ["Get_Tomato", "Assist_Assembly"]
goal_indices = [goal_space.get_goal_index(g) for g in goals]
```

### 下层（RL）
```python
# Actor 根据 Goal 采样动作
action_logits, h = actor(obs, torch.tensor(goal_indices), h=h)
action = sample_action(action_logits)
```

### 价值屏蔽（下一步）
```python
# Critic 评估 Goal 的价值
value = critic(state, goal_indices)  # 如果 Goal 不合理，value 会很低
advantage = compute_gae(rewards, values)  # 优势函数会为负
# PPO 更新时会自动抑制不合理的 Goal
```

## 下一步

任务 2.1 已完成，可以进入：
- **任务 2.2**：修改 Critic 网络以接收多智能体 Goal
- **任务 3.1**：修改 Buffer 存储 Goal 信息
- **任务 3.2**：修改训练流程传入 Goal

## 代码质量

- ✅ 代码注释完整
- ✅ 类型提示清晰
- ✅ 与原始 Actor 接口兼容
- ✅ 测试覆盖充分
- ✅ 文档齐全

## 总结

PHASE1 任务 2.1 已成功完成，Goal-Conditioned Actor 功能完整、测试充分、可直接用于后续开发。

**关键成果**：
1. ✅ 实现了 Goal-Conditioned Policy：π(a|s, g)
2. ✅ 不同 Goal 产生不同的动作分布
3. ✅ 梯度正常传播，Goal Embedding 可训练
4. ✅ 参数增加合理（23.45%）
5. ✅ 与 GoalSpace 无缝集成
