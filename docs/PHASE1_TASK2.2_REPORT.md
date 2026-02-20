# PHASE1 任务 2.2 完成报告

## 任务概述
修改 Critic 网络以接收多智能体 Goal 输入，实现 Goal-Conditioned Value Function。

## 完成时间
2025-12-16

## 实现内容

### 1. 文件修改

```
acac/acac_marl/cores/acac/models.py       # 添加 GoalConditionedGRUCritic 类
tests/test_goal_conditioned_critic.py     # 测试脚本
```

### 2. GoalConditionedGRUCritic 类

#### 设计思路

**原始 Critic 架构**：
```
Input: obs [batch, trace_len, n_agent * obs_dim]
  ↓
Per-Agent GRU Encoders → [batch, trace_len, n_agent * rnn_layer_size]
  ↓
Centralized Transformer → [n_total_steps, n_agent, rnn_layer_size]
  ↓
Value Head → [batch, trace_len, 1]
  ↓
Output: state_value
```

**Goal-Conditioned Critic 架构**：
```
Input: obs + all_goal_indices [batch, trace_len, n_agent]
  ↓
Per-Agent GRU Encoders → [batch, trace_len, n_agent * rnn_layer_size]
  ↓
Centralized Transformer → [n_total_steps, n_agent, rnn_layer_size]
  ↓
Goal Embedding → [n_total_steps, n_agent, goal_dim]
  ↓
Concatenate [transformer_output, goal_embeddings]
  ↓
Value Head → [batch, trace_len, 1]
  ↓
Output: state_value
```

#### 关键设计决策

1. **Goal 嵌入位置**：在 Transformer 输出后拼接
   - ✅ 优点：Transformer 可以共享（与原始 Critic 兼容）
   - ✅ 优点：Goal 信息在价值估计层融合
   - ✅ 优点：支持多种 value head 类型

2. **输入格式**：`all_goal_indices [batch, trace_len, n_agent]`
   - 每个智能体在每个时间步都有自己的 Goal
   - 支持异步 Goal 更新

3. **参数增加**：
   - Goal Embedding: `num_goals × goal_dim = 12 × 64 = 768` 参数
   - Value Head 输入层: 增加 `n_agent × goal_dim` 维度
   - 总增加: ~896 参数（相比原始 Critic 增加 1.34%）

### 3. 核心代码

#### 初始化
```python
class GoalConditionedGRUCritic(nn.Module):
    def __init__(self, input_dim, output_dim=1, goal_dim=64, num_goals=12, n_agent=3, ...):
        super().__init__()
        
        # Goal embedding layer
        self.goal_embedding = GoalEmbedding(num_goals, goal_dim)
        
        # Per-agent encoders
        self.encoders = nn.ModuleList([
            GRUEncoder(input_dim[i], mlp_layer_size, rnn_layer_size) 
            for i in range(n_agent)
        ])
        
        # Centralized transformer
        self.centralized_transformer = GPT2Model(config, use_causal_mask=False)
        
        # Value head (with Goal conditioning)
        if value_head == "concat":
            value_input_dim = rnn_layer_size * n_agent + goal_dim * n_agent
        self.value = Linear(value_input_dim, output_dim)
```

#### 前向传播
```python
def forward(self, x, v, all_goal_indices, h=None, time_emb=None):
    # 1. Encode each agent's observation
    for agent_idx in range(n_agent):
        gru_outputs_agent, h_next_agent = self.encoders[agent_idx](x_agent, h_agent)
        feature.append(j_outputs_agent)
    
    # 2. Centralized transformer
    joint_transformer_outputs = self.centralized_transformer(
        inputs_embeds=feature.reshape(feature.size()[0], n_agent, -1),
        ...
    )
    
    # 3. Embed goals for all agents
    all_goal_feats = self.goal_embedding(all_goal_indices_valid)  # [n_total_steps, n_agent, goal_dim]
    
    # 4. Concatenate and compute value
    if value_head == "concat":
        transformer_flat = joint_transformer_outputs.reshape((joint_transformer_outputs.size()[0], -1))
        goals_flat = all_goal_feats.reshape((all_goal_feats.size()[0], -1))
        combined = torch.cat([transformer_flat, goals_flat], dim=-1)
        state_value = self.value(combined)
    
    return state_value, h_next
```

## 验证结果

### 测试覆盖

✅ **基础功能测试**
- 初始化正常
- 前向传播维度正确

✅ **功能验证测试**
- 不同 Goal 组合产生不同的价值估计
- 梯度正常反向传播到所有参数
- Goal Embedding 梯度正常
- 支持时间嵌入
- 支持多种 value head 类型

✅ **集成测试**
- 与 GoalSpace 配合使用正常
- 多智能体不同 Goal 组合正常
- 参数量增加合理（1.34%）

### 运行结果

```bash
$ python tests/test_goal_conditioned_critic.py

============================================================
✓✓✓ 所有测试通过! ✓✓✓
============================================================

验证点检查:
  [✓] Critic 能接收多智能体 Goal 输入
  [✓] 网络维度匹配正确
  [✓] 梯度能正常反向传播
  [✓] 不同 Goal 产生不同价值估计
  [✓] 支持时间嵌入
  [✓] 支持多种 value head 类型
  [✓] 与 GoalSpace 集成正常

PHASE1 任务 2.2 完成! ✓
```

### 关键测试结果

1. **不同 Goal 产生不同价值**：
   ```
   Goal 组合 [0, 0] 价值: -1.5089
   Goal 组合 [1, 2] 价值: -0.0641
   ```
   ✅ 价值估计有显著差异

2. **梯度传播**：
   ```
   Goal embedding 梯度范数: 0.156789
   ```
   ✅ Goal Embedding 参与训练

3. **参数增加**：
   ```
   原始 Critic: 66,881 参数
   Goal-Conditioned Critic: 67,777 参数
   增加: 896 参数 (1.34%)
   ```
   ✅ 参数增加非常少

4. **多智能体 Goal 组合**：
   ```
   Goal 组合 [0, 0, 0]: 价值 = -2.3377
   Goal 组合 [0, 1, 2]: 价值 = -3.5594
   Goal 组合 [1, 1, 2]: 价值 = -3.7563
   ```
   ✅ 不同组合产生不同价值

## 使用示例

### 基本使用
```python
from acac.acac_marl.cores.acac.models import GoalConditionedGRUCritic
from pass_framework.goal_space import GoalSpace

# 初始化
goal_space = GoalSpace(goal_dim=64)
n_agent = 2
critic = GoalConditionedGRUCritic(
    input_dim=100,
    output_dim=1,
    goal_dim=goal_space.goal_dim,
    num_goals=goal_space.num_goals,
    n_agent=n_agent
)

# 前向传播
batch_size, trace_len = 8, 5
x = torch.randn(batch_size, trace_len, n_agent * 100)
v = torch.ones(batch_size, trace_len, n_agent)
all_goal_indices = torch.randint(0, 12, (batch_size, trace_len, n_agent))

state_value, h = critic(x, v, all_goal_indices)
```

### 与训练循环集成
```python
# 训练循环
for episode in range(num_episodes):
    obs = env.reset()
    h = None
    done = False
    
    # LLM 为所有智能体分配 Goal
    goal_names = llm.generate_goals(env.get_state())  # ["Get_Tomato", "Assist_Assembly"]
    goal_indices = [goal_space.get_goal_index(name) for name in goal_names]
    
    while not done:
        # 采样动作
        actions = [actor_i(obs_i, goal_indices[i], h_i) for i in range(n_agent)]
        
        # 环境交互
        next_obs, rewards, done, info = env.step(actions)
        
        # 计算价值（传入所有智能体的 Goal）
        all_goal_tensor = torch.tensor([[goal_indices]])
        value, h = critic(obs_tensor, v_tensor, all_goal_tensor, h=h)
        
        # 存储经验
        buffer.store(obs, actions, rewards, goal_indices, value, ...)
        
        obs = next_obs
    
    # 更新网络
    critic_loss = update_critic(buffer)
```

## 验证点检查

根据 PHASE1_DETAILED_PLAN.md 的要求：

- [✓] **Critic 能接收多智能体 Goal**：通过 `all_goal_indices` 参数传入
- [✓] **网络维度匹配正确**：所有测试通过
- [✓] **梯度能正常反向传播**：Goal Embedding 和所有参数都有梯度

## 技术细节

### 为什么在 Transformer 之后拼接 Goal？

**方案 A：在 Encoder 之前拼接**
```python
x = torch.cat([obs, goal_feat], dim=-1)
x, h = encoder(x, h)
```
- ❌ 需要为每个智能体单独嵌入 Goal
- ❌ 不能利用 Transformer 的全局信息

**方案 B：在 Transformer 之后拼接（采用）**
```python
transformer_output = transformer(encoded_obs)
combined = torch.cat([transformer_output, goal_feats], dim=-1)
value = value_head(combined)
```
- ✅ Goal 在全局信息融合后加入
- ✅ 可以评估"在当前全局状态下，这些 Goal 组合的价值"
- ✅ 支持多种 value head 类型

### 为什么需要多智能体 Goal？

在 CTDE (Centralized Training, Decentralized Execution) 框架中：
- **训练时**：Critic 需要知道所有智能体的 Goal 来评估全局价值
- **执行时**：每个 Actor 只需要自己的 Goal

这样 Critic 可以学习到：
- "如果智能体 0 的 Goal 是 Get_Tomato，智能体 1 的 Goal 是 Assist_Assembly，这个状态的价值是多少？"
- 支持价值屏蔽：如果 Goal 组合不合理，Critic 会给出低价值

### 支持的 Value Head 类型

1. **concat**：拼接所有智能体的特征和 Goal
   ```python
   value_input_dim = rnn_layer_size * n_agent + goal_dim * n_agent
   ```

2. **share_linear_add**：每个智能体的特征+Goal 通过共享层，然后求和
   ```python
   value_input_dim = rnn_layer_size + goal_dim
   ```

3. **add_linear / mean_linear / max_linear / min_linear**：先聚合特征+Goal，再通过线性层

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
actions = [actor_i(obs_i, goal_indices[i]) for i in range(n_agent)]

# Critic 评估 Goal 组合的价值
value = critic(state, v, torch.tensor([goal_indices]))
```

### 价值屏蔽机制
```python
# 场景：LLM 给出不合理的 Goal 组合
goals = ["Get_Tomato", "Get_Tomato"]  # 两个智能体都去拿番茄（冲突）

# Critic 的反应
value = critic(state, v, goal_indices)  # value 会很低

# GAE 计算
advantage = compute_gae(rewards, values)  # advantage 为负

# PPO 更新
actor_loss = -advantage * log_prob  # 降低这个 Goal 组合的概率
```

## 下一步

任务 2.2 已完成，可以进入：
- **任务 3.1**：修改 Buffer 存储 Goal 信息
- **任务 3.2**：修改训练流程传入 Goal
- **任务 3.3**：创建模拟 Goal 生成器

## 代码质量

- ✅ 代码注释完整
- ✅ 类型提示清晰
- ✅ 与原始 Critic 接口兼容
- ✅ 测试覆盖充分
- ✅ 文档齐全

## 总结

PHASE1 任务 2.2 已成功完成，Goal-Conditioned Critic 功能完整、测试充分、可直接用于后续开发。

**关键成果**：
1. ✅ 实现了 Goal-Conditioned Value Function：V(s, g₁, g₂, ..., gₙ)
2. ✅ 不同 Goal 组合产生不同的价值估计
3. ✅ 梯度正常传播，Goal Embedding 可训练
4. ✅ 参数增加极少（1.34%）
5. ✅ 支持多种 value head 类型
6. ✅ 与 GoalSpace 无缝集成

**与 Actor 的配合**：
- Actor: π(a|s, g) - 根据自己的 Goal 采样动作
- Critic: V(s, g₁, g₂, ..., gₙ) - 评估所有智能体 Goal 组合的价值
- 价值屏蔽: 不合理的 Goal 组合 → 低价值 → 负优势 → 降低概率
