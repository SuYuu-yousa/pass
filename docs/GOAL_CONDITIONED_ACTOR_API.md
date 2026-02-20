# Goal-Conditioned Actor API 文档

## 快速开始

```python
from acac.acac_marl.cores.acac.models import GoalConditionedGRUActor
from pass_framework.goal_space import GoalSpace
import torch

# 初始化
goal_space = GoalSpace(goal_dim=64)
actor = GoalConditionedGRUActor(
    input_dim=100,
    output_dim=10,
    goal_dim=goal_space.goal_dim,
    num_goals=goal_space.num_goals
)

# 使用
obs = torch.randn(32, 1, 100)
goal_indices = torch.randint(0, 12, (32,))
action_logits, h = actor(obs, goal_indices)
```

## GoalConditionedGRUActor 类

### 构造函数

```python
GoalConditionedGRUActor(
    input_dim,           # 观测维度
    output_dim,          # 动作维度
    goal_dim=64,         # Goal 嵌入维度
    num_goals=12,        # Goal 数量
    mlp_layer_size=[32,32],  # MLP 层大小
    rnn_layer_size=32,   # RNN 隐状态维度
    encoder=None,        # 可选：共享的 Encoder
    use_time_emb=False,  # 是否使用时间嵌入
    time_emb_alg='sinu', # 时间嵌入算法
    time_emb_dim=4,      # 时间嵌入维度
    max_timestep=200,    # 最大时间步
    use_ln=False         # 是否使用 LayerNorm
)
```

**参数说明**：

- `input_dim` (int): 观测空间维度
- `output_dim` (int): 动作空间维度
- `goal_dim` (int): Goal 嵌入向量的维度，默认 64
- `num_goals` (int): Goal 的数量，默认 12
- `mlp_layer_size` (list): MLP 层的大小，默认 [32, 32]
- `rnn_layer_size` (int): GRU 隐状态维度，默认 32
- `encoder` (GRUEncoder, optional): 可选的共享 Encoder
- `use_time_emb` (bool): 是否使用时间嵌入
- `time_emb_alg` (str): 时间嵌入算法，'sinu' 或 'learn'
- `time_emb_dim` (int): 时间嵌入维度
- `max_timestep` (int): 最大时间步数
- `use_ln` (bool): 是否在 MLP 中使用 LayerNorm

### forward 方法

```python
forward(x, goal_indices, h=None, eps=0.0, test_mode=False, time_emb=None)
```

**参数**：

- `x` (torch.Tensor): 观测，shape `[batch, seq_len, obs_dim]`
- `goal_indices` (torch.Tensor): Goal 索引
  - shape `[batch]`: 所有时间步使用相同 Goal
  - shape `[batch, seq_len]`: 每个时间步可以有不同 Goal
- `h` (torch.Tensor, optional): RNN 隐状态，shape `[num_layers, batch, rnn_layer_size]`
- `eps` (float): 探索率，默认 0.0
- `test_mode` (bool): 是否为测试模式（不加探索噪声）
- `time_emb` (torch.Tensor, optional): 时间嵌入索引，shape `[batch, seq_len]`

**返回**：

- `action_logits` (torch.Tensor): 动作 log 概率，shape `[batch, seq_len, action_dim]`
- `h` (torch.Tensor): 下一个隐状态，shape `[num_layers, batch, rnn_layer_size]`

## 使用场景

### 场景 1：单步决策

```python
# 单个智能体，单个时间步
obs = torch.randn(1, 1, 100)
goal_idx = torch.tensor([3])  # Chop_Ingredient
action_logits, h = actor(obs, goal_idx)

# 采样动作
action = torch.multinomial(torch.exp(action_logits[0, 0]), 1)
```

### 场景 2：批量决策

```python
# 多个智能体，单个时间步
batch_size = 32
obs = torch.randn(batch_size, 1, 100)
goal_indices = torch.randint(0, 12, (batch_size,))
action_logits, h = actor(obs, goal_indices)

# 批量采样
actions = torch.multinomial(torch.exp(action_logits[:, 0, :]), 1)
```

### 场景 3：序列决策（RNN）

```python
# 单个智能体，多个时间步
seq_len = 10
obs = torch.randn(1, seq_len, 100)
goal_indices = torch.randint(0, 12, (1, seq_len))

h = None
for t in range(seq_len):
    obs_t = obs[:, t:t+1, :]
    goal_t = goal_indices[:, t]
    action_logits_t, h = actor(obs_t, goal_t, h=h)
    action_t = torch.multinomial(torch.exp(action_logits_t[0, 0]), 1)
```

### 场景 4：与 GoalSpace 集成

```python
from pass_framework.goal_space import GoalSpace

goal_space = GoalSpace()
actor = GoalConditionedGRUActor(
    input_dim=100,
    output_dim=10,
    goal_dim=goal_space.goal_dim,
    num_goals=goal_space.num_goals
)

# 通过名称获取 Goal
goal_name = "Get_Tomato"
goal_idx = goal_space.get_goal_index(goal_name)

# 前向传播
obs = torch.randn(1, 1, 100)
action_logits, h = actor(obs, torch.tensor([goal_idx]))
```

### 场景 5：训练循环

```python
# 训练循环
for episode in range(num_episodes):
    obs = env.reset()
    h = None
    done = False
    
    # LLM 分配 Goal
    goal_name = llm.generate_goal(env.get_state())
    goal_idx = goal_space.get_goal_index(goal_name)
    
    while not done:
        # 采样动作
        obs_tensor = torch.tensor(obs).unsqueeze(0).unsqueeze(0)
        goal_tensor = torch.tensor([goal_idx])
        action_logits, h = actor(obs_tensor, goal_tensor, h=h)
        action = torch.multinomial(torch.exp(action_logits[0, 0]), 1).item()
        
        # 环境交互
        next_obs, reward, done, info = env.step(action)
        
        # 存储经验
        buffer.store(obs, action, reward, goal_idx, ...)
        
        obs = next_obs
    
    # 更新网络
    actor_loss = update_actor(buffer)
```

### 场景 6：Goal 切换

```python
# Goal 动态切换
goal_switch_interval = 100
current_goal = 0

for step in range(max_steps):
    # 每 100 步切换 Goal
    if step % goal_switch_interval == 0:
        current_goal = (current_goal + 1) % num_goals
    
    # 采样动作
    obs_tensor = torch.tensor(obs).unsqueeze(0).unsqueeze(0)
    goal_tensor = torch.tensor([current_goal])
    action_logits, h = actor(obs_tensor, goal_tensor, h=h)
    action = torch.multinomial(torch.exp(action_logits[0, 0]), 1).item()
    
    obs, reward, done, info = env.step(action)
```

## 与原始 Actor 的对比

### 原始 AgentCentricGRUActor

```python
actor = AgentCentricGRUActor(input_dim=100, output_dim=10)
action_logits, h = actor(obs, h=h)
```

### Goal-Conditioned Actor

```python
actor = GoalConditionedGRUActor(input_dim=100, output_dim=10, goal_dim=64, num_goals=12)
action_logits, h = actor(obs, goal_indices, h=h)
```

### 主要区别

| 特性 | 原始 Actor | Goal-Conditioned Actor |
|------|-----------|------------------------|
| 输入 | obs | obs + goal_indices |
| 策略 | π(a\|s) | π(a\|s, g) |
| 参数量 | 12,010 | 14,826 (+23.45%) |
| Goal 影响 | ❌ | ✅ |
| 适用场景 | 单一任务 | 多任务、分层控制 |

## 常见问题

### Q1: goal_indices 应该是什么格式？

A: 支持两种格式：
- `[batch]`: 所有时间步使用相同 Goal（推荐用于固定 Goal）
- `[batch, seq_len]`: 每个时间步可以有不同 Goal（用于 Goal 切换）

### Q2: 如何验证不同 Goal 产生不同策略？

A: 固定观测，输入不同 Goal，观察动作分布：
```python
obs = torch.randn(1, 1, 100)
action_logits_0, _ = actor(obs, torch.tensor([0]), test_mode=True)
action_logits_1, _ = actor(obs, torch.tensor([1]), test_mode=True)
# 应该有显著差异
```

### Q3: 如何与原始 ACAC 算法集成？

A: 只需在采样和更新时传入 Goal：
```python
# 采样
action_logits, h = actor(obs, goal_indices, h=h)

# 更新（需要修改 ACAC 类）
actor_loss = acac.update_actor(buffer, goal_indices)
```

### Q4: Goal Embedding 需要预训练吗？

A: 不需要。Goal Embedding 会随着 RL 训练一起学习，自动对齐环境语义。

### Q5: 参数增加会影响训练速度吗？

A: 影响很小（~23% 参数增加），主要增加的是 Goal Embedding（768 参数）和 MLP 输入层。

## 性能指标

- **参数量**: 14,826（相比原始 Actor 增加 2,816）
- **前向传播时间**: ~1.2× 原始 Actor（增加 Goal Embedding 查表和拼接）
- **内存占用**: +11 KB
- **训练稳定性**: 高（与原始 Actor 相同）

## 调试技巧

### 检查 Goal 是否影响策略

```python
# 固定观测，测试不同 Goal
obs = torch.randn(1, 1, 100)
for goal_idx in range(num_goals):
    action_logits, _ = actor(obs, torch.tensor([goal_idx]), test_mode=True)
    probs = torch.exp(action_logits[0, 0])
    print(f"Goal {goal_idx}: {probs.detach().numpy()}")
```

### 检查梯度流

```python
# 前向传播
action_logits, h = actor(obs, goal_indices)
loss = -action_logits.mean()
loss.backward()

# 检查 Goal Embedding 梯度
print(f"Goal Embedding 梯度: {actor.goal_embedding.embedding.weight.grad.norm()}")
```

### 可视化 Goal Embedding

```python
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# 提取 Goal Embedding
goal_embeddings = actor.goal_embedding.embedding.weight.detach().numpy()

# PCA 降维
pca = PCA(n_components=2)
goal_2d = pca.fit_transform(goal_embeddings)

# 可视化
plt.scatter(goal_2d[:, 0], goal_2d[:, 1])
for i, name in enumerate(goal_space.get_all_goals()):
    plt.annotate(name, (goal_2d[i, 0], goal_2d[i, 1]))
plt.show()
```

## 版本历史

- **v1.0** (2025-12-16): 初始版本，支持 Goal-Conditioned Policy

## 参考

- `docs/PHASE1_TASK2.1_REPORT.md` - 完成报告
- `docs/GOAL_SPACE_API.md` - GoalSpace API 文档
- `tests/test_goal_conditioned_actor.py` - 测试用例
