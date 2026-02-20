# Goal Space API 文档

## 快速开始

```python
from pass_framework.goal_space import GoalSpace, GoalEmbedding
import torch

# 初始化
goal_space = GoalSpace(goal_dim=64)
embedding = GoalEmbedding(num_goals=goal_space.num_goals, goal_dim=goal_space.goal_dim)

# 使用
goal_idx = goal_space.get_goal_index("Focus_Chopping")
goal_feat = embedding(torch.tensor([goal_idx]))
```

## GoalSpace 类

### 构造函数
```python
GoalSpace(goal_dim=64)
```

**参数**：
- `goal_dim` (int): Goal 嵌入向量的维度，默认 64

**属性**：
- `goals` (dict): Goal 名称到索引的映射
- `goal_dim` (int): 嵌入维度
- `num_goals` (int): Goal 数量（当前为 6）

### 方法

#### get_goal_index(goal_name)
获取 Goal 的索引。

**参数**：
- `goal_name` (str): Goal 名称

**返回**：
- `int`: Goal 索引 [0, 5]

**异常**：
- `ValueError`: 如果 goal_name 不存在

**示例**：
```python
idx = goal_space.get_goal_index("Explore")  # 返回 0
```

#### get_goal_name(goal_index)
获取 Goal 的名称。

**参数**：
- `goal_index` (int): Goal 索引

**返回**：
- `str`: Goal 名称

**异常**：
- `ValueError`: 如果 goal_index 超出范围

**示例**：
```python
name = goal_space.get_goal_name(1)  # 返回 "Focus_Chopping"
```

#### get_all_goals()
获取所有 Goal 名称列表。

**返回**：
- `list[str]`: 所有 Goal 名称

**示例**：
```python
all_goals = goal_space.get_all_goals()
# ['Explore', 'Focus_Chopping', 'Focus_Cooking', 'Focus_Delivery', 'Assist_Teammate', 'Wait']
```

## GoalEmbedding 类

### 构造函数
```python
GoalEmbedding(num_goals, goal_dim)
```

**参数**：
- `num_goals` (int): Goal 的数量
- `goal_dim` (int): 嵌入向量的维度

**属性**：
- `num_goals` (int): Goal 数量
- `goal_dim` (int): 嵌入维度
- `embedding` (nn.Embedding): PyTorch 嵌入层

### 方法

#### forward(goal_indices)
前向传播，将 Goal 索引转换为嵌入向量。

**参数**：
- `goal_indices` (torch.Tensor): Goal 索引张量
  - 单智能体：shape `[batch_size]`
  - 多智能体：shape `[batch_size, num_agents]`

**返回**：
- `torch.Tensor`: Goal 嵌入向量
  - 单智能体：shape `[batch_size, goal_dim]`
  - 多智能体：shape `[batch_size, num_agents, goal_dim]`

**示例**：
```python
# 单智能体
goal_indices = torch.tensor([0, 1, 2])
goal_feats = embedding(goal_indices)  # shape: [3, 64]

# 多智能体
goal_indices = torch.randint(0, 6, (32, 2))
goal_feats = embedding(goal_indices)  # shape: [32, 2, 64]
```

## Goal 定义

| Goal 名称 | 索引 | 语义含义 |
|-----------|------|----------|
| `Explore` | 0 | 探索环境，寻找任务 |
| `Focus_Chopping` | 1 | 专注于切菜任务 |
| `Focus_Cooking` | 2 | 专注于烹饪任务 |
| `Focus_Delivery` | 3 | 专注于送餐任务 |
| `Assist_Teammate` | 4 | 协助队友完成任务 |
| `Wait` | 5 | 等待或观察 |

## 使用场景

### 场景 1：Actor 网络集成
```python
class GoalConditionedActor(nn.Module):
    def __init__(self, obs_dim, action_dim, goal_dim, num_goals):
        super().__init__()
        self.encoder = nn.Linear(obs_dim, 128)
        self.goal_embedding = GoalEmbedding(num_goals, goal_dim)
        self.policy = nn.Linear(128 + goal_dim, action_dim)
    
    def forward(self, obs, goal_indices):
        obs_feat = self.encoder(obs)
        goal_feat = self.goal_embedding(goal_indices)
        x = torch.cat([obs_feat, goal_feat], dim=-1)
        return self.policy(x)
```

### 场景 2：Critic 网络集成
```python
class GoalConditionedCritic(nn.Module):
    def __init__(self, state_dim, num_agents, goal_dim, num_goals):
        super().__init__()
        self.goal_embedding = GoalEmbedding(num_goals, goal_dim)
        self.value_net = nn.Linear(state_dim + num_agents * goal_dim, 1)
    
    def forward(self, state, all_goal_indices):
        # all_goal_indices: [batch, num_agents]
        all_goal_feats = self.goal_embedding(all_goal_indices)  # [batch, num_agents, goal_dim]
        all_goal_feats = all_goal_feats.view(state.size(0), -1)  # [batch, num_agents*goal_dim]
        x = torch.cat([state, all_goal_feats], dim=-1)
        return self.value_net(x)
```

### 场景 3：训练循环
```python
# 初始化
goal_space = GoalSpace()
current_goals = [0, 0]  # 两个智能体都是 Explore

# 训练循环
for step in range(max_steps):
    # 采样动作（传入 Goal）
    actions = actor(obs, torch.tensor(current_goals))
    
    # 环境交互
    next_obs, rewards, done, info = env.step(actions)
    
    # 存储经验（包含 Goal）
    buffer.store(obs, actions, rewards, current_goals, ...)
    
    # 更新 Goal（根据策略或 LLM）
    if step % 100 == 0:
        current_goals = [1, 2]  # 切换到不同任务
```

## 测试

运行验证脚本：
```bash
conda activate pass
python tests/validate_goal_space.py
```

运行单元测试（需要安装 pytest）：
```bash
conda activate pass
pip install pytest
pytest tests/test_goal_space.py -v
```

## 常见问题

### Q: 如何添加新的 Goal？
A: 修改 `GoalSpace.__init__` 中的 `self.goals` 字典：
```python
self.goals = {
    "Explore": 0,
    "Focus_Chopping": 1,
    # ... 现有 Goal
    "New_Goal": 6,  # 添加新 Goal
}
```

### Q: Goal 维度如何选择？
A: 建议从 64 开始，可以通过消融实验调整：
- 32: 更轻量，适合简单任务
- 64: 平衡性能和效率（推荐）
- 128: 更强表达能力，适合复杂任务

### Q: Embedding 是否需要预训练？
A: 不需要。让它随着 RL 训练一起学习，能更好地对齐环境语义。

### Q: 如何验证 Goal 影响了策略？
A: 固定环境状态，输入不同 Goal，观察动作分布的差异：
```python
obs = env.reset()
actions_1 = actor(obs, torch.tensor([1]))  # Focus_Chopping
actions_2 = actor(obs, torch.tensor([3]))  # Focus_Delivery
# 应该有显著差异
```

## 性能指标

- **参数量**: 6 × 64 = 384 个参数
- **前向传播**: O(1) 查表操作
- **内存占用**: ~1.5 KB
- **训练稳定性**: 高（标准 Embedding 层）

## 版本历史

- **v1.0** (2025-12-16): 初始版本，支持 6 个语义目标
