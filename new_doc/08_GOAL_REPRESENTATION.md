# Goal表示与嵌入机制详解
# Goal Representation and Embedding Mechanism

## 1. LLM的Goal输出形式

### 1.1 输出格式

**LLM输出的是自然语言字符串（Goal名称）**

```json
{
  "Reasoning": "Agent_0 is idle, Agent_1 needs help with chopping",
  "Goals": {
    "Agent_0": "Assist_Chopping",
    "Agent_1": "Chop_Ingredient"
  }
}
```

**关键点**：
- LLM输出的是**字符串**（如 "Assist_Chopping"）
- 不是数字索引
- 不是向量
- 是人类可读的语义标签

### 1.2 Goal空间定义

**预定义的离散Goal集合**：

```python
goals = {
    "Idle": 0,
    "Get_Tomato": 1,
    "Get_Onion": 2,
    "Chop_Ingredient": 3,
    "Get_Plate": 4,
    "Assemble_Dish": 5,
    "Deliver_Dish": 6,
    "Assist_Chopping": 7,
    "Assist_Assembly": 8,
    "Coordinate_Delivery": 9,
    "Clear_Counter": 10,
    "Manage_Workspace": 11
}
```

**特征**：
- 固定大小：$|\mathcal{G}| = 12$
- 离散空间：每个Goal有唯一ID
- 任务导向：与Overcooked宏动作对齐

---

## 2. 从LLM输出到神经网络输入的转换

### 2.1 完整流程

```
LLM输出 (字符串)
    ↓
"Assist_Chopping"
    ↓
【解析】parse_llm_output()
    ↓
Goal索引 (整数)
    ↓
7
    ↓
【嵌入】GoalEmbedding(7)
    ↓
Goal向量 (浮点数)
    ↓
[0.23, -0.45, 0.67, ..., 0.12] ∈ R^64
    ↓
【拼接】concat(obs, goal_emb)
    ↓
输入到Actor网络
```

### 2.2 数学形式化

**步骤1：字符串到索引**

$$g^{text} \xrightarrow{f_{parse}} g^{index}$$

例如：
$$\text{"Assist\_Chopping"} \to 7$$

**步骤2：索引到向量（Learnable Embedding）**

$$g^{index} \xrightarrow{\mathbf{E}_{goal}} \mathbf{g}^{emb}$$

其中：
$$\mathbf{g}^{emb} = \mathbf{E}_{goal}[g^{index}] \in \mathbb{R}^{d_{goal}}$$

例如：
$$7 \to [0.23, -0.45, 0.67, \ldots, 0.12]$$

**步骤3：拼接到观测**

$$\mathbf{x}_{actor} = [\mathbf{o}_i \oplus \mathbf{g}^{emb}]$$

---

## 3. Learnable Embedding Table详解

### 3.1 什么是Embedding Table？

**本质**：一个可学习的查找表（Lookup Table）

$$\mathbf{E}_{goal} \in \mathbb{R}^{|\mathcal{G}| \times d_{goal}}$$

**结构**：

```
Goal ID  |  Embedding Vector (d_goal = 64)
---------|----------------------------------------
0 (Idle) | [0.12, -0.34, 0.56, ..., 0.78]
1 (Get_Tomato) | [0.45, 0.23, -0.67, ..., 0.12]
2 (Get_Onion) | [-0.23, 0.89, 0.34, ..., -0.45]
...
11 (Manage_Workspace) | [0.67, -0.12, 0.45, ..., 0.23]
```

**维度**：
- 行数：$|\mathcal{G}| = 12$（Goal数量）
- 列数：$d_{goal} = 64$（嵌入维度，可调）

### 3.2 实现形式

**PyTorch实现**：

```python
class GoalEmbedding(nn.Module):
    def __init__(self, num_goals=12, goal_dim=64):
        super().__init__()
        # 核心：一个可学习的Embedding层
        self.embedding = nn.Embedding(num_goals, goal_dim)
        # 等价于一个 [12 x 64] 的参数矩阵
    
    def forward(self, goal_indices):
        """
        输入: goal_indices [batch_size] 整数张量
              例如: [7, 3, 5] (3个agent的goal ID)
        
        输出: goal_embeddings [batch_size, goal_dim]
              例如: [[0.23, -0.45, ...],  # Agent 0的goal向量
                     [0.67, 0.12, ...],   # Agent 1的goal向量
                     [-0.34, 0.89, ...]]  # Agent 2的goal向量
        """
        return self.embedding(goal_indices)
```

**等价于**：

```python
# 手动实现（理解用）
class GoalEmbeddingManual(nn.Module):
    def __init__(self, num_goals=12, goal_dim=64):
        super().__init__()
        # 直接定义一个参数矩阵
        self.table = nn.Parameter(torch.randn(num_goals, goal_dim))
    
    def forward(self, goal_indices):
        # 查表操作
        return self.table[goal_indices]
```

### 3.3 初始化

**标准初始化**：

$$\mathbf{E}_{goal}[i, j] \sim \mathcal{N}\left(0, \frac{1}{\sqrt{d_{goal}}}\right)$$

**代码**：

```python
# PyTorch的nn.Embedding默认使用N(0, 1)初始化
# 可以手动调整：
nn.init.normal_(self.embedding.weight, mean=0, std=1/np.sqrt(goal_dim))
```

### 3.4 训练更新

**关键**：Embedding Table的参数通过反向传播自动学习

**梯度流**：

```
PPO Loss
    ↓
∂L/∂(Actor输出)
    ↓
∂L/∂(Actor输入) = ∂L/∂[obs ⊕ goal_emb]
    ↓
∂L/∂(goal_emb)
    ↓
∂L/∂(E_goal[goal_index])
    ↓
更新 E_goal
```

**更新公式**：

$$\mathbf{E}_{goal} \leftarrow \mathbf{E}_{goal} - \alpha \nabla_{\mathbf{E}_{goal}} \mathcal{L}_{PPO}$$

**物理意义**：
- RL智能体通过试错学习每个Goal的"真实含义"
- 例如："Assist_Chopping"的向量会逐渐编码"去切菜台附近"的语义
- 解决了语言-物理的Grounding问题

---

## 4. 与多分类的关系

### 4.1 不是多分类问题

**常见误解**：Goal选择是一个12分类问题

**实际情况**：Goal选择**不是**神经网络的输出

| 维度 | 多分类任务 | PASS的Goal机制 |
|------|-----------|---------------|
| **谁选择** | 神经网络（Actor） | LLM |
| **输出形式** | 概率分布 $P(g\|s)$ | 确定性字符串 |
| **训练方式** | 交叉熵损失 | 无需训练（LLM预训练） |
| **输入到网络** | 无（是输出） | Goal嵌入向量（是输入） |

### 4.2 正确的理解

**Goal是Actor的条件输入，不是输出**

**传统RL**：
$$\pi(a | s) \quad \text{（动作是输出）}$$

**Goal-Conditioned RL**：
$$\pi(a | s, g) \quad \text{（Goal是输入，动作是输出）}$$

**PASS框架**：
$$
\begin{aligned}
g &\sim \text{LLM}(s, \text{history}) \quad \text{（LLM生成Goal）} \\
a &\sim \pi(a | s, g) \quad \text{（Actor根据Goal选择动作）}
\end{aligned}
$$

### 4.3 如果用多分类会怎样？

**方案X（错误）**：让Actor输出Goal概率

```python
# 错误示例
class ActorWithGoalOutput(nn.Module):
    def forward(self, obs):
        # 输出12维概率分布
        goal_logits = self.goal_head(obs)  # [batch, 12]
        goal_probs = softmax(goal_logits)
        
        # 采样goal
        goal = sample(goal_probs)
        
        # 再输出动作
        action_logits = self.action_head(obs, goal)
        return action_logits, goal_probs
```

**问题**：
1. **无法利用LLM的语义理解能力**
2. **需要大量样本学习Goal选择**（RL样本效率低）
3. **失去了可解释性**（无法用自然语言解释Goal）
4. **无法注入人类先验知识**

---

## 5. Embedding Table的输入输出

### 5.1 输入

**类型**：整数张量（Goal索引）

**形状**：
- 单个agent：`[batch_size]`
- 多个agent：`[batch_size, n_agents]`

**示例**：

```python
# 单个agent
goal_index = torch.tensor([7])  # "Assist_Chopping"

# 3个agent
goal_indices = torch.tensor([7, 3, 5])  
# Agent 0: "Assist_Chopping"
# Agent 1: "Chop_Ingredient"
# Agent 2: "Assemble_Dish"

# Batch of 32 episodes, 3 agents
goal_indices = torch.tensor([[7, 3, 5],
                              [1, 2, 4],
                              ...])  # [32, 3]
```

### 5.2 输出

**类型**：浮点数张量（Goal嵌入向量）

**形状**：
- 单个agent：`[batch_size, goal_dim]`
- 多个agent：`[batch_size, n_agents, goal_dim]`

**示例**：

```python
# 输入
goal_indices = torch.tensor([7, 3, 5])  # [3]

# 输出
goal_embeddings = embedding(goal_indices)  # [3, 64]
# [[0.23, -0.45, 0.67, ..., 0.12],   # Agent 0
#  [0.67, 0.12, -0.34, ..., 0.89],   # Agent 1
#  [-0.34, 0.89, 0.45, ..., -0.23]]  # Agent 2
```

### 5.3 使用示例

**完整流程**：

```python
# 1. LLM输出解析
llm_output = {
    "Goals": {
        "Agent_0": "Assist_Chopping",
        "Agent_1": "Chop_Ingredient",
        "Agent_2": "Assemble_Dish"
    }
}

# 2. 字符串 → 索引
goal_space = GoalSpace()
goal_indices = [
    goal_space.get_goal_index("Assist_Chopping"),    # 7
    goal_space.get_goal_index("Chop_Ingredient"),    # 3
    goal_space.get_goal_index("Assemble_Dish")       # 5
]
goal_indices = torch.tensor(goal_indices)  # [3]

# 3. 索引 → 嵌入向量
goal_embedding = GoalEmbedding(num_goals=12, goal_dim=64)
goal_emb = goal_embedding(goal_indices)  # [3, 64]

# 4. 拼接到观测
obs = torch.randn(3, 128)  # [3, 128]
actor_input = torch.cat([obs, goal_emb], dim=-1)  # [3, 192]

# 5. 输入到Actor
action_logits = actor(actor_input)  # [3, num_actions]
```

---

## 6. 与Critic的交互

### 6.1 Critic也需要Goal信息

**Global Critic输入**：

$$V_{global}(s, \mathcal{G}) = \text{Critic}(\{o_1, \ldots, o_N\}, \{g_1, \ldots, g_N\})$$

**实现**：

```python
# 每个agent的观测 + goal嵌入
obs_list = [obs_1, obs_2, obs_3]  # 每个 [batch, obs_dim]
goal_indices = [7, 3, 5]

# 嵌入goal
goal_emb_list = [goal_embedding(g) for g in goal_indices]
# 每个 [batch, goal_dim]

# 编码每个agent
h_list = []
for obs, g_emb in zip(obs_list, goal_emb_list):
    h = encoder(torch.cat([obs, g_emb], dim=-1))
    h_list.append(h)

# Transformer聚合
h_joint = transformer(torch.stack(h_list, dim=1))

# 输出价值
V = value_head(h_joint)
```

### 6.2 共享Embedding Table

**关键设计**：Actor和Critic共享同一个Embedding Table

```python
# 创建共享的embedding
shared_goal_embedding = GoalEmbedding(num_goals=12, goal_dim=64)

# Actor使用
actor = Actor(obs_dim, action_dim, goal_embedding=shared_goal_embedding)

# Critic使用
critic = Critic(obs_dim, goal_embedding=shared_goal_embedding)
```

**优点**：
- 参数共享，减少模型大小
- 一致的Goal表示
- 联合训练，互相促进

---

## 7. 常见问题

### Q1: 为什么不让神经网络直接输出Goal？

**A**: 
1. RL样本效率低，学习Goal选择需要大量样本
2. 无法利用LLM的语义理解和常识推理
3. 失去可解释性（无法用自然语言解释）
4. 无法注入人类先验知识

### Q2: Embedding Table的维度如何选择？

**A**: 
- 太小（如16）：表达能力不足
- 太大（如256）：过拟合，训练慢
- **推荐**：64-128（与观测维度相当）

### Q3: 如果LLM输出了不存在的Goal怎么办？

**A**: 容错机制：
```python
try:
    goal_index = goal_space.get_goal_index(goal_name)
except ValueError:
    # 回退到默认Goal
    goal_index = 0  # "Idle"
```

### Q4: Embedding Table需要预训练吗？

**A**: 不需要，随机初始化即可。RL训练会自动学习。

### Q5: 能否用One-Hot编码代替Embedding？

**A**: 可以，但不推荐：
- One-Hot：12维稀疏向量，无法表达Goal间的相似性
- Embedding：64维稠密向量，可以学习语义关系
- 例如："Get_Tomato"和"Get_Onion"的嵌入向量应该相似

### Q6: 如何可视化Embedding学到了什么？

**A**: 
1. **t-SNE降维**：将64维向量投影到2D
2. **余弦相似度**：计算Goal间的相似性矩阵
3. **最近邻分析**：找到语义相近的Goal

```python
# 提取embedding矩阵
E = goal_embedding.embedding.weight.detach()  # [12, 64]

# t-SNE可视化
from sklearn.manifold import TSNE
E_2d = TSNE(n_components=2).fit_transform(E.numpy())

# 绘制
plt.scatter(E_2d[:, 0], E_2d[:, 1])
for i, name in enumerate(goal_names):
    plt.annotate(name, (E_2d[i, 0], E_2d[i, 1]))
```

---

## 8. 总结

### 核心要点

1. **LLM输出**：自然语言字符串（Goal名称）
2. **Goal空间**：预定义的12个离散Goal
3. **Embedding Table**：可学习的查找表 [12 × 64]
4. **转换流程**：字符串 → 索引 → 嵌入向量 → 拼接到观测
5. **不是多分类**：Goal是输入，不是输出
6. **共享参数**：Actor和Critic共享Embedding Table

### 数据流总结

```
LLM: "Assist_Chopping" (字符串)
  ↓ parse
Goal Index: 7 (整数)
  ↓ embedding
Goal Vector: [0.23, -0.45, ...] (64维浮点)
  ↓ concat
Actor Input: [obs ⊕ goal_emb] (192维)
  ↓ forward
Action: 3 (整数)
```

---

**文档版本**: v1.0  
**最后更新**: 2025-12-29  
**关键概念**: Learnable Embedding, Goal-Conditioned RL, Language Grounding
