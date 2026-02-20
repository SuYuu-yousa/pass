# Actor模块：目标条件化异步执行器
# Actor Module: Goal-Conditioned Asynchronous Executive

## 1. 模块概述 / Module Overview

Actor模块是PASS框架的"执行层"，负责将高层语义目标转化为具体动作。它扩展了ACAC的Agent-Centric架构，引入目标条件化机制。

The Actor module is the "execution layer" of PASS framework, responsible for translating high-level semantic goals into concrete actions.

---

## 2. 网络架构 / Network Architecture

### 2.1 整体结构图 / Overall Structure

```
输入层 (Input Layer)
    ↓
┌─────────────────────────────────────────────────────┐
│  观测特征 (Observation)                              │
│  x_obs ∈ R^{d_obs}                                  │
└─────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────┐
│  时序特征 (Temporal)                                 │
│  x_time ∈ R^{d_time}                                │
└─────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────┐
│  目标嵌入 (Goal Embedding) ★新增★                    │
│  x_goal = E_goal[g_i] ∈ R^{d_goal}                  │
└─────────────────────────────────────────────────────┘
    ↓
    拼接 (Concatenation)
    ↓
┌─────────────────────────────────────────────────────┐
│  x_input = [x_obs ⊕ x_time ⊕ x_goal]               │
│  ∈ R^{d_obs + d_time + d_goal}                      │
└─────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────┐
│  MLP编码层 (MLP Encoder)                            │
│  fc1: Linear(d_input → 32)                          │
│  activation: LeakyReLU                              │
│  fc2: Linear(32 → 32)                               │
│  activation: LeakyReLU                              │
└─────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────┐
│  循环层 (Recurrent Layer)                           │
│  GRU(input_size=32, hidden_size=32, num_layers=1)   │
│  h_t = GRU(x_t, h_{t-1})                            │
└─────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────┐
│  策略头 (Policy Head)                               │
│  fc3: Linear(32 → 32)                               │
│  activation: LeakyReLU                              │
│  fc4: Linear(32 → |A|)  # |A| = 动作空间大小        │
└─────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────┐
│  输出层 (Output Layer)                              │
│  log π(a|s,h,g) = LogSoftmax(logits)                │
└─────────────────────────────────────────────────────┘
```

### 2.2 维度分析 / Dimension Analysis

设：
- $d_{obs}$: 观测维度 (例如: 96 for Overcooked)
- $d_{time}$: 时序嵌入维度 (例如: 4)
- $d_{goal}$: 目标嵌入维度 (例如: 64)
- $d_{hidden}$: GRU隐藏层维度 (例如: 32)
- $|A|$: 动作空间大小 (例如: 12 for macro-actions)

**各层维度变化**:

$$\begin{aligned}
\text{Input:} \quad & x_{obs} \in \mathbb{R}^{d_{obs}} \\
& x_{time} \in \mathbb{R}^{d_{time}} \\
& x_{goal} \in \mathbb{R}^{d_{goal}} \\
\text{Concat:} \quad & x_{input} \in \mathbb{R}^{d_{obs} + d_{time} + d_{goal}} \\
\text{MLP:} \quad & x_{mlp} \in \mathbb{R}^{32} \\
\text{GRU:} \quad & h_t \in \mathbb{R}^{d_{hidden}} \\
\text{Policy:} \quad & \text{logits} \in \mathbb{R}^{|A|} \\
\text{Output:} \quad & \log \pi(a|s,h,g) \in \mathbb{R}^{|A|}
\end{aligned}$$

---

## 3. 数学形式化 / Mathematical Formalization

### 3.1 目标条件化策略 / Goal-Conditioned Policy

**传统ACAC策略**:
$$\pi_\theta(a | o, h)$$

**PASS策略 (目标条件化)**:
$$\pi_\theta(a | o, h, g)$$

其中：
- $o \in \mathcal{O}$: 局部观测
- $h \in \mathbb{R}^{d_{hidden}}$: 历史编码（GRU隐状态）
- $g \in \mathcal{G}$: 语义目标

### 3.2 前向传播公式 / Forward Propagation

**步骤1: 输入拼接**

$$x^{(0)}_t = [o_t \oplus p_t \oplus \mathbf{E}_{goal}[g_t]]$$

其中：
- $o_t$: 时间步 $t$ 的观测
- $p_t$: 上一宏动作持续时间（时序特征）
- $\mathbf{E}_{goal}[g_t]$: 目标 $g_t$ 的嵌入向量

**步骤2: MLP编码**

$$\begin{aligned}
x^{(1)}_t &= \text{LeakyReLU}(W_1 x^{(0)}_t + b_1) \\
x^{(2)}_t &= \text{LeakyReLU}(W_2 x^{(1)}_t + b_2)
\end{aligned}$$

其中：
- $W_1 \in \mathbb{R}^{32 \times (d_{obs}+d_{time}+d_{goal})}$
- $W_2 \in \mathbb{R}^{32 \times 32}$

**步骤3: GRU更新**

$$h_t = \text{GRU}(x^{(2)}_t, h_{t-1})$$

GRU内部计算：

$$\begin{aligned}
r_t &= \sigma(W_{ir} x^{(2)}_t + b_{ir} + W_{hr} h_{t-1} + b_{hr}) \quad \text{(重置门)} \\
z_t &= \sigma(W_{iz} x^{(2)}_t + b_{iz} + W_{hz} h_{t-1} + b_{hz}) \quad \text{(更新门)} \\
n_t &= \tanh(W_{in} x^{(2)}_t + b_{in} + r_t \odot (W_{hn} h_{t-1} + b_{hn})) \quad \text{(新记忆)} \\
h_t &= (1 - z_t) \odot n_t + z_t \odot h_{t-1} \quad \text{(隐状态更新)}
\end{aligned}$$

其中：
- $\sigma$: Sigmoid激活函数
- $\odot$: 逐元素乘法
- $r_t, z_t$: 门控信号

**步骤4: 策略头**

$$\begin{aligned}
x^{(3)}_t &= \text{LeakyReLU}(W_3 h_t + b_3) \\
\text{logits}_t &= W_4 x^{(3)}_t + b_4
\end{aligned}$$

**步骤5: 动作分布**

$$\log \pi_\theta(a | o_t, h_t, g_t) = \text{LogSoftmax}(\text{logits}_t)$$

即：

$$\log \pi_\theta(a_i | o_t, h_t, g_t) = \text{logits}_t[i] - \log \sum_{j=1}^{|A|} \exp(\text{logits}_t[j])$$

### 3.3 探索机制 / Exploration Mechanism

为了平衡探索与利用，引入 $\epsilon$-greedy 修正：

$$\log \pi_\theta^{\epsilon}(a | o, h, g) = \log \left[ (1-\epsilon) \cdot \pi_\theta(a | o, h, g) + \frac{\epsilon}{|A|} \right]$$

**实现公式**:

$$\begin{aligned}
\text{logits}_1 &= \log \pi_\theta(a | o, h, g) + \log(1-\epsilon) \\
\text{logits}_2 &= \log \frac{\epsilon}{|A|} \cdot \mathbf{1}_{|A|} \\
\log \pi_\theta^{\epsilon}(a | o, h, g) &= \text{LogSumExp}([\text{logits}_1, \text{logits}_2])
\end{aligned}$$

其中 $\mathbf{1}_{|A|}$ 是全1向量。

---

## 4. 目标条件化机制 / Goal-Conditioning Mechanism

### 4.1 目标嵌入查找 / Goal Embedding Lookup

**嵌入表定义**:

$$\mathbf{E}_{goal} = \begin{bmatrix}
\mathbf{e}_0 \\
\mathbf{e}_1 \\
\vdots \\
\mathbf{e}_{|\mathcal{G}|-1}
\end{bmatrix} \in \mathbb{R}^{|\mathcal{G}| \times d_{goal}}$$

其中 $\mathbf{e}_i \in \mathbb{R}^{d_{goal}}$ 是第 $i$ 个目标的嵌入向量。

**查找操作**:

$$\mathbf{g}_t = \mathbf{E}_{goal}[g_t^{index}]$$

**示例**:
```python
# 假设 g_t^{index} = 3 (对应 "Chop_Ingredient")
# d_goal = 64
g_embedding = E_goal[3]  # shape: (64,)
```

### 4.2 目标影响分析 / Goal Influence Analysis

目标嵌入如何影响动作选择？通过梯度分析：

$$\frac{\partial \log \pi_\theta(a | o, h, g)}{\partial g} = \frac{\partial \log \pi_\theta}{\partial \text{logits}} \cdot \frac{\partial \text{logits}}{\partial h} \cdot \frac{\partial h}{\partial x^{(2)}} \cdot \frac{\partial x^{(2)}}{\partial x^{(0)}} \cdot \frac{\partial x^{(0)}}{\partial g}$$

**物理意义**:
- 不同的 $g$ 导致不同的输入 $x^{(0)}$
- 通过MLP和GRU传播，影响隐状态 $h$
- 最终改变动作分布 $\pi(a|o,h,g)$

**实验观察**:
- $g =$ "Chop_Ingredient" → 增加"移动到切菜台"动作概率
- $g =$ "Deliver_Dish" → 增加"移动到送餐点"动作概率

### 4.3 目标切换动态 / Goal Switching Dynamics

**状态转移**:

$$g_t = \begin{cases}
g_{t-1}, & \text{if macro action not done} \\
g_{new}, & \text{if macro done and } v_{local} < v_{register} \\
g_{t-1}, & \text{otherwise}
\end{cases}$$

**切换时序图**:

```
时间步:  t=0    t=1    t=2    t=3    t=4    t=5    t=6
         |      |      |      |      |      |      |
Goal:    g₀     g₀     g₀     g₁     g₁     g₁     g₁
         |      |      |      ↑      |      |      |
Macro:   [--执行中--][完成]  切换   [--执行中--][完成]
         |      |      |      |      |      |      |
Register:|      |   更新v=1   |      |      |   更新v=2
```

---

## 5. 异步执行协议 / Asynchronous Execution Protocol

### 5.1 懒加载语义消费 / Lazy Semantic Consuming

**协议定义**:

智能体 $i$ 在决策时刻 $t$ 的目标更新逻辑：

$$g_i^t = \begin{cases}
\text{Read}(\mathcal{G}_{register}[i]), & \text{if } \text{MacroDone}_i^t = \text{True} \text{ and } v_i^{local} < v_{register} \\
g_i^{t-1}, & \text{otherwise}
\end{cases}$$

**伪代码实现**:

```python
class Agent:
    def __init__(self, agent_id):
        self.agent_id = agent_id
        self.current_goal = 0  # 默认"Idle"
        self.local_version = 0
        self.macro_done = True
    
    def select_action(self, obs, global_register, global_version):
        # 懒加载：仅在宏动作完成时检查更新
        if self.macro_done and self.local_version < global_version:
            self.current_goal = global_register[self.agent_id]
            self.local_version = global_version
            print(f"Agent {self.agent_id} updated goal to {self.current_goal}")
        
        # 使用当前目标进行决策
        goal_embedding = E_goal[self.current_goal]
        x_input = torch.cat([obs, time_feature, goal_embedding])
        
        # 前向传播
        h = self.gru(x_input, self.hidden_state)
        logits = self.policy_head(h)
        action = torch.multinomial(F.softmax(logits, dim=-1), 1)
        
        return action
```

### 5.2 物理-语义混合状态 / Physically-Semantically Entangled State

GRU的隐状态 $h_t$ 同时编码：

1. **物理状态**: 智能体位置、持有物品、环境布局
2. **语义意图**: 当前目标、任务进度

**数学表示**:

$$h_t = f_{GRU}(o_t, p_t, g_t, h_{t-1})$$

其中 $f_{GRU}$ 是GRU的状态转移函数。

**信息流图**:

```
物理观测 o_t ──┐
              ├──→ x_input ──→ GRU ──→ h_t ──→ 动作分布
时序特征 p_t ──┤                ↑
              │                │
语义目标 g_t ──┘                └── h_{t-1}
```

---

## 6. 训练目标与损失函数 / Training Objective

### 6.1 PPO损失函数 / PPO Loss Function

Actor使用PPO算法训练，损失函数包含三部分：

$$\mathcal{L}_{Actor}(\theta) = \mathcal{L}_{CLIP}(\theta) - c_1 \mathcal{H}(\pi_\theta) + c_2 \mathcal{L}_{reg}(\theta)$$

**6.1.1 Clipped Surrogate Objective**

$$\mathcal{L}_{CLIP}(\theta) = \mathbb{E}_t \left[ \min(r_t(\theta) \hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon_{clip}, 1+\epsilon_{clip}) \hat{A}_t) \right]$$

其中：

$$r_t(\theta) = \frac{\pi_\theta(a_t | o_t, h_t, g_t)}{\pi_{\theta_{old}}(a_t | o_t, h_t, g_t)}$$

- $r_t(\theta)$: 重要性采样比率
- $\hat{A}_t$: 优势函数估计（由Critic提供）
- $\epsilon_{clip}$: 裁剪参数（通常0.1-0.2）

**物理意义**:
- $r_t > 1$: 新策略比旧策略更倾向选择 $a_t$
- $r_t < 1$: 新策略比旧策略更不倾向选择 $a_t$
- 裁剪防止策略更新过大

**6.1.2 熵正则化**

$$\mathcal{H}(\pi_\theta) = -\mathbb{E}_{a \sim \pi_\theta} [\log \pi_\theta(a | o, h, g)]$$

**作用**: 鼓励探索，防止策略过早收敛。

**6.1.3 正则化项**

$$\mathcal{L}_{reg}(\theta) = \|\theta\|_2^2$$

**作用**: 防止过拟合。

### 6.2 目标嵌入的梯度更新 / Goal Embedding Gradient Update

目标嵌入表 $\mathbf{E}_{goal}$ 通过反向传播自动更新：

$$\mathbf{E}_{goal} \leftarrow \mathbf{E}_{goal} - \alpha \nabla_{\mathbf{E}_{goal}} \mathcal{L}_{Actor}$$

**梯度计算**:

$$\frac{\partial \mathcal{L}_{Actor}}{\partial \mathbf{E}_{goal}[g_t]} = \frac{\partial \mathcal{L}_{Actor}}{\partial \log \pi_\theta} \cdot \frac{\partial \log \pi_\theta}{\partial h_t} \cdot \frac{\partial h_t}{\partial x^{(0)}_t} \cdot \frac{\partial x^{(0)}_t}{\partial \mathbf{E}_{goal}[g_t]}$$

**物理意义**:
- 如果执行目标 $g$ 导致高奖励 → $\mathbf{E}_{goal}[g]$ 朝着增强相关动作的方向更新
- 如果执行目标 $g$ 导致低奖励 → $\mathbf{E}_{goal}[g]$ 朝着抑制相关动作的方向更新

---

## 7. 实现细节 / Implementation Details

### 7.1 网络初始化 / Network Initialization

**Xavier初始化**:

$$W \sim \mathcal{U}\left(-\sqrt{\frac{6}{n_{in} + n_{out}}}, \sqrt{\frac{6}{n_{in} + n_{out}}}\right)$$

**偏置初始化**:

$$b = 0$$

**目标嵌入初始化**:

$$\mathbf{E}_{goal}[i] \sim \mathcal{N}(0, \frac{1}{\sqrt{d_{goal}}})$$

### 7.2 超参数配置 / Hyperparameter Configuration

| 参数 | 符号 | 建议值 | 说明 |
|------|------|--------|------|
| MLP层大小 | - | [32, 32] | 编码器隐藏层 |
| GRU隐藏层 | $d_{hidden}$ | 32 | 循环层大小 |
| 目标嵌入维度 | $d_{goal}$ | 64 | 语义向量维度 |
| 学习率 | $\alpha$ | 5e-4 | Actor学习率 |
| 裁剪参数 | $\epsilon_{clip}$ | 0.2 | PPO裁剪 |
| 熵系数 | $c_1$ | 0.01 | 探索权重 |
| 正则化系数 | $c_2$ | 1e-5 | L2正则化 |

---

## 8. 训练流程 / Training Procedure

### 8.1 数据收集 / Data Collection

```python
for episode in range(num_episodes):
    obs = env.reset()
    done = False
    
    while not done:
        # 1. 选择动作
        with torch.no_grad():
            action, log_prob, value = actor_critic.step(obs, goal)
        
        # 2. 执行动作
        next_obs, reward, done, info = env.step(action)
        
        # 3. 存储经验
        buffer.store(obs, action, reward, log_prob, value, goal)
        
        # 4. 检查目标更新（懒加载）
        if info['macro_done']:
            goal = check_goal_update(global_register)
        
        obs = next_obs
```

### 8.2 策略更新 / Policy Update

```python
for epoch in range(num_epochs):
    for batch in buffer.get_batches():
        # 1. 计算优势函数
        advantages = compute_gae(batch)
        
        # 2. 计算PPO损失
        new_log_probs = actor.evaluate(batch.obs, batch.actions, batch.goals)
        ratio = torch.exp(new_log_probs - batch.old_log_probs)
        
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1-clip_eps, 1+clip_eps) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()
        
        # 3. 反向传播
        optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
        optimizer.step()
```

---

**文档版本**: v1.0  
**最后更新**: 2025-12-28  
**下一部分**: 详见 03_ACTOR_MODULE_PART2.md (宏动作处理、异步对齐)
