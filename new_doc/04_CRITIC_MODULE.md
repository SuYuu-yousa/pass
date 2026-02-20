# Critic模块：双层价值网络与语义屏蔽
# Critic Module: Dual-Level Value Network & Semantic Shielding

## 1. 模块概述 / Module Overview

Critic模块采用**双Critic架构**，分离训练和决策职责：

1. **Global Critic (全局价值网络)**: 
   - 职责: 评估团队整体价值，训练Actor
   - 输入: 所有agent的完整信息
   - 输出: V_joint ∈ R^1（团队联合价值）

2. **Local Critic (局部价值网络)**:
   - 职责: 评估单个agent的价值，Value Shielding
   - 输入: 单个agent的局部信息
   - 输出: V_i ∈ R^1（agent i的个体价值）

**设计理念**: 
- 训练和决策使用不同的价值函数
- 避免训练-推理分布不匹配
- 理论上严谨，语义上清晰

---

## 2. 架构设计 / Architecture Design

### 2.1 整体架构图 / Overall Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    双Critic系统架构                          │
│                 Dual-Critic System Architecture              │
└─────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│  共享编码层 (Shared Encoding Layer)                           │
│  ┌────────────────────────────────────────────────────────┐  │
│  │ Agent 1: [obs₁ ⊕ time₁] → Encoder₁ → h₁ (shared)     │  │
│  │ Agent 2: [obs₂ ⊕ time₂] → Encoder₂ → h₂ (shared)     │  │
│  │   ...                                                  │  │
│  │ Agent N: [obsₙ ⊕ timeₙ] → Encoderₙ → hₙ (shared)     │  │
│  └────────────────────────────────────────────────────────┘  │
│  注意: N个Encoder参数在两个Critic间共享                       │
└──────────────────────────────────────────────────────────────┘
         ↓                                    ↓
┌─────────────────────────┐      ┌─────────────────────────────┐
│  Global Critic          │      │  Local Critic (×N)          │
│  (用于训练Actor)         │      │  (用于Value Shielding)       │
├─────────────────────────┤      ├─────────────────────────────┤
│ 输入: [h₁, h₂, ..., hₙ] │      │ 输入: h_i (单个agent)        │
│       [g₁, g₂, ..., gₙ] │      │       g_i (单个goal)         │
│         ↓               │      │         ↓                   │
│ Transformer聚合         │      │ 无需聚合                     │
│         ↓               │      │         ↓                   │
│ 拼接所有goals           │      │ 拼接单个goal                 │
│         ↓               │      │         ↓                   │
│ Value Head (Global)     │      │ Value Head (Local)          │
│         ↓               │      │         ↓                   │
│ V_joint ∈ R^1           │      │ V_i ∈ R^1                   │
│                         │      │                             │
│ 用途:                   │      │ 用途:                        │
│ • 计算GAE优势函数        │      │ • Value Shielding决策       │
│ • 训练Actor/Critic      │      │ • LLM目标筛选               │
│ • TD-error计算          │      │ • 异常检测触发               │
└─────────────────────────┘      └─────────────────────────────┘
```

### 2.2 关键设计决策 / Key Design Decisions

#### 决策1: 为什么需要两个Critic？

**问题**: 单Critic + 零填充存在理论缺陷
- 训练时输入: [obs₁, obs₂, obs₃]
- 推理时输入: [obs₁, 0, 0]
- 分布不匹配 → 输出语义不明确

**解决方案**: 双Critic架构
- Global Critic: 始终输入完整信息
- Local Critic: 始终输入单agent信息
- 训练-推理分布一致

#### 决策2: 为什么共享Encoder？

**优点**:
1. **减少参数量**: 避免维护2N个独立Encoder
2. **知识迁移**: 底层特征提取能力共享
3. **训练效率**: 同时更新两个Critic的Encoder

**实现**:
```python
# 共享Encoder参数
shared_encoders = nn.ModuleList([
    GRUEncoder(obs_dim, hidden_dim) for _ in range(n_agents)
])

# Global Critic使用
h_all = [encoder(obs_i) for encoder, obs_i in zip(shared_encoders, all_obs)]
V_joint = global_value_head(aggregate(h_all, all_goals))

# Local Critic使用
h_i = shared_encoders[i](obs_i)
V_i = local_value_head[i](h_i, goal_i)
```

#### 决策3: Local Critic是否需要N个独立网络？

**方案A**: N个完全独立的Local Critic
- 优点: 最大灵活性，支持异构agent
- 缺点: 参数量大，训练慢

**方案B**: 单个Local Critic + agent_id embedding（推荐）
- 优点: 参数共享，泛化能力强
- 缺点: 假设agent同构

**采用方案B**:
```python
V_i = LocalCritic(h_i, goal_i, agent_id_embedding[i])
```

---

## 3. 数学形式化 / Mathematical Formalization

### 3.1 Global Critic (全局价值函数)

**定义**:

$$V_{global}(s, h, \mathcal{G}) = \mathbb{E}_{\pi}\left[\sum_{t=0}^{\infty} \gamma^t r_t^{team} \mid s_0=s, h_0=h, \mathcal{G}_0=\mathcal{G}\right]$$

其中:
- $s$: 全局状态（所有agent的观测）
- $h = \{h_1, \ldots, h_N\}$: 所有agent的隐状态
- $\mathcal{G} = \{g_1, \ldots, g_N\}$: 所有agent的目标
- $r_t^{team}$: 团队奖励（可能包含协作奖励）

**前向传播**:

$$\begin{aligned}
h_i &= \text{Encoder}_i(o_i, p_i), \quad \forall i \in [1, N] \\
h_{joint} &= \text{Transformer}([h_1, h_2, \ldots, h_N]) \\
g_{all} &= [\mathbf{E}_{goal}[g_1] \oplus \mathbf{E}_{goal}[g_2] \oplus \cdots \oplus \mathbf{E}_{goal}[g_N]] \\
x_{global} &= \text{Flatten}([h_{joint} \oplus g_{all}]) \\
V_{global} &= \text{MLP}_{global}(x_{global}) \in \mathbb{R}^1
\end{aligned}$$

**训练目标**:

$$\mathcal{L}_{global} = \mathbb{E}\left[(V_{global}(s, h, \mathcal{G}) - R_{team})^2\right]$$

其中 $R_{team} = \sum_{t=0}^{T} \gamma^t r_t^{team}$ 是实际团队回报。

---

### 3.2 Local Critic (局部价值函数)

**定义**:

$$V_{local}^i(o_i, h_i, g_i) = \mathbb{E}_{\pi_i}\left[\sum_{t=0}^{\infty} \gamma^t r_t^i \mid o_{i,0}=o_i, h_{i,0}=h_i, g_{i,0}=g_i\right]$$

其中:
- $o_i$: agent i的局部观测
- $h_i$: agent i的隐状态
- $g_i$: agent i的目标
- $r_t^i$: agent i的个体奖励（可以是团队奖励的credit assignment）

**前向传播**:

$$\begin{aligned}
h_i &= \text{Encoder}_i(o_i, p_i) \quad \text{(与Global共享)} \\
g_i^{emb} &= \mathbf{E}_{goal}[g_i] \\
e_{id} &= \mathbf{E}_{agent\_id}[i] \quad \text{(agent身份嵌入)} \\
x_{local} &= [h_i \oplus g_i^{emb} \oplus e_{id}] \\
V_{local}^i &= \text{MLP}_{local}(x_{local}) \in \mathbb{R}^1
\end{aligned}$$

**训练目标**:

$$\mathcal{L}_{local} = \mathbb{E}\left[\sum_{i=1}^{N} (V_{local}^i(o_i, h_i, g_i) - R_i)^2\right]$$

其中 $R_i$ 是agent i的实际回报。

**如何定义 $R_i$？**

方案1: 使用团队奖励（简单）
$$R_i = R_{team}$$

方案2: 使用差分奖励（理论严谨）
$$R_i = R_{team} - R_{team}^{-i}$$
其中 $R_{team}^{-i}$ 是移除agent i后的团队奖励（需要额外rollout）

方案3: 使用Shapley值（计算昂贵）
$$R_i = \frac{1}{N!} \sum_{\text{permutations}} [R(\text{with } i) - R(\text{without } i)]$$

**推荐**: 方案1（简单有效），在实践中Local Critic会自动学习到合理的个体价值估计。

---

### 3.3 两个Critic的关系

**理想关系**:

$$V_{global}(s, \mathcal{G}) \approx \sum_{i=1}^{N} V_{local}^i(o_i, g_i) + \text{Synergy}(\mathcal{G})$$

其中 $\text{Synergy}(\mathcal{G})$ 是协作增益。

**物理意义**:
- 如果 $\text{Synergy} > 0$: 协作产生正向增益
- 如果 $\text{Synergy} < 0$: 目标冲突导致负增益
- 如果 $\text{Synergy} \approx 0$: agent间相对独立

**可选**: 显式建模Synergy
$$V_{global} = \sum_{i=1}^{N} V_{local}^i + \text{MLP}_{synergy}([g_1, \ldots, g_N])$$

---

## 4. Value Shielding机制 / Value Shielding Mechanism

### 4.1 核心原理 / Core Principle

**使用Local Critic进行目标筛选**:

当LLM为agent $i$ 生成新目标 $g_i^{new}$ 时，计算:

$$\Delta V_i = V_{local}^i(o_i, h_i, g_i^{new}) - V_{local}^i(o_i, h_i, g_i^{old})$$

**决策规则**:

$$\text{Accept}(g_i^{new}) = \begin{cases}
\text{True}, & \text{if } \Delta V_i > \theta \\
\text{False}, & \text{otherwise}
\end{cases}$$

其中 $\theta$ 是阈值（可以是0或负值，允许一定的探索）。

### 4.2 屏蔽策略 / Shielding Strategies

#### 策略1: 绝对改进 (Absolute Improvement)

$$\text{Accept} \Leftrightarrow V_{local}^i(g_i^{new}) > V_{local}^i(g_i^{old})$$

**优点**: 简单直接
**缺点**: 过于保守，可能阻止探索

#### 策略2: 相对阈值 (Relative Threshold)

$$\text{Accept} \Leftrightarrow V_{local}^i(g_i^{new}) > \alpha \cdot V_{local}^i(g_i^{old})$$

其中 $\alpha \in (0, 1)$（如0.8），允许一定的价值下降。

**优点**: 平衡探索与利用
**缺点**: 需要调参

#### 策略3: 置信区间 (Confidence Interval)

使用Ensemble或Dropout估计不确定性:

$$\text{Accept} \Leftrightarrow \mu(V_{local}^i(g_i^{new})) - \sigma(V_{local}^i(g_i^{new})) > V_{local}^i(g_i^{old})$$

**优点**: 考虑不确定性，更鲁棒
**缺点**: 计算开销大

**推荐**: 策略2（相对阈值）

### 4.3 屏蔽流程图 / Shielding Workflow

```
LLM生成新目标 g_i^new
    ↓
计算 V_local^i(o_i, h_i, g_i^new)  ← 使用Local Critic
    ↓
计算 V_local^i(o_i, h_i, g_i^old)
    ↓
ΔV_i = V_new - V_old
    ↓
ΔV_i > threshold ?
    ↓ Yes                    ↓ No
接受 g_i^new            拒绝 g_i^new
    ↓                        ↓
更新GoalTable           保持 g_i^old
    ↓                        ↓
记录: accepted          记录: rejected
    ↓                        ↓
继续执行                触发反馈 (可选)
                            ↓
                        LLM重新生成 (可选)
```

### 4.4 代码实现 / Implementation

```python
def value_shielding(local_critic, agent_id, obs, hidden, goal_old, goal_new, alpha=0.8):
    """
    使用Local Critic进行Value Shielding
    
    Args:
        local_critic: Local Critic网络
        agent_id: agent的ID
        obs: agent的观测
        hidden: agent的隐状态
        goal_old: 当前目标
        goal_new: LLM提议的新目标
        alpha: 相对阈值
    
    Returns:
        accepted: bool, 是否接受新目标
        delta_v: float, 价值变化量
        reason: str, 决策原因
    """
    with torch.no_grad():
        # 计算新目标的价值
        v_new = local_critic(obs, hidden, goal_new, agent_id)
        
        # 计算旧目标的价值
        v_old = local_critic(obs, hidden, goal_old, agent_id)
        
        # 计算价值变化
        delta_v = v_new - v_old
        threshold = (alpha - 1.0) * v_old  # 允许一定的下降
        
        # 决策
        if delta_v > threshold:
            return True, delta_v.item(), f"Accepted: ΔV={delta_v:.3f} > {threshold:.3f}"
        else:
            return False, delta_v.item(), f"Rejected: ΔV={delta_v:.3f} <= {threshold:.3f}"
```

---

## 5. 训练流程 / Training Procedure

### 5.1 联合训练 / Joint Training

**同时训练两个Critic**:

```python
def train_critics(global_critic, local_critic, buffer, optimizer_global, optimizer_local):
    for batch in buffer.get_batches():
        # ===== 训练Global Critic =====
        # 1. 前向传播
        v_global = global_critic(batch.all_obs, batch.all_goals, batch.all_hidden)
        
        # 2. 计算目标值
        with torch.no_grad():
            v_next = global_critic(batch.next_obs, batch.next_goals, batch.next_hidden)
            target_global = batch.team_rewards + gamma * v_next
        
        # 3. 计算损失
        loss_global = F.mse_loss(v_global, target_global)
        
        # 4. 反向传播
        optimizer_global.zero_grad()
        loss_global.backward()
        optimizer_global.step()
        
        # ===== 训练Local Critic =====
        # 1. 前向传播（每个agent）
        v_local_list = []
        for i in range(n_agents):
            v_i = local_critic(batch.obs[i], batch.goals[i], batch.hidden[i], agent_id=i)
            v_local_list.append(v_i)
        v_local = torch.stack(v_local_list)
        
        # 2. 计算目标值
        with torch.no_grad():
            v_next_local = []
            for i in range(n_agents):
                v_i_next = local_critic(batch.next_obs[i], batch.next_goals[i], 
                                       batch.next_hidden[i], agent_id=i)
                v_next_local.append(v_i_next)
            v_next_local = torch.stack(v_next_local)
            
            # 使用团队奖励作为个体目标（简化版）
            target_local = batch.team_rewards.unsqueeze(0).expand(n_agents, -1) + gamma * v_next_local
        
        # 3. 计算损失
        loss_local = F.mse_loss(v_local, target_local)
        
        # 4. 反向传播
        optimizer_local.zero_grad()
        loss_local.backward()
        optimizer_local.step()
    
    return loss_global.item(), loss_local.item()
```

### 5.2 训练技巧 / Training Tips

#### 技巧1: Encoder参数共享

```python
# 共享Encoder，独立Value Head
class DualCritic(nn.Module):
    def __init__(self):
        super().__init__()
        # 共享Encoder
        self.shared_encoders = nn.ModuleList([...])
        
        # Global Critic的Value Head
        self.global_transformer = GPT2Model(...)
        self.global_value_head = nn.Linear(...)
        
        # Local Critic的Value Head
        self.local_value_head = nn.Linear(...)
    
    def forward_global(self, all_obs, all_goals):
        # 使用共享Encoder
        h_all = [enc(obs) for enc, obs in zip(self.shared_encoders, all_obs)]
        # Global特有的聚合和输出
        ...
        return v_global
    
    def forward_local(self, obs_i, goal_i, agent_id):
        # 使用共享Encoder
        h_i = self.shared_encoders[agent_id](obs_i)
        # Local特有的输出
        ...
        return v_local
```

#### 技巧2: 损失权重平衡

```python
# Global Critic更重要（用于训练Actor）
loss_total = loss_global + 0.5 * loss_local
```

#### 技巧3: 异步更新

```python
# Global Critic每步更新
# Local Critic每K步更新（减少计算）
if step % K == 0:
    update_local_critic()
```

---

## 6. 理论分析 / Theoretical Analysis

### 6.1 收敛性保证 / Convergence Guarantee

**定理**: 在表格型MDP中，如果满足:
1. 充分探索（sufficient exploration）
2. 学习率递减（diminishing learning rate）
3. 奖励有界（bounded rewards）

则Global Critic和Local Critic都会收敛到真实价值函数。

**证明**: 标准TD学习收敛性证明（Tsitsiklis & Van Roy, 1997）

### 6.2 Value Shielding的有效性 / Effectiveness of Value Shielding

**引理**: 如果Local Critic准确估计个体价值，则Value Shielding可以过滤掉至少 $(1-\epsilon)$ 的有害目标。

**证明**:
设 $g^{bad}$ 是有害目标，满足 $V_{local}(g^{bad}) < V_{local}(g^{current})$。

如果Local Critic的估计误差 $|V_{local} - V_{local}^*| < \delta$，则:

$$P(\text{reject } g^{bad}) = P(V_{local}(g^{bad}) < \alpha \cdot V_{local}(g^{current}))$$

当 $\delta$ 足够小且 $\alpha$ 适当选择时，该概率接近1。

### 6.3 与其他方法的对比 / Comparison with Other Methods

| 方法 | 理论严谨性 | 计算开销 | 实现复杂度 |
|------|-----------|---------|-----------|
| 单Critic+零填充 | ❌ 分布不匹配 | 低 | 低 |
| 双Critic（本方案） | ✅ 理论清晰 | 中 | 中 |
| QMIX分解 | ✅ 单调性保证 | 低 | 高 |
| Shapley值 | ✅ 公平性保证 | 高 | 高 |

---

## 7. 实验配置 / Experimental Configuration

### 7.1 超参数设置 / Hyperparameter Settings

| 参数 | 符号 | 建议值 | 说明 |
|------|------|--------|------|
| Global Critic学习率 | $\alpha_g$ | 1e-3 | 标准值 |
| Local Critic学习率 | $\alpha_l$ | 5e-4 | 略低于Global |
| 折扣因子 | $\gamma$ | 0.99 | 长期规划 |
| GAE参数 | $\lambda$ | 0.95 | 偏差-方差权衡 |
| 屏蔽阈值 | $\alpha$ | 0.8 | 相对阈值 |
| Local更新频率 | $K$ | 5 | 每5步更新一次 |
| 损失权重 | $w_l$ | 0.5 | Local损失权重 |

### 7.2 消融实验 / Ablation Studies

**必做实验**:

1. **双Critic vs 单Critic**:
   - 对比Value Shielding的准确性
   - 指标: 接受率、任务成功率

2. **共享Encoder vs 独立Encoder**:
   - 对比参数量和性能
   - 指标: 训练速度、最终性能

3. **不同屏蔽策略**:
   - 绝对改进 vs 相对阈值 vs 置信区间
   - 指标: 探索效率、稳定性

4. **Local Critic的训练目标**:
   - 团队奖励 vs 差分奖励
   - 指标: V_local的准确性

---

## 8. 常见问题 / FAQ

### Q1: 为什么不用单Critic+零填充？

**A**: 存在训练-推理分布不匹配问题：
- 训练时从未见过零填充输入
- 推理时的输出没有理论保证
- 可能导致Value Shielding失效

双Critic架构保证训练和推理分布一致。

### Q2: 两个Critic会不会参数量翻倍？

**A**: 不会，因为：
- Encoder参数共享（占大部分参数）
- 只有Value Head独立（参数很少）
- 实际参数增加 < 20%

### Q3: Local Critic如何定义个体奖励？

**A**: 三种方案：
1. **简单**: 直接用团队奖励（推荐）
2. **严谨**: 用差分奖励（需要额外rollout）
3. **理论**: 用Shapley值（计算昂贵）

实践中方案1已足够，网络会自动学习合理的个体价值。

### Q4: Global Critic和Local Critic的关系是什么？

**A**: 理想情况下：
$$V_{global} \approx \sum_{i} V_{local}^i + \text{Synergy}$$

- 如果任务高度协作，Synergy > 0
- 如果agent独立，Synergy ≈ 0
- 可以显式建模Synergy（可选）

### Q5: Value Shielding会不会过于保守？

**A**: 可以通过调整阈值 $\alpha$ 控制：
- $\alpha = 1.0$: 只接受改进的目标（保守）
- $\alpha = 0.8$: 允许20%的价值下降（平衡）
- $\alpha = 0.5$: 允许50%的价值下降（激进）

建议初期用0.7，后期用0.9。

### Q6: 如何验证Local Critic的准确性？

**A**: 计算与真实边际贡献的相关性：
```python
# 真实边际贡献
V_marginal_true = V_global(all) - V_global(all_except_i)

# Local Critic估计
V_local_est = local_critic(obs_i, goal_i, i)

# 相关性应该 > 0.7
correlation = compute_correlation(V_marginal_true, V_local_est)
```

### Q7: 能否用单个Local Critic处理所有agent？

**A**: 可以，使用agent_id embedding：
```python
V_i = LocalCritic(h_i, goal_i, agent_id_embedding[i])
```

优点: 参数共享，泛化能力强
缺点: 假设agent同构

### Q8: 训练时Global和Local的损失差异很大怎么办？

**A**: 调整损失权重：
```python
loss_total = loss_global + w_local * loss_local
```

或使用自适应权重：
```python
w_local = loss_global.detach() / (loss_local.detach() + 1e-8)
```

---

## 9. 实现检查清单 / Implementation Checklist

### 阶段1: 基础实现
- [ ] 实现共享Encoder
- [ ] 实现Global Critic（Transformer聚合）
- [ ] 实现Local Critic（单agent输入）
- [ ] 实现双Critic联合训练

### 阶段2: Value Shielding
- [ ] 实现相对阈值屏蔽策略
- [ ] 集成到LLM触发流程
- [ ] 添加屏蔽统计日志

### 阶段3: 优化
- [ ] 添加PopArt归一化（可选）
- [ ] 实现异步更新（Local Critic）
- [ ] 添加梯度裁剪

### 阶段4: 验证
- [ ] 验证Local Critic与边际贡献的相关性
- [ ] 消融实验（双Critic vs 单Critic）
- [ ] 可视化Value Shielding效果

---

**文档版本**: v2.0  
**最后更新**: 2025-12-29  
**设计理念**: 理论严谨，工程实用
