# Critic模块：全局价值网络与双层目标屏蔽
# Critic Module: Global Value Network & Two-Stage Goal Shielding

## 1. 设计动机 / Design Motivation

### 1.1 核心问题

**需求**：LLM生成的目标需要被评估和过滤，防止不合理目标破坏训练

**挑战**：
1. 如何判断目标是否"合理"？
2. 基于什么信息做判断？（局部 vs 全局）
3. 如何避免训练信号不匹配？

### 1.2 错误方案分析

**方案X：Local Critic + 团队奖励训练**
```python
# 错误示例
V_local = LocalCritic(obs_i, goal_i)  # 只看局部
target = R_team  # 用全局奖励训练
```

**致命缺陷**：
- 输入：局部观测（信息不完整）
- 目标：全局回报（需要全局信息）
- 结果：网络无法学习准确映射，屏蔽决策随机

**类比**：让一个只看到厨房的人预测整个餐厅的营业额

---

## 2. 解决方案：双层屏蔽架构

### 2.1 整体架构

```
LLM生成新目标 g_new
    ↓
┌─────────────────────────────────────┐
│  第一层：可行性检查 (Feasibility)    │
│  输入：局部观测 obs_i + goal        │
│  输出：P(goal可达 | obs_i)          │
│  作用：快速过滤明显不合理的目标      │
└─────────────────────────────────────┘
    ↓ (feasibility > 0.5)
┌─────────────────────────────────────┐
│  第二层：价值评估 (Value)           │
│  输入：全局状态 s_all + goals       │
│  输出：ΔV = V(g_new) - V(g_old)    │
│  作用：在可行目标中选择最优的        │
└─────────────────────────────────────┘
    ↓ (ΔV > threshold)
接受新目标
```

### 2.2 设计理念

| 层级 | 问题 | 信息需求 | 网络类型 |
|------|------|---------|---------|
| 可行性 | "能不能做？" | 局部观测 | 分类器 |
| 价值 | "值不值得做？" | 全局状态 | 价值网络 |

**关键洞察**：
- 可行性判断只需局部信息（"厨房没盘子" → "Plate Food"不可行）
- 价值判断需要全局信息（考虑队友状态和协作）

---

## 3. 第一层：目标可行性预测器

### 3.1 数学定义

**目标**：学习条件概率

$$P(\text{goal } g \text{ 可达} \mid o_i, h_i)$$

其中：
- $o_i$: agent i的局部观测
- $h_i$: agent i的隐状态
- "可达"定义：在K步内完成目标（K=10-20）

### 3.2 网络架构

```
输入: obs_i ∈ R^{obs_dim}
  ↓
GRU Encoder
  ↓
h_i ∈ R^{hidden_dim}
  ↓
拼接 [h_i ⊕ goal_embedding(g)]
  ↓
MLP [hidden_dim+goal_dim → 128 → 64 → 1]
  ↓
Sigmoid
  ↓
P(feasible) ∈ [0, 1]
```

**代码实现**：
```python
class GoalFeasibilityPredictor(nn.Module):
    def __init__(self, obs_dim, hidden_dim, num_goals, goal_dim):
        super().__init__()
        self.obs_encoder = nn.GRU(obs_dim, hidden_dim)
        self.goal_embedding = nn.Embedding(num_goals, goal_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + goal_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, obs, hidden, goal_id):
        # 编码观测
        _, h = self.obs_encoder(obs, hidden)
        h = h.squeeze(0)
        
        # 编码目标
        g_emb = self.goal_embedding(goal_id)
        
        # 预测可行性
        x = torch.cat([h, g_emb], dim=-1)
        feasibility = self.classifier(x)
        return feasibility
```

### 3.3 训练数据生成

**自动标注**：从训练轨迹中提取

```python
def generate_feasibility_labels(trajectory, K=15):
    """
    从轨迹中生成可行性标签
    
    Args:
        trajectory: 包含 (obs, goal, achieved) 的轨迹
        K: 可达性时间窗口
    
    Returns:
        dataset: [(obs_i, goal, label), ...]
    """
    dataset = []
    
    for t in range(len(trajectory)):
        obs_t = trajectory[t].obs
        current_goal = trajectory[t].goal
        
        # 检查当前goal是否在K步内完成
        achieved = False
        for k in range(1, min(K+1, len(trajectory)-t)):
            if trajectory[t+k].goal_achieved[current_goal]:
                achieved = True
                break
        
        label = 1.0 if achieved else 0.0
        dataset.append((obs_t, current_goal, label))
        
        # 负样本：随机goal（大概率不可达）
        random_goal = sample_random_goal()
        dataset.append((obs_t, random_goal, 0.0))
    
    return dataset
```

### 3.4 训练目标

**二分类交叉熵**：

$$\mathcal{L}_{feas} = -\mathbb{E}_{(o,g,y) \sim \mathcal{D}} \left[ y \log P(g|o) + (1-y) \log(1-P(g|o)) \right]$$

**训练技巧**：
- 正负样本平衡（1:1比例）
- 数据增强：同一obs配对多个goal
- 在线更新：每N个episode更新一次

```python
def train_feasibility_predictor(predictor, buffer, optimizer):
    # 从buffer采样
    batch = buffer.sample_with_labels()
    
    # 前向传播
    pred = predictor(batch.obs, batch.hidden, batch.goal)
    
    # 计算损失
    loss = F.binary_cross_entropy(pred, batch.label)
    
    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    # 记录指标
    accuracy = ((pred > 0.5) == batch.label).float().mean()
    return loss.item(), accuracy.item()
```

---

## 4. 第二层：反事实价值评估器

### 4.1 核心思想

**不训练新网络，复用Global Critic + 反事实推理**

**问题**：切换agent i的目标从 $g_i^{old}$ 到 $g_i^{new}$，对团队价值的影响？

**答案**：比较两个反事实场景

$$\Delta V_i = V_{global}(s, \mathcal{G}^{new}) - V_{global}(s, \mathcal{G}^{old})$$

其中：
- $\mathcal{G}^{old} = \{g_1, \ldots, g_i^{old}, \ldots, g_N\}$
- $\mathcal{G}^{new} = \{g_1, \ldots, g_i^{new}, \ldots, g_N\}$

### 4.2 Global Critic架构

**标准MARL价值网络**：

```
输入: 所有agent的 (obs, goal)
  ↓
N个独立Encoder
  h_1 = Encoder_1(obs_1)
  h_2 = Encoder_2(obs_2)
  ...
  h_N = Encoder_N(obs_N)
  ↓
Transformer聚合
  h_joint = Transformer([h_1, ..., h_N])
  ↓
拼接所有goal embeddings
  g_all = [emb(g_1) ⊕ ... ⊕ emb(g_N)]
  ↓
Value Head
  V = MLP([h_joint ⊕ g_all])
  ↓
输出: V_global ∈ R^1
```

**代码实现**：
```python
class GlobalCritic(nn.Module):
    def __init__(self, n_agents, obs_dim, hidden_dim, num_goals, goal_dim):
        super().__init__()
        self.n_agents = n_agents
        
        # 每个agent独立编码器
        self.encoders = nn.ModuleList([
            nn.GRU(obs_dim, hidden_dim) for _ in range(n_agents)
        ])
        
        # Transformer聚合
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4),
            num_layers=2
        )
        
        # Goal embedding
        self.goal_embedding = nn.Embedding(num_goals, goal_dim)
        
        # Value head
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim + n_agents * goal_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    
    def forward(self, obs_list, hidden_list, goal_list):
        """
        Args:
            obs_list: [obs_1, ..., obs_N]
            hidden_list: [h_1, ..., h_N]
            goal_list: [g_1, ..., g_N]
        
        Returns:
            V_global: scalar
        """
        # 编码每个agent的观测
        h_list = []
        for i in range(self.n_agents):
            _, h_i = self.encoders[i](obs_list[i], hidden_list[i])
            h_list.append(h_i.squeeze(0))
        
        # Transformer聚合
        h_stack = torch.stack(h_list, dim=0)  # [N, batch, hidden]
        h_joint = self.transformer(h_stack)
        h_joint = h_joint.mean(dim=0)  # [batch, hidden]
        
        # 编码所有goals
        g_emb_list = [self.goal_embedding(g) for g in goal_list]
        g_all = torch.cat(g_emb_list, dim=-1)  # [batch, N*goal_dim]
        
        # 计算价值
        x = torch.cat([h_joint, g_all], dim=-1)
        v = self.value_head(x)
        return v.squeeze(-1)
```

### 4.3 训练Global Critic

**标准TD学习**：

$$\mathcal{L}_{critic} = \mathbb{E}\left[(V_{global}(s, \mathcal{G}) - R_{target})^2\right]$$

其中：

$$R_{target} = r_t + \gamma V_{global}(s_{t+1}, \mathcal{G}_{t+1})$$

**训练代码**：
```python
def train_global_critic(critic, buffer, optimizer, gamma=0.99):
    batch = buffer.sample()
    
    # 当前价值
    v_current = critic(batch.obs_list, batch.hidden_list, batch.goal_list)
    
    # 目标价值
    with torch.no_grad():
        v_next = critic(batch.next_obs_list, batch.next_hidden_list, batch.next_goal_list)
        target = batch.team_reward + gamma * v_next
    
    # TD loss
    loss = F.mse_loss(v_current, target)
    
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(critic.parameters(), max_norm=10.0)
    optimizer.step()
    
    return loss.item()
```

### 4.4 反事实价值估计

**实现**：
```python
class CounterfactualValueEstimator:
    def __init__(self, global_critic):
        self.critic = global_critic
    
    def estimate_goal_switch_value(self, obs_list, hidden_list, goal_list, 
                                   agent_id, new_goal):
        """
        估计切换agent_id的目标对团队价值的影响
        
        Args:
            obs_list: 所有agent的观测
            hidden_list: 所有agent的隐状态
            goal_list: 当前所有agent的目标
            agent_id: 要切换目标的agent
            new_goal: 新目标
        
        Returns:
            delta_v: 价值变化量
        """
        with torch.no_grad():
            # 场景1：保持当前目标
            v_old = self.critic(obs_list, hidden_list, goal_list)
            
            # 场景2：切换到新目标
            goal_list_new = goal_list.copy()
            goal_list_new[agent_id] = new_goal
            v_new = self.critic(obs_list, hidden_list, goal_list_new)
            
            # 价值差
            delta_v = v_new - v_old
        
        return delta_v.item()
```

---

## 5. 双层屏蔽集成

### 5.1 完整流程

```python
class TwoStageGoalShielding:
    def __init__(self, feasibility_predictor, global_critic, 
                 feas_threshold=0.5, value_threshold=-0.1):
        self.feasibility = feasibility_predictor
        self.value_estimator = CounterfactualValueEstimator(global_critic)
        self.feas_threshold = feas_threshold
        self.value_threshold = value_threshold
    
    def evaluate_goal(self, agent_id, obs_i, hidden_i, obs_all, hidden_all, 
                     goal_old, goal_new):
        """
        两阶段评估LLM生成的新目标
        
        Returns:
            accepted: bool
            reason: str
            metrics: dict
        """
        # ===== 第一层：可行性检查 =====
        feasibility = self.feasibility(obs_i, hidden_i, goal_new)
        
        if feasibility < self.feas_threshold:
            return False, f"Infeasible (P={feasibility:.2f})", {
                "stage": "feasibility",
                "feasibility": feasibility,
                "delta_v": None
            }
        
        # ===== 第二层：价值评估 =====
        goal_list = [goal_old] * len(obs_all)
        delta_v = self.value_estimator.estimate_goal_switch_value(
            obs_all, hidden_all, goal_list, agent_id, goal_new
        )
        
        if delta_v < self.value_threshold:
            return False, f"Low value (ΔV={delta_v:.2f})", {
                "stage": "value",
                "feasibility": feasibility,
                "delta_v": delta_v
            }
        
        # ===== 接受新目标 =====
        return True, f"Accepted (P={feasibility:.2f}, ΔV={delta_v:.2f})", {
            "stage": "accepted",
            "feasibility": feasibility,
            "delta_v": delta_v
        }
```

### 5.2 集成到LLM触发流程

```python
def llm_intervention_with_shielding(env, agents, llm, shielding, goal_table):
    """LLM介入 + 目标屏蔽"""
    
    # 1. LLM生成新目标
    context = construct_llm_context(env, agents)
    new_goals = llm.generate_goals(context)
    
    # 2. 对每个agent的新目标进行屏蔽
    accepted_goals = []
    rejection_reasons = []
    
    for i, new_goal in enumerate(new_goals):
        obs_i = agents[i].get_obs()
        hidden_i = agents[i].get_hidden()
        obs_all = [a.get_obs() for a in agents]
        hidden_all = [a.get_hidden() for a in agents]
        goal_old = goal_table.get_goal(i)
        
        # 屏蔽评估
        accepted, reason, metrics = shielding.evaluate_goal(
            agent_id=i,
            obs_i=obs_i,
            hidden_i=hidden_i,
            obs_all=obs_all,
            hidden_all=hidden_all,
            goal_old=goal_old,
            goal_new=new_goal
        )
        
        if accepted:
            accepted_goals.append(new_goal)
            goal_table.update_goal(i, new_goal)
        else:
            accepted_goals.append(goal_old)  # 保持旧目标
            rejection_reasons.append((i, reason, metrics))
    
    # 3. 记录统计
    acceptance_rate = sum([1 for g in accepted_goals if g != goal_old]) / len(agents)
    log_shielding_stats(acceptance_rate, rejection_reasons)
    
    return accepted_goals
```

---

## 6. 理论分析

### 6.1 为什么这个方案合理？

**定理1（信息匹配）**：
- 可行性预测器：输入=局部信息，输出=局部属性（可达性）✓
- 价值估计器：输入=全局信息，输出=全局属性（团队价值）✓

**定理2（训练稳定性）**：
- 可行性预测器：监督学习，标签明确，收敛有保证
- Global Critic：标准TD学习，理论成熟

**定理3（屏蔽有效性）**：
设 $g^{bad}$ 是不合理目标，则：

$$P(\text{reject } g^{bad}) \geq P(\text{infeasible}) + (1-P(\text{infeasible})) \cdot P(\Delta V < 0)$$

即：两层屏蔽提供双重保护

### 6.2 与单Critic方案对比

| 维度 | 单Local Critic | 双层屏蔽（本方案） |
|------|---------------|------------------|
| 理论一致性 | ❌ 输入-输出不匹配 | ✅ 信息匹配 |
| 训练稳定性 | ❌ 高方差 | ✅ 监督学习+TD |
| 计算开销 | 低 | 中（两次前向传播） |
| 屏蔽准确性 | 低（随机） | 高（双重验证） |
| 可解释性 | 低 | 高（分层决策） |

### 6.3 消融实验设计

**必做实验**：

1. **只用可行性 vs 只用价值 vs 双层**
   - 指标：接受率、任务成功率、训练稳定性

2. **不同阈值组合**
   - feas_threshold ∈ {0.3, 0.5, 0.7}
   - value_threshold ∈ {-0.2, -0.1, 0.0}

3. **可行性预测器的准确性**
   - 在测试集上评估分类准确率
   - 与人类标注对比

4. **反事实估计的准确性**
   - 比较 ΔV 预测 vs 实际执行后的价值变化

---

## 7. 实现细节

### 7.1 超参数配置

| 参数 | 符号 | 建议值 | 说明 |
|------|------|--------|------|
| 可行性阈值 | $\theta_{feas}$ | 0.5 | 平衡精确率和召回率 |
| 价值阈值 | $\theta_{value}$ | -0.1 | 允许小幅价值下降（探索） |
| 可达时间窗口 | $K$ | 15 | 定义"可达"的步数 |
| 可行性学习率 | $\alpha_{feas}$ | 1e-3 | 标准值 |
| Critic学习率 | $\alpha_{critic}$ | 5e-4 | 略低于Actor |
| 更新频率 | $f_{update}$ | 每5 episodes | 可行性预测器更新频率 |

### 7.2 训练流程

```python
# 主训练循环
for episode in range(num_episodes):
    # 1. 正常RL训练
    trajectory = rollout_episode(env, agents)
    
    # 2. 更新Global Critic
    train_global_critic(critic, trajectory, optimizer_critic)
    
    # 3. 更新Actor (PPO)
    train_actor(actor, critic, trajectory, optimizer_actor)
    
    # 4. 每N个episode更新可行性预测器
    if episode % 5 == 0:
        feas_data = generate_feasibility_labels(trajectory)
        train_feasibility_predictor(feas_predictor, feas_data, optimizer_feas)
    
    # 5. LLM触发检查
    if should_trigger_llm(episode_rewards):
        new_goals = llm_intervention_with_shielding(
            env, agents, llm, shielding, goal_table
        )
```

### 7.3 日志与可视化

```python
# 记录屏蔽统计
shielding_stats = {
    "acceptance_rate": [],
    "rejection_by_feasibility": [],
    "rejection_by_value": [],
    "avg_feasibility_score": [],
    "avg_delta_v": []
}

# 可视化
def plot_shielding_analysis(stats):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 接受率趋势
    axes[0,0].plot(stats["acceptance_rate"])
    axes[0,0].set_title("Goal Acceptance Rate")
    
    # 拒绝原因分布
    axes[0,1].bar(["Feasibility", "Value"], 
                  [stats["rejection_by_feasibility"][-1],
                   stats["rejection_by_value"][-1]])
    axes[0,1].set_title("Rejection Reasons")
    
    # 可行性分数分布
    axes[1,0].hist(stats["avg_feasibility_score"], bins=20)
    axes[1,0].set_title("Feasibility Score Distribution")
    
    # 价值变化分布
    axes[1,1].hist(stats["avg_delta_v"], bins=20)
    axes[1,1].set_title("ΔV Distribution")
    
    plt.tight_layout()
    plt.savefig("shielding_analysis.png")
```

---

## 8. 常见问题

### Q1: 为什么不直接用Global Critic做屏蔽？

**A**: 可以，但会漏掉"局部不可行"的情况。

例如：Global Critic看到"队友有盘子"，认为"Plate Food"价值高，但agent自己附近没盘子，执行会失败。

可行性预测器提供第一道防线。

### Q2: 可行性预测器会不会过拟合？

**A**: 通过以下方式缓解：
- 数据增强：同一obs配对多个goal
- 正则化：Dropout + L2
- 在线更新：持续接收新数据

### Q3: 反事实估计的计算开销大吗？

**A**: 不大，只需两次Global Critic前向传播：
- V(g_old)
- V(g_new)

相比LLM推理（秒级），这是毫秒级开销。

### Q4: 如何选择阈值？

**A**: 
- 初期：宽松阈值（feas=0.3, value=-0.2）鼓励探索
- 后期：严格阈值（feas=0.7, value=0.0）保证质量
- 自适应：根据接受率动态调整

### Q5: 能否用Ensemble提高鲁棒性？

**A**: 可以，训练多个可行性预测器：
```python
feasibility = mean([pred_i(obs, goal) for pred_i in ensemble])
```

代价是计算量增加。

---

## 9. 实现检查清单

### 阶段1: 基础实现
- [ ] 实现Global Critic（Transformer聚合）
- [ ] 实现可行性预测器
- [ ] 实现反事实价值估计器
- [ ] 集成双层屏蔽逻辑

### 阶段2: 训练流程
- [ ] 实现可行性标签自动生成
- [ ] 实现可行性预测器训练循环
- [ ] 集成到主训练流程

### 阶段3: 评估与调试
- [ ] 验证可行性预测器准确率
- [ ] 验证反事实估计准确性
- [ ] 消融实验（单层 vs 双层）

### 阶段4: 优化
- [ ] 超参数搜索（阈值）
- [ ] 添加自适应阈值机制
- [ ] 可视化屏蔽统计

---

**文档版本**: v3.0  
**最后更新**: 2025-12-29  
**核心改进**: 解决信息匹配问题，理论自洽
