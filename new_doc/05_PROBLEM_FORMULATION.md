# PASS框架问题形式化定义

## 简明版本

**Given (输入)**
- 多智能体环境状态 s_t ∈ S
- 历史交互轨迹 τ = {(s, a, r, g)}
- 预训练大语言模型 LLM_θ

**Assume (假设条件)**
- 部分可观测马尔可夫决策过程 (Dec-POMDP)
- LLM推理成本远高于RL策略执行
- 语义目标空间可以桥接LLM与RL

**Objective (优化目标)**
- 最大化累积回报: max E[∑_{t=0}^∞ γ^t r_t]
- 最小化LLM调用频率: min f_LLM
- 保持语义一致性: align(LLM, RL)

**Subject to (约束条件)**
- 物理异步: LLM与RL解耦执行
- 语义同步: 目标空间实时对齐
- 价值屏蔽: 防止语义偏离导致的性能崩溃

---

## 详细解释

### 1. Given (输入) - 我们拥有什么

#### 1.1 环境状态
```
s_t = {o_1^t, o_2^t, ..., o_n^t}
```
- **o_i^t**: 智能体i在时刻t的局部观测
- **n**: 智能体数量
- **S**: 全局状态空间

#### 1.2 历史交互轨迹
```
τ = {(s_0, a_0, r_0, g_0), (s_1, a_1, r_1, g_1), ..., (s_T, a_T, r_T, g_T)}
```
- **s_t**: 时刻t的状态
- **a_t**: 执行的动作
- **r_t**: 获得的奖励
- **g_t**: 当前语义目标
- **T**: 轨迹长度

#### 1.3 预训练大语言模型
```
LLM_θ: Context → Goal_semantic
```
- **θ**: LLM的预训练参数（冻结）
- **Context**: 结构化的上下文输入（状态、历史、任务描述）
- **Goal_semantic**: 自然语言形式的语义目标

---

### 2. Assume (假设条件) - 问题设定

#### 2.1 部分可观测马尔可夫决策过程
```
Dec-POMDP = <N, S, {A_i}, {O_i}, T, R, {Ω_i}, γ>
```
- **N**: 智能体数量
- **S**: 全局状态空间
- **A_i**: 智能体i的动作空间
- **O_i**: 智能体i的观测空间
- **T**: 状态转移函数 T: S × A → S
- **R**: 奖励函数 R: S × A → ℝ
- **Ω_i**: 观测函数 Ω_i: S → O_i
- **γ**: 折扣因子 γ ∈ [0, 1)

**关键假设**:
- 每个智能体只能观测到局部信息
- 全局状态不可直接访问
- 需要通过通信或协调机制实现合作

#### 2.2 计算成本假设
```
Cost_LLM >> Cost_RL
```
- **LLM推理**: ~100-1000ms，需要GPU资源
- **RL策略**: ~1-10ms，轻量级神经网络
- **频率比**: LLM调用频率应远低于RL执行频率

**实际约束**:
- LLM不能每步调用（物理上不可行）
- 需要触发机制决定何时调用LLM
- 异步执行避免阻塞RL训练

#### 2.3 语义桥接假设
```
∃ Goal Space G: LLM_output ≈ Embedding(G) ≈ RL_input
```
- **G**: 中间语义目标空间
- **Embedding**: 目标编码器 φ: G_text → G_vector
- **桥接作用**: 将LLM的自然语言输出转换为RL可用的向量表示

**关键性质**:
- 目标空间维度远小于状态-动作空间
- 语义目标具有时间持久性（不需要每步更新）
- 目标嵌入保留语义相似性

---

### 3. Objective (优化目标) - 我们要做什么

#### 3.1 主目标：最大化累积回报
```
J(π) = E_{τ~π} [∑_{t=0}^∞ γ^t r_t]

π*(s, g) = argmax_π J(π)
```
- **π**: 目标条件策略 π(a|s, g)
- **g**: 当前语义目标
- **τ**: 轨迹分布

**优化方法**: PPO (Proximal Policy Optimization)
```
L^CLIP(θ) = E_t [min(r_t(θ)Â_t, clip(r_t(θ), 1-ε, 1+ε)Â_t)]
```

#### 3.2 次目标：最小化LLM调用频率
```
f_LLM = (1/T) ∑_{t=0}^T 𝟙[Trigger(s_t, τ_t) = True]

min f_LLM, subject to: Performance(f_LLM) ≥ α · Performance(f_max)
```
- **Trigger**: 触发函数，决定是否调用LLM
- **𝟙**: 指示函数
- **α**: 性能保持阈值（如0.95）

**触发机制**:
```
Trigger = (Δ_value > θ_v) ∨ (Δ_state > θ_s) ∨ (t - t_last > T_max)
```
- **Δ_value**: 价值函数变化
- **Δ_state**: 状态分布偏移
- **T_max**: 最大间隔步数

#### 3.3 约束目标：保持语义一致性
```
Alignment = Consistency(LLM_goal, RL_behavior)

max Alignment = max E[V^π(s, g_LLM)]
```
- **g_LLM**: LLM生成的目标
- **V^π(s, g)**: 目标条件价值函数
- **Consistency**: 语义一致性度量

**度量方式**:
- Goal达成率: P(achieve g | π, s)
- 价值相关性: Corr(V(s, g), R_actual)
- 行为对齐度: KL(π(·|s, g_LLM) || π_expert(·|s))

---

### 4. Subject to (约束条件) - 必须满足的限制

#### 4.1 物理异步约束
```
Execution: LLM ⊥ RL (independent processes)

Update Protocol:
- RL: 每步更新 (t = 1, 2, 3, ...)
- LLM: 触发更新 (t = t_1, t_2, ..., t_k), where k << T
```

**实现要求**:
- LLM在独立线程/进程中运行
- RL训练不等待LLM响应
- 使用异步队列传递目标更新

**伪代码**:
```python
# RL Loop (主线程)
while training:
    g_current = goal_table.get_current()  # 非阻塞
    a = actor(s, g_current)
    s', r = env.step(a)
    buffer.store(s, a, r, g_current)
    
# LLM Loop (异步线程)
while training:
    if trigger.check():
        g_new = llm.generate(context)
        goal_table.update(g_new)  # 异步更新
```

#### 4.2 语义同步约束
```
∀t: g_t ∈ GoalTable, g_t = φ(Goal_semantic)

Synchronization: 
- LLM更新 → GoalTable更新 → RL读取
- 保证RL始终使用最新的有效目标
```

**一致性保证**:
- 原子更新操作（避免读写冲突）
- 版本控制机制（追踪目标变更）
- 平滑过渡策略（避免目标突变）

**GoalTable接口**:
```
GoalTable.update(g_new):
    g_embedded = encoder(g_new)
    table.insert(g_embedded, timestamp)
    
GoalTable.get(s_t):
    return table.query(s_t)  # 返回当前最相关目标
```

#### 4.3 价值屏蔽约束
```
Shield Condition: |TD_error| > θ_shield

Action:
if Shield_triggered:
    g_t ← g_fallback  (回退到安全目标)
    或
    π_t ← π_safe      (切换到安全策略)
```

**屏蔽策略**:
1. **Hard Shield**: 完全拒绝异常目标
   ```
   g_actual = g_LLM if |TD| < θ else g_previous
   ```

2. **Soft Shield**: 混合安全目标
   ```
   g_actual = λ(TD) · g_LLM + (1 - λ(TD)) · g_safe
   λ(TD) = exp(-|TD|/θ)
   ```

3. **Adaptive Shield**: 动态调整信任度
   ```
   trust_t = trust_{t-1} · decay + (1 - decay) · 𝟙[|TD| < θ]
   g_actual = trust_t · g_LLM + (1 - trust_t) · g_safe
   ```

**TD-error计算**:
```
TD_error = r_t + γV(s_{t+1}, g_t) - V(s_t, g_t)

Macro-TD (跨多步):
TD_macro = ∑_{k=0}^{K-1} γ^k r_{t+k} + γ^K V(s_{t+K}, g_t) - V(s_t, g_t)
```

---

## 完整优化问题形式化

```
maximize   J(π, φ, ψ) = E_{τ~π} [∑_{t=0}^∞ γ^t r_t]
  π,φ,ψ

subject to:
    (1) π(a|s,g): 目标条件策略
    (2) φ(g_text): 目标编码器
    (3) ψ(s,g): 语义感知价值函数
    
    (4) f_LLM ≤ f_max (LLM调用频率上限)
    (5) |TD_error| ≤ θ_shield (价值屏蔽阈值)
    (6) Alignment(LLM, RL) ≥ α_min (语义一致性下限)
    
    (7) LLM ⊥ RL (物理异步)
    (8) GoalTable同步更新 (语义同步)
    (9) ∀t: g_t ∈ GoalTable (目标有效性)
```

---

## 与传统RL的对比

| 维度 | 传统RL | PASS框架 |
|------|--------|----------|
| **输入** | 状态s | 状态s + 语义目标g |
| **策略** | π(a\|s) | π(a\|s,g) |
| **价值函数** | V(s) | V(s,g) |
| **目标来源** | 奖励函数隐式定义 | LLM显式生成 |
| **更新频率** | 每步更新 | RL每步，LLM触发式 |
| **语义理解** | 无 | 通过LLM引入 |
| **可解释性** | 低 | 高（目标可读） |

---

## 关键创新点

1. **异步解耦**: 打破LLM-RL的同步依赖，实现高效协作
2. **语义桥接**: 通过GoalTable实现自然语言到向量的无缝转换
3. **价值屏蔽**: 防止LLM幻觉导致的训练崩溃
4. **触发机制**: 智能决定LLM调用时机，平衡性能与成本

---

## 实际应用场景

- **多智能体协作**: 复杂任务分解与动态目标分配
- **长期规划**: LLM提供高层策略，RL执行底层控制
- **零样本泛化**: 通过语义目标快速适应新任务
- **人机协作**: 自然语言指令直接转化为执行目标
