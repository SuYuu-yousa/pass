# Critic模块：全局价值网络与双层目标屏蔽
# Critic Module: Global Value Network & Two-Stage Goal Shielding

## 1. 核心问题与动机

### 1.1 需求
LLM生成的目标需要被评估和过滤，防止不合理目标破坏训练。

### 1.2 关键问题
1. **如何判断目标是否"合理"？**
2. **基于什么信息做判断？**（局部观测 vs 全局状态）
3. **如何保证训练信号匹配？**（输入信息 ↔ 输出目标）

### 1.3 错误方案的致命缺陷

**方案X：Local Critic + 团队奖励训练**

$$
\begin{aligned}
\text{输入} &: (o_i, g_i) \quad \text{（agent i的局部观测和目标）} \\
\text{输出} &: V_{local}^i \in \mathbb{R} \\
\text{训练目标} &: V_{local}^i \approx R_{team} \quad \text{（团队总回报）}
\end{aligned}
$$

**矛盾**：
- 网络只看到局部信息 $(o_i, g_i)$
- 却要预测全局结果 $R_{team}$（依赖所有agent的状态和行为）
- 信息瓶颈 → 高方差 → 屏蔽决策随机

**类比**：让只看到厨房的厨师预测整个餐厅的营业额

---

## 2. 解决方案：双层屏蔽架构

### 2.1 核心思想

**分层决策**：将"目标是否合理"分解为两个子问题

| 层级 | 问题 | 信息需求 | 判断依据 |
|------|------|---------|---------|
| **第一层** | "能不能做？" | 局部观测 | 可行性 |
| **第二层** | "值不值得做？" | 全局状态 | 价值 |

### 2.2 架构流程

```
LLM生成新目标 g_i^new
         ↓
┌────────────────────────────────────────┐
│  第一层：可行性检查                     │
│  Feasibility Predictor                 │
│                                        │
│  输入: (o_i, h_i, g_i^new)            │
│  输出: P(g_i^new 可达 | o_i)          │
│  决策: P > θ_feas ?                   │
└────────────────────────────────────────┘
         ↓ Yes
┌────────────────────────────────────────┐
│  第二层：价值评估                       │
│  Counterfactual Value Estimator        │
│                                        │
│  输入: (s_{all}, \mathcal{G}_{all})   │
│  输出: ΔV = V(g_new) - V(g_old)       │
│  决策: ΔV > θ_value ?                 │
└────────────────────────────────────────┘
         ↓ Yes
    接受新目标
```

### 2.3 信息匹配原则

**定理（信息-输出匹配）**：

| 模块 | 输入信息 | 输出属性 | 匹配性 |
|------|---------|---------|--------|
| 可行性预测器 | 局部观测 $o_i$ | 局部属性（可达性） | ✓ |
| 价值估计器 | 全局状态 $s_{all}$ | 全局属性（团队价值） | ✓ |
| ~~Local Critic~~ | ~~局部观测 $o_i$~~ | ~~全局回报 $R_{team}$~~ | ✗ |

---

## 3. 第一层：目标可行性预测器

### 3.1 数学定义

**目标**：学习条件概率

$$P(\text{goal } g \text{ 在 } K \text{ 步内可达} \mid o_i, h_i)$$

**符号说明**：
- $o_i \in \mathbb{R}^{d_{obs}}$: agent i的局部观测
- $h_i \in \mathbb{R}^{d_{hidden}}$: agent i的隐状态（GRU输出）
- $g \in \{1, 2, \ldots, M\}$: 目标ID（离散）
- $K \in \mathbb{N}$: 可达性时间窗口（建议 K=10-20）

**"可达"定义**：
$$\text{Achievable}(g, t) = \begin{cases}
1, & \text{if goal } g \text{ 在时间步 } [t, t+K] \text{ 内完成} \\
0, & \text{otherwise}
\end{cases}$$

### 3.2 网络结构

$$
\begin{aligned}
\text{输入} &: o_i \in \mathbb{R}^{d_{obs}} \\
\text{编码} &: h_i = \text{GRU}(o_i) \in \mathbb{R}^{d_h} \\
\text{目标嵌入} &: e_g = \mathbf{E}_{goal}[g] \in \mathbb{R}^{d_g} \\
\text{拼接} &: x = [h_i \oplus e_g] \in \mathbb{R}^{d_h + d_g} \\
\text{分类} &: \text{logit} = \text{MLP}(x) \in \mathbb{R}^1 \\
\text{输出} &: P(g \text{ 可达}) = \sigma(\text{logit}) \in [0, 1]
\end{aligned}
$$

**维度示例**：
- $d_{obs} = 128$（观测维度）
- $d_h = 256$（隐状态维度）
- $d_g = 64$（目标嵌入维度）
- MLP: $[320 \to 128 \to 64 \to 1]$

### 3.3 训练数据生成

**自动标注算法**：

对于轨迹 $\tau = \{(o_t, g_t, \text{achieved}_t)\}_{t=0}^T$：

$$
\mathcal{D}_{feas} = \left\{ (o_t, g_t, y_t) \mid y_t = \max_{k \in [1, K]} \text{achieved}_{t+k}[g_t] \right\}
$$

**正负样本平衡**：
- 正样本：实际执行且完成的 $(o_t, g_t)$ 对
- 负样本：随机采样的 $(o_t, g_{random})$ 对（$g_{random} \neq g_t$）

### 3.4 训练目标

**二分类交叉熵**：

$$\mathcal{L}_{feas} = -\mathbb{E}_{(o,g,y) \sim \mathcal{D}_{feas}} \left[ y \log P(g|o) + (1-y) \log(1-P(g|o)) \right]$$

**评估指标**：
- 准确率：$\text{Acc} = \frac{\text{TP} + \text{TN}}{\text{Total}}$
- 精确率：$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$
- 召回率：$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$

### 3.5 屏蔽决策（第一层）

$$
\text{Pass}_1(g^{new}) = \begin{cases}
\text{True}, & \text{if } P(g^{new} | o_i) > \theta_{feas} \\
\text{False}, & \text{otherwise}
\end{cases}
$$

**阈值选择**：
- $\theta_{feas} = 0.5$：平衡精确率和召回率
- $\theta_{feas} = 0.7$：保守策略（高精确率）
- $\theta_{feas} = 0.3$：激进策略（高召回率）

---

## 4. 第二层：反事实价值评估器

### 4.1 核心思想

**问题**：切换agent i的目标从 $g_i^{old}$ 到 $g_i^{new}$，对团队价值的影响？

**方法**：反事实推理（Counterfactual Reasoning）

比较两个假设场景：
- **场景A**：所有agent保持当前目标 $\mathcal{G}^{old} = \{g_1, \ldots, g_i^{old}, \ldots, g_N\}$
- **场景B**：仅agent i切换目标 $\mathcal{G}^{new} = \{g_1, \ldots, g_i^{new}, \ldots, g_N\}$

### 4.2 数学定义

**价值差**：

$$\Delta V_i = V_{global}(s, \mathcal{G}^{new}) - V_{global}(s, \mathcal{G}^{old})$$

其中 $V_{global}$ 是已训练好的全局价值网络：

$$V_{global}(s, \mathcal{G}) = \mathbb{E}_{\pi}\left[\sum_{t=0}^{\infty} \gamma^t r_t^{team} \mid s_0=s, \mathcal{G}_0=\mathcal{G}\right]$$

**物理意义**：
- $\Delta V_i > 0$：切换目标提升团队价值 → 接受
- $\Delta V_i \approx 0$：切换目标影响中性 → 可接受
- $\Delta V_i < 0$：切换目标降低团队价值 → 拒绝

### 4.3 Global Critic架构

**输入**：
$$
\begin{aligned}
\text{观测} &: \{o_1, o_2, \ldots, o_N\} \\
\text{隐状态} &: \{h_1, h_2, \ldots, h_N\} \\
\text{目标} &: \mathcal{G} = \{g_1, g_2, \ldots, g_N\}
\end{aligned}
$$

**前向传播**：

$$
\begin{aligned}
\text{编码} &: h_i = \text{Encoder}_i(o_i), \quad \forall i \in [1, N] \\
\text{聚合} &: h_{joint} = \text{Transformer}([h_1, h_2, \ldots, h_N]) \\
\text{目标嵌入} &: e_{\mathcal{G}} = [\mathbf{E}[g_1] \oplus \mathbf{E}[g_2] \oplus \cdots \oplus \mathbf{E}[g_N]] \\
\text{拼接} &: x = [h_{joint} \oplus e_{\mathcal{G}}] \\
\text{价值} &: V_{global} = \text{MLP}_{value}(x) \in \mathbb{R}^1
\end{aligned}
$$

**关键特性**：
- **N个独立编码器**：每个agent有专属的观测编码器
- **Transformer聚合**：捕捉agent间的交互和依赖
- **全局信息**：输入包含所有agent的状态和目标

### 4.4 训练Global Critic

**标准TD学习**：

$$
\begin{aligned}
\text{目标值} &: y_t = r_t^{team} + \gamma V_{global}(s_{t+1}, \mathcal{G}_{t+1}) \\
\text{损失} &: \mathcal{L}_{critic} = \mathbb{E}\left[(V_{global}(s_t, \mathcal{G}_t) - y_t)^2\right]
\end{aligned}
$$

**注意**：Global Critic的训练与屏蔽机制解耦，使用正常的RL训练流程。

### 4.5 反事实估计过程

**输入**：
- 当前全局状态：$s = \{o_1, \ldots, o_N, h_1, \ldots, h_N\}$
- 当前目标配置：$\mathcal{G}^{old} = \{g_1, \ldots, g_N\}$
- 待评估的新目标：$g_i^{new}$（仅agent i）

**计算**：

$$
\begin{aligned}
\mathcal{G}^{new} &= \mathcal{G}^{old} \setminus \{g_i^{old}\} \cup \{g_i^{new}\} \\
V_{old} &= V_{global}(s, \mathcal{G}^{old}) \\
V_{new} &= V_{global}(s, \mathcal{G}^{new}) \\
\Delta V_i &= V_{new} - V_{old}
\end{aligned}
$$

**计算复杂度**：两次前向传播（毫秒级）

### 4.6 屏蔽决策（第二层）

$$
\text{Pass}_2(g^{new}) = \begin{cases}
\text{True}, & \text{if } \Delta V_i > \theta_{value} \\
\text{False}, & \text{otherwise}
\end{cases}
$$

**阈值选择**：
- $\theta_{value} = 0.0$：只接受提升价值的目标（保守）
- $\theta_{value} = -0.1$：允许小幅价值下降（平衡探索）
- $\theta_{value} = -0.2$：激进探索

---

## 5. 双层屏蔽集成

### 5.1 完整决策流程

**输入**：
- Agent i的局部观测：$o_i, h_i$
- 全局状态：$s_{all} = \{o_1, \ldots, o_N, h_1, \ldots, h_N\}$
- 当前目标：$g_i^{old}$
- LLM提议的新目标：$g_i^{new}$

**决策过程**：

$$
\text{Accept}(g_i^{new}) = \text{Pass}_1(g_i^{new}) \land \text{Pass}_2(g_i^{new})
$$

展开为：

$$
\text{Accept}(g_i^{new}) = \begin{cases}
\text{True}, & \text{if } P(g_i^{new}|o_i) > \theta_{feas} \text{ and } \Delta V_i > \theta_{value} \\
\text{False}, & \text{otherwise}
\end{cases}
$$

### 5.2 拒绝原因分类

| 拒绝阶段 | 原因 | 语义解释 |
|---------|------|---------|
| 第一层 | $P(g^{new}\|o_i) < \theta_{feas}$ | 目标在当前局部状态下不可行 |
| 第二层 | $\Delta V_i < \theta_{value}$ | 目标切换降低团队价值 |

**示例**：
- **第一层拒绝**："厨房里没有盘子，无法执行'Plate Food'"
- **第二层拒绝**："虽然可以'Get Tomato'，但队友已经在做，重复劳动降低效率"

### 5.3 屏蔽统计指标

**接受率**：

$$\text{Acceptance Rate} = \frac{\#\text{Accepted Goals}}{\#\text{LLM Proposed Goals}}$$

**拒绝分布**：

$$
\begin{aligned}
\text{Reject}_{feas} &= \frac{\#\text{Rejected by Layer 1}}{\#\text{Total Rejected}} \\
\text{Reject}_{value} &= \frac{\#\text{Rejected by Layer 2}}{\#\text{Total Rejected}}
\end{aligned}
$$

**理想分布**：
- 初期：$\text{Reject}_{feas}$ 高（LLM不了解环境）
- 后期：$\text{Reject}_{value}$ 高（LLM理解可行性，但优化协作）

---

## 6. 理论分析

### 6.1 信息匹配定理

**定理1（输入-输出一致性）**：

对于预测任务 $f: X \to Y$，如果 $Y$ 的信息熵 $H(Y|X) > \epsilon$，则存在不可消除的预测误差。

**应用到屏蔽问题**：

| 方案 | 输入 $X$ | 输出 $Y$ | $H(Y\|X)$ | 可学习性 |
|------|---------|---------|-----------|---------|
| Local Critic | $o_i$ | $R_{team}$ | 高（缺失其他agent信息） | ✗ |
| 可行性预测器 | $o_i$ | 可达性 | 低（局部信息足够） | ✓ |
| 价值估计器 | $s_{all}$ | $V_{team}$ | 低（全局信息完整） | ✓ |

### 6.2 屏蔽有效性定理

**定理2（双层屏蔽的保护性）**：

设 $g^{bad}$ 是不合理目标，则被拒绝的概率：

$$
\begin{aligned}
P(\text{reject } g^{bad}) &= P(\text{infeasible}) + P(\text{feasible}) \cdot P(\text{low value}) \\
&\geq P(\text{infeasible}) + (1 - P(\text{infeasible})) \cdot P(\Delta V < 0)
\end{aligned}
$$

**推论**：双层屏蔽提供两道防线，即使一层失效，另一层仍可保护。

### 6.3 与单层方案对比

| 维度 | Local Critic | 只用可行性 | 只用价值 | 双层屏蔽 |
|------|-------------|-----------|---------|---------|
| 理论一致性 | ✗ | ✓ | ✓ | ✓ |
| 训练稳定性 | ✗ | ✓ | ✓ | ✓ |
| 局部不可行检测 | △ | ✓ | ✗ | ✓ |
| 全局协作优化 | ✗ | ✗ | ✓ | ✓ |
| 计算开销 | 低 | 低 | 中 | 中 |
| 可解释性 | 低 | 高 | 中 | 高 |

---

## 7. 超参数与训练策略

### 7.1 关键超参数

| 参数 | 符号 | 建议值 | 作用 |
|------|------|--------|------|
| 可行性阈值 | $\theta_{feas}$ | 0.5 | 控制第一层通过率 |
| 价值阈值 | $\theta_{value}$ | -0.1 | 控制第二层通过率 |
| 可达时间窗口 | $K$ | 15 | 定义"可达"的步数 |
| 可行性学习率 | $\alpha_{feas}$ | 1e-3 | 可行性预测器训练 |
| Critic学习率 | $\alpha_{critic}$ | 5e-4 | Global Critic训练 |
| 更新频率 | $f_{update}$ | 5 episodes | 可行性预测器更新间隔 |

### 7.2 自适应阈值策略

**动态调整**：根据接受率调整阈值

$$
\theta_{feas}^{(t+1)} = \begin{cases}
\theta_{feas}^{(t)} - 0.05, & \text{if } \text{AccRate} < 0.3 \text{ (过于严格)} \\
\theta_{feas}^{(t)} + 0.05, & \text{if } \text{AccRate} > 0.7 \text{ (过于宽松)} \\
\theta_{feas}^{(t)}, & \text{otherwise}
\end{cases}
$$

**训练阶段策略**：

| 阶段 | Episode | $\theta_{feas}$ | $\theta_{value}$ | 目的 |
|------|---------|----------------|-----------------|------|
| 早期 | 0-500 | 0.3 | -0.2 | 鼓励探索 |
| 中期 | 500-2000 | 0.5 | -0.1 | 平衡探索与利用 |
| 后期 | 2000+ | 0.7 | 0.0 | 保证质量 |

### 7.3 训练流程

**主循环**：

```
For episode = 1 to N:
    1. 执行episode，收集轨迹 τ
    2. 训练Global Critic (标准TD学习)
    3. 训练Actor (PPO)
    4. 每5个episode:
        a. 从τ生成可行性标签
        b. 训练可行性预测器
    5. 检查LLM触发条件
    6. 如果触发:
        a. LLM生成新目标
        b. 双层屏蔽评估
        c. 更新GoalTable
```

---

## 8. 评估与消融实验

### 8.1 可行性预测器评估

**指标**：
- 分类准确率（在测试集上）
- 与人类标注的一致性
- 不同目标类型的精确率/召回率

**可视化**：
- 混淆矩阵
- ROC曲线
- 可行性分数分布

### 8.2 价值估计准确性

**验证方法**：

对于被接受的目标 $g^{new}$，比较：
- 预测价值差：$\Delta V_{pred} = V(g^{new}) - V(g^{old})$
- 实际价值差：$\Delta V_{true} = R_{actual}(g^{new}) - R_{actual}(g^{old})$

**指标**：
- 相关系数：$\rho(\Delta V_{pred}, \Delta V_{true})$
- 均方误差：$\text{MSE} = \mathbb{E}[(\Delta V_{pred} - \Delta V_{true})^2]$

### 8.3 消融实验设计

**对比方案**：

| 方案 | 第一层 | 第二层 | 说明 |
|------|--------|--------|------|
| Baseline | ✗ | ✗ | 接受所有LLM目标 |
| Feas-Only | ✓ | ✗ | 只用可行性检查 |
| Value-Only | ✗ | ✓ | 只用价值评估 |
| Two-Stage | ✓ | ✓ | 完整双层屏蔽 |
| Local-Critic | Local Critic | ✗ | 旧方案（对比） |

**评估指标**：
- 任务成功率
- 训练稳定性（奖励方差）
- 接受率与拒绝原因分布
- 训练效率（达到目标性能的episode数）

---

## 9. 常见问题

### Q1: 为什么不直接用Global Critic做屏蔽？

**A**: 可以，但会漏掉"局部不可行"的情况。

**示例**：
- Global Critic看到"队友有盘子"，认为"Plate Food"价值高
- 但agent自己附近没盘子，执行会失败
- 可行性预测器提供第一道防线

### Q2: 可行性预测器的准确率要求？

**A**: 建议 > 80%。

- 准确率过低：误拒绝合理目标，限制探索
- 准确率过高：可能过拟合，泛化能力差
- 80-90%是实践中的平衡点

### Q3: 反事实估计的计算开销？

**A**: 很小，只需两次Global Critic前向传播（毫秒级）。

相比LLM推理（秒级），可忽略不计。

### Q4: 如何处理连续目标空间？

**A**: 当前设计假设离散目标。对于连续目标：

- 可行性预测器：输出改为回归（预测可达时间）
- 价值估计器：无需修改（Global Critic支持连续输入）

### Q5: 双层屏蔽会不会过于保守？

**A**: 通过阈值调整控制：

- 初期：宽松阈值（$\theta_{feas}=0.3, \theta_{value}=-0.2$）
- 后期：严格阈值（$\theta_{feas}=0.7, \theta_{value}=0.0$）
- 自适应：根据接受率动态调整

### Q6: 能否用Ensemble提高鲁棒性？

**A**: 可以，训练多个可行性预测器：

$$P_{ensemble}(g|o) = \frac{1}{M} \sum_{m=1}^{M} P_m(g|o)$$

代价是计算量增加M倍。

### Q7: 如何解释屏蔽决策？

**A**: 双层架构天然可解释：

- 第一层拒绝："目标X在当前状态下不可行（P=0.2）"
- 第二层拒绝："目标X可行但降低团队价值（ΔV=-0.3）"
- 接受："目标X可行（P=0.8）且提升价值（ΔV=+0.5）"

### Q8: 与QMIX等方法的关系？

**A**: 互补而非替代：

- QMIX：解决信用分配问题（训练时）
- 双层屏蔽：解决目标筛选问题（LLM介入时）
- 可以结合：用QMIX训练Global Critic，用双层屏蔽过滤LLM目标

---

## 10. 实现检查清单

### 阶段1: 基础实现
- [ ] 实现Global Critic（Transformer聚合）
- [ ] 实现可行性预测器（GRU + MLP）
- [ ] 实现反事实价值估计器（复用Global Critic）
- [ ] 集成双层屏蔽逻辑

### 阶段2: 训练流程
- [ ] 实现可行性标签自动生成
- [ ] 实现可行性预测器训练循环
- [ ] 集成到主训练流程
- [ ] 添加自适应阈值机制

### 阶段3: 评估与调试
- [ ] 验证可行性预测器准确率（目标 > 80%）
- [ ] 验证反事实估计准确性（相关系数 > 0.7）
- [ ] 消融实验（单层 vs 双层）
- [ ] 可视化屏蔽统计

### 阶段4: 优化
- [ ] 超参数搜索（阈值、K、学习率）
- [ ] 添加Ensemble（可选）
- [ ] 性能profiling（确保开销 < 5%）
- [ ] 文档与代码注释

---

**文档版本**: v3.0  
**最后更新**: 2025-12-29  
**核心改进**: 理论自洽的双层屏蔽架构，解决信息匹配问题
