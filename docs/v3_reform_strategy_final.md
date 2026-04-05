# PASS v3 最终改造策略

## 一、关于 DPT 环境迁移的评估

### DPT 环境 vs 我们的环境

| 维度 | DPT (gym-cooking) | 我们 (gym_macro_overcooked) |
|---|---|---|
| 食物类型 | 汉堡（Beef/Lettuce/Bread） | 沙拉（Lettuce/Onion/Tomato） |
| Action Space | 6 个 primitive（上下左右交互等待） | 14 个 macro（get_tomato, chop, deliver...） |
| 订单系统 | 动态（随机生成，有倒计时，超时扣分） | 固定（每局一道菜） |
| 特殊机制 | 火灾（牛肉过熟着火）、中央柜台传递 | 无 |
| Horizon | 1000 步 | 200 步 |
| Agent 数量 | 2（LLM+人/LLM+rule） | 2-3 |
| Obs 类型 | dense/2d_flatten（全局可观测） | vector（部分可观测，obs_radius） |

### 迁移可行性评估

**结论：不建议迁移。**

原因：
1. **两个环境完全不同**。gym-cooking 是 PettingZoo 接口（AECEnv），我们的是 gym 接口。Action space、obs space、reward 结构全部不同。迁移 ACAC/IPPO/MAPPO/PASS 到 gym-cooking 相当于重写所有代码。
2. **DPT-Agent 没有 RL baseline**。它是纯 LLM 推理方法，没有训练过程。它的 baseline 是 ReAct、Reflexion 等其他 LLM agent 框架，不是 RL 算法。我们无法在 DPT 环境上直接对比 RL vs LLM。
3. **DPT 的 action space 是 primitive 的**（6 个动作），而我们的是 macro 的（14 个语义动作）。这是根本性的架构差异——DPT 需要 MidPlanner 把高层指令分解为 primitive action 序列，我们的 macro action 本身就是高层的。
4. **工作量巨大**。保守估计 2-3 周，且不确定能跑通。

**替代方案**：不迁移环境，而是借鉴 DPT 的设计思想（Agent 中间层、事件驱动触发、条件化策略）应用到我们的环境中。

---

## 二、关于意图共享是否需要大模型

你的直觉是对的。**意图共享本身不需要大模型。**

分析：

### 意图共享的信息来源

"意图"就是 goal 分配——agent_0 负责什么、agent_1 负责什么。这个信息的来源可以是：

1. **Rule-based**：基于 env_state 的启发式分配（当前已有）
2. **LLM**：大模型推理分配（当前已有 mock_llm）
3. **学习的**：一个小型网络从 global state 预测 goal 分配（新方案）

意图共享的核心价值是"让每个 agent 知道其他 agent 的 goal"，这跟 goal 是怎么生成的无关。即使 goal 是 rule_based 生成的，只要每个 agent 能看到所有 agent 的 goal，就已经提供了 obs 中原本没有的协调信息。

### 大模型在哪里有价值？

大模型的价值不在"生成 goal"（rule_based 就够了），而在：

1. **动态调整策略**（DPT 的 urgent_response）：当出现异常情况时，LLM 能做出 rule_based 无法处理的灵活决策
2. **生成条件化策略**（DPT 的 assigned_tasks with lambda）：LLM 能输出带前置条件的行为策略，比静态 goal 更灵活
3. **反思和改进**（DPT 的 reflection）：LLM 能从历史中总结经验，调整行为准则

但这些都是**推理时**的价值，不是**训练时**的。在训练时，LLM 调用太慢（每次几百毫秒），会严重拖慢训练速度。

### 结论

**第一阶段（训练时）**：意图共享用 rule_based 生成 goal，不需要大模型。重点验证"意图共享"这个机制本身的价值。

**第二阶段（推理时/部署时）**：引入 LLM Agent 中间层，做 ReAct 风格的动态策略调整。这是论文的创新点，但不影响训练过程。

---

## 三、对比 DPT，我们的创新点是什么

### DPT-Agent 的定位

DPT 是一个**纯 LLM 推理框架**，用于 Human-AI 协作场景。它的核心贡献是：
- Dual Process Theory 的应用（System 1 FSM + System 2 LLM）
- 实时协作（LLM 和人类同时操作）
- 不需要训练，即插即用

### DPT 的局限

1. **依赖 LLM 推理速度**：每 25 步调用一次 LLM，延迟 1-3 秒。在实时游戏中可以接受，但在大规模训练中不可行
2. **没有学习能力**：每局游戏都是从零开始推理，不能从历史经验中学习
3. **FSM 是硬编码的**：System 1 的规则是人工写的，不能适应新环境
4. **只支持 2 agent**：LLM + 人/rule，没有多 agent 扩展

### PASS 的差异化定位

PASS 是一个**LLM 增强的 MARL 训练框架**，核心创新点：

**1. LLM 引导的意图共享通信机制（训练时）**

- DPT：LLM 直接控制一个 agent 的行为
- PASS：LLM 生成 goal 分配作为 agent 间的通信协议，RL 策略在此基础上学习协调

这是一个本质区别——DPT 的 LLM 是"执行者"，PASS 的 LLM 是"协调者"。PASS 的 RL agent 有自主学习能力，LLM 只提供协调信号。

**2. Agent 中间层的 ReAct 推理（推理时）**

在训练好的策略基础上，部署时引入 LLM Agent 层做动态策略调整：
- 训练时：rule_based goal + 意图共享 → RL 学习基础协调策略
- 部署时：LLM ReAct → 动态调整 goal 分配 → 应对训练时未见过的情况

这比 DPT 的"每次都从零推理"更高效——基础策略已经通过 RL 学好了，LLM 只需要在关键时刻做微调。

**3. Value Shielding 安全机制**

DPT 没有任何安全检查——LLM 输出什么就执行什么。PASS 的 VS Monitor 用 Critic V-value 评估 goal 分配的质量，拒绝明显不合理的分配。

**4. 可扩展到 3+ agent**

DPT 只支持 2 agent（LLM+人）。PASS 的意图共享机制天然支持多 agent——每个 agent 看到所有 agent 的 goal。

### 论文叙事建议

```
标题方向：LLM-Guided Intent Sharing for Multi-Agent Reinforcement Learning

核心论点：
1. 纯 RL 在复杂协调任务中收敛慢（实验证明）
2. 直接用 LLM 控制 agent 不可扩展（DPT 的局限）
3. PASS 的方案：LLM 生成协调信号（goal），通过意图共享机制
   注入 RL 训练，兼顾学习能力和协调效率
4. 部署时可选加入 ReAct Agent 层做动态调整

对比：
- vs IPPO/MAPPO：PASS 在复杂场景下收敛更快（意图共享的价值）
- vs DPT-Agent：PASS 有学习能力，不依赖实时 LLM 推理
- vs M3HF：PASS 的 goal 信号是结构化的（意图共享），不是 reward shaping
```

---

## 四、最终实验计划

### 第一阶段：意图共享基础验证（1-2 天）

核心改动：obs 拼接所有 agent 的 goal，去掉 reward shaping

| 编号 | 场景 | 方法 | 目的 |
|---|---|---|---|
| E1 | 7×7, 3a, obs_r=2, task6 | PASS v3 no-goal | 确认不受损 |
| E2 | 7×7, 3a, obs_r=2, task6 | PASS v3 rule_based | 对比 v2 |
| E3 | 7×7, 3a, obs_r=1, task6 | MAPPO | 部分可观测 baseline |
| E4 | 7×7, 3a, obs_r=1, task6 | IPPO | 部分可观测 baseline |
| E5 | 7×7, 3a, obs_r=1, task6 | PASS v3 rule_based | **预期优势场景** |
| E6 | 9×9, 3a, obs_r=2, task6 | MAPPO | 大地图 baseline |
| E7 | 9×9, 3a, obs_r=2, task6 | PASS v3 rule_based | 大地图验证 |

### 第二阶段：Agent 中间层（3-5 天）

在第一阶段基础上加 Action Bias Agent：

| 编号 | 场景 | 方法 | 目的 |
|---|---|---|---|
| E8 | 7×7, 3a, obs_r=1, task6 | PASS v3 + action_bias | Agent 层价值 |
| E9 | 9×9, 3a, obs_r=2, task6 | PASS v3 + action_bias | 大地图验证 |

### 第三阶段：ReAct Agent Layer（5-7 天）

把 Agent 层换成 mock ReAct 推理：

| 编号 | 场景 | 方法 | 目的 |
|---|---|---|---|
| E10 | 7×7, 3a, obs_r=1, task6 | PASS v3 + ReAct mock | ReAct 价值 |
| E11 | 9×9, 3a, obs_r=2, task6 | PASS v3 + ReAct mock | 大地图 ReAct |

### 评估指标

1. **收敛速度**：达到 90% 最优 eval return 所需的 timesteps
2. **稳定性**：最后 10 次 eval 的标准差
3. **崩溃率**：eval return 从峰值下降超过 50% 的次数
4. **最终性能**：best eval return（在简单场景下预期持平，复杂场景下预期有差异）

---

## 五、重要文档索引

| 文档 | 作用 | 阶段 |
|---|---|---|
| Pass/v3_reform_strategy_final.md（本文档） | 最终策略，实验计划 | 全程 |
| Pass/goal_reform_proposals.md | 三个技术方案的详细评估 | 第一阶段参考 |
| Pass/dpt_agent_analysis.md | DPT-Agent 架构分析 | 第二三阶段参考 |
| pass/ (git tag v2.0-mockllm) | v2 完整代码基础 | 改造起点 |
