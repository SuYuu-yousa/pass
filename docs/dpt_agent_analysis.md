# DPT-Agent 分析及对 PASS 的启发

## DPT-Agent 核心架构

ACL 2025 工作，基于 Dual Process Theory（双过程理论）：
- **System 1（快思考）**：FSM 规则引擎，每步执行，零延迟。负责日常决策（按最紧急订单准备食材）
- **System 2（慢思考）**：LLM，周期性调用（每 25 步 urgent_response，每 75 步 reflection）。负责战略调整

### 关键设计

**1. 三层动作层级**

```
LLM (System 2)
  ↓ 输出: assigned_tasks = [("prepare", {"food": "Beef"}), "BeefBurger", ...]
FSM (System 1) / RuleAgent
  ↓ 输出: mid_action = ("prepare", {"food": "Beef", "plate": True})
MidPlanner → MidAgent → TextAgent
  ↓ 输出: primitive_action = 0~5 (上下左右交互等待)
Environment
```

LLM 不直接输出 primitive action，而是输出"任务列表"（assigned_tasks），由 FSM 解释执行。

**2. LLM 输出的是 code-as-policy**

LLM 返回的 assigned_tasks 包含 lambda 前置条件：
```python
[
    ("lambda json_state: json_state['objects'][('Beef', 'Well-cooked')] < 2",
     ("prepare", {"food": "Beef", "plate": False})),
    "BeefBurger",
    "LettuceBurger"
]
```

这不是简单的 goal 分配，而是带条件的行为策略。FSM 在每步检查条件是否满足，满足则执行对应动作。

**3. 两种 LLM 调用模式**

- **Urgent Response**（每 25 步）：基于最近 5 个事件的历史，输出紧急任务调整。快速响应突发情况（如火灾、订单即将超时）
- **Reflection**（每 75 步）：基于最近 15 个事件的历史，输出行为准则（behavior_guideline）和对人类玩家行为模式的推断。长期策略调整

**4. 环境差异**

DPT-Agent 使用的是 gym-cooking（不是我们的 gym_macro_overcooked）：
- 汉堡制作（Beef/Lettuce/Bread），不是沙拉
- 动态订单系统（订单有倒计时，超时扣分）
- 6 个 primitive action（上下左右交互等待），不是 14 个 macro action
- 有火灾机制（牛肉过熟会着火）
- 有中央柜台（pass_on 动作，agent 间传递物品）
- 1000 步 horizon（我们是 200 步）

---

## 对 PASS 的关键启发

### 启发 1：LLM 应该输出"条件策略"而非"静态 goal"

**DPT-Agent 的做法**：LLM 输出带前置条件的任务列表，FSM 在运行时动态检查条件。

**我们的问题**：SMC 输出的是静态 goal（FETCH_LETTUCE），一旦分配就不变（直到下次 SMC 触发）。这导致 goal 无法适应环境变化。

**启发**：把 SMC 的输出从"goal_ids"改为"条件化的 goal 策略"：
```python
# 当前
goal_ids = [4, 6]  # agent_0=FETCH_LETTUCE, agent_1=FETCH_TOMATO

# 改为
goal_policy = [
    {"condition": "lettuce_not_chopped", "goal": "FETCH_LETTUCE"},
    {"condition": "lettuce_chopped AND tomato_not_chopped", "goal": "FOCUS_CHOP"},
    {"condition": "all_chopped", "goal": "FOCUS_PLATE"},
]
```

这样 goal 会随环境状态自动切换，不需要频繁调用 SMC。

### 启发 2：System 1 / System 2 分离是正确的架构

**DPT-Agent 的做法**：System 1（FSM）处理每步决策，System 2（LLM）只在关键时刻介入。

**我们的问题**：当前 PASS 的 SMC 要么不调用（no-goal），要么每个 episode 开始 + 每 30 步调用一次。没有"紧急响应"机制。

**启发**：引入事件驱动的 SMC 触发：
- 正常情况：episode 开始时分配一次 goal，之后不变
- 异常情况（subtask 完成、agent 碰撞、长时间无进展）：触发 SMC 重新分配

这比固定周期触发更合理，也避免了 mock_llm 实验中"频繁 Refine 导致崩溃"的问题。

### 启发 3：MidPlanner 层是关键的缺失

**DPT-Agent 的架构**：LLM → FSM → MidPlanner → TextAgent → primitive action

**我们的架构**：SMC → goal one-hot → actor_net → macro action

DPT-Agent 有一个完整的 MidPlanner 层，负责把高层指令（"prepare Beef"）分解为一系列底层动作（去拿牛肉→放到锅上→等待→取出）。这个层是确定性的、可靠的。

我们缺少这个中间层。Goal one-hot 直接拼到 obs 里让 actor_net 自己学，但 actor_net 不知道 goal 的语义。

**启发**：这正是我们方案 B（意图共享）的理论支撑——不需要 MidPlanner 层，但需要让 goal 信息对 actor 有意义。DPT-Agent 的 MidPlanner 是硬编码的，我们的 actor_net 是学习的。关键区别是 DPT-Agent 的 MidPlanner 知道"prepare Beef"意味着什么，而我们的 actor_net 不知道"FETCH_LETTUCE"意味着什么。

### 启发 4：环境复杂度是展示优势的前提

**DPT-Agent 的环境**：
- 动态订单（有倒计时，需要优先级排序）
- 火灾机制（需要紧急响应）
- 1000 步 horizon（更长的规划视野）
- 多种汉堡类型（BeefBurger, LettuceBurger, BeefLettuceBurger）

**我们的环境**：
- 固定菜谱（每局只做一道菜）
- 无突发事件
- 200 步 horizon
- 单一任务

DPT-Agent 的环境天然需要动态协调和优先级调整，所以 LLM 的价值很明显。我们的环境太静态了。

**启发**：如果不能换环境，至少要增加动态性。比如：
- 随机菜谱（每局随机选一道菜，agent 需要根据 goal 信号知道做什么）
- 更大地图 + 部分可观测（obs_radius=1）
- 多步 horizon（增加到 500 步）

### 启发 5：DPT-Agent 不用 RL 训练

**最重要的区别**：DPT-Agent 是纯推理时（inference-time）的方法，不需要训练。LLM + FSM + MidPlanner 在每局游戏中实时决策。

我们的 PASS 是训练时（training-time）的方法，goal 信号在训练过程中影响策略学习。

这意味着两种方法的评估维度完全不同：
- DPT-Agent 评估的是"单局表现"（给定 LLM，一局能得多少分）
- PASS 评估的是"训练效率"（加了 goal 后，训练多快收敛到最优）

**启发**：我们的论文叙事应该强调"训练效率"而非"最终性能"。在简单场景下最终性能一样，但 PASS 应该收敛更快。在复杂场景下，PASS 应该能收敛而 baseline 不能。

---

## 综合建议

结合 DPT-Agent 的启发，对我们之前的三个方案做修正：

**方案 B（意图共享）仍然是最优先选择**，但需要加入以下改进：

1. **事件驱动触发**（来自启发 2）：SMC 不再固定周期触发，而是在 subtask 完成时触发。这避免了频繁 goal 切换导致的崩溃。

2. **去掉 Verify→Refine 循环**（来自启发 2）：warmup 期间只 Reason 一次就够了。Verify→Refine 是 mock_llm 崩溃的直接原因。

3. **增加环境动态性**（来自启发 4）：至少测试 obs_radius=1 和 9×9 地图。如果可能，测试随机菜谱。

4. **评估指标聚焦收敛速度**（来自启发 5）：不比最终分数（都会到上限），比"达到 90% 最优所需的 timesteps"。
