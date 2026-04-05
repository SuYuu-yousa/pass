# PASS v3 改造策略文档

## 一、问题总结

### 已确认的根因

1. **Goal 与 Action 语义重叠**：Overcooked macro action（get_lettuce, chop, deliver）和 GoalSpace（FETCH_LETTUCE, FOCUS_CHOP, FOCUS_DELIVER）是同一层级的语义，goal one-hot 是冗余信号
2. **reward_fn 与 goal 无关**：所有策略的 reward_fn 都是 `0.02 if action!=0 else -0.01`，不区分 goal 类型，agent 无法通过 reward 学到 goal→行为的映射
3. **reward shaping 量级过小**：lambda_llm=0.1 × reward=0.02 = 0.002，相比 env reward（+200/-0.1）可忽略
4. **Verify→Refine 导致 goal 频繁切换**：mock_llm 的 avg_iterations=3.0 导致 obs 分布不稳定 + GAE 截断过频，直接引发策略崩溃
5. **环境太简单**：固定菜谱、200步、2-3 agent，纯 RL 就能收敛到最优，goal 引导没有价值空间
6. **缺少中间 Agent 层**：DPT-Agent 有 LLM→FSM→MidPlanner→TextAgent 四层架构，我们只有 SMC→goal_onehot→actor_net 两层，缺少语义解释层

### 环境约束

- 最大 3 agent（4 个报 IndexError）
- 地图支持 7×7 和 9×9（11×11 报错）
- Map A/B/C 三种布局
- obs_radius=1 时 29/32 维为 0（几乎全盲）
- obs_radius=2 时 22-28/32 维为 0（部分可观测）
- obs_radius=0 时 13/32 维为 0（全局可观测）

---

## 二、改造方向：引入 Agent 中间层

### 核心思路

在 SMC（LLM/rule_based）和 RL actor 之间加一层 Agent 推理层，类似 ReAct/CoT：

```
当前架构：
  SMC → goal_ids → [obs + goal_onehot] → actor_net → macro_action

改造后：
  SMC → goal_ids
    ↓
  Agent Layer (ReAct/CoT)：
    Thought: 分析当前状态 + goal + 其他 agent 的 goal
    Action: 生成 action_bias / action_mask / subtask_plan
    Observation: 执行结果反馈
    ↓
  [obs + goal_onehot + agent_output] → actor_net → macro_action
```

### Agent Layer 的三种实现方案

#### 方案 1：Action Bias Agent（最小改动）

Agent Layer 根据 goal 生成 action logits bias，直接加到 actor_net 的输出上：

```python
# Agent Layer 输出
action_bias = agent_layer(goal_id, env_state)
# 例如 goal=FETCH_LETTUCE → bias[2]=+2.0 (get_lettuce), bias[0]=-1.0 (stay)

# Actor 输出
logits = actor_net(obs_with_goal)
final_logits = logits + lambda_agent * action_bias
action = Categorical(final_logits).sample()
```

lambda_agent 随训练衰减（初期 agent 引导强，后期 actor 自主）。

Agent Layer 本身可以是：
- rule_based：硬编码 goal→action 映射（确定性，零开销）
- LLM-based：ReAct 风格推理（灵活但慢）
- 学习的：小型 MLP 从 (goal, env_state) 预测 bias（可训练）

#### 方案 2：Subtask Sequence Agent（中等改动）

Agent Layer 把 goal 分解为有序的 subtask 序列，obs 中编码当前 subtask：

```python
# SMC 分配 goal
goal = FETCH_LETTUCE

# Agent Layer 分解为 subtask 序列
subtasks = agent_layer.decompose(goal, env_state)
# → ["go_to_lettuce", "pick_up", "go_to_knife", "put_down"]

# obs 中编码当前 subtask
obs = [env_obs(32), current_subtask_onehot(14), progress(1)]
# 14 = macro action 数量，subtask 直接对应 macro action
```

subtask 完成检测在 worker 里做（基于 env_state 变化）。

#### 方案 3：Communication + ReAct Agent（最大改动，最有论文价值）

结合方案 B（意图共享）+ ReAct 推理链：

```python
# 每个 agent 的 obs 包含所有 agent 的 goal（意图共享）
obs_i = [env_obs(32), goal_0(10), goal_1(10), goal_2(10)]

# Agent Layer 做 ReAct 推理（可以是 rule_based 或 LLM）
thought = "agent_0 在拿生菜，agent_1 在拿番茄，我应该去切菜台等着切"
action_suggestion = FOCUS_CHOP  # 不是强制的，是建议

# 把 thought 编码为额外的 obs 维度（或 action bias）
obs_i_final = [obs_i, thought_embedding(16)]
```

---

## 三、推荐实验策略

### 第一阶段：基础修复（1-2 天）

**目标**：消除当前 goal 模式的负效果，建立正确的 baseline

改动：
1. obs 改为意图共享：每个 agent 看到所有 agent 的 goal
2. 去掉 reward_fn 和 lambda_llm（消除崩溃源）
3. 去掉 pseudo-termination GAE（简化 learner）
4. SMC 触发改为事件驱动（episode 开始 + subtask 完成时）

验证实验：

| 编号 | 场景 | 方法 | 目的 |
|---|---|---|---|
| E1 | 7×7, 3a, obs_r=2 | PASS v3 no-goal | 确认不受损 |
| E2 | 7×7, 3a, obs_r=2 | PASS v3 rule_based | 对比 v2 rule_based |
| E3 | 7×7, 3a, obs_r=1 | MAPPO | 部分可观测 baseline |
| E4 | 7×7, 3a, obs_r=1 | PASS v3 rule_based | 预期优势场景 |
| E5 | 9×9, 3a, obs_r=2 | MAPPO | 大地图 baseline |
| E6 | 9×9, 3a, obs_r=2 | PASS v3 rule_based | 大地图验证 |

### 第二阶段：Agent 中间层（3-5 天）

**目标**：验证 Agent Layer 的价值

在第一阶段的基础上，加入方案 1（Action Bias Agent）：
- rule_based 版本：goal→action 硬编码映射，零开销
- 验证 action bias 是否加速收敛

| 编号 | 场景 | 方法 | 目的 |
|---|---|---|---|
| E7 | 7×7, 3a, obs_r=1 | PASS v3 + action_bias | Agent Layer 价值验证 |
| E8 | 9×9, 3a, obs_r=2 | PASS v3 + action_bias | 大地图验证 |

### 第三阶段：LLM Agent Layer（5-7 天）

**目标**：验证 LLM ReAct 推理的价值

把 Agent Layer 从 rule_based 换成 mock_llm（模拟 ReAct 推理）：
- Thought: 分析状态 + goal 分配
- Action: 输出 action_bias 或 subtask_plan
- Observation: 执行结果

| 编号 | 场景 | 方法 | 目的 |
|---|---|---|---|
| E9 | 7×7, 3a, obs_r=1 | PASS v3 + ReAct mock | ReAct 价值验证 |
| E10 | 9×9, 3a, obs_r=2 | PASS v3 + ReAct mock | 大地图 ReAct |

### 评估指标

- **收敛速度**：达到 90% 最优 eval return 所需的 timesteps（不比最终分数）
- **稳定性**：最后 10 次 eval 的标准差（越小越稳定）
- **崩溃率**：eval return 从峰值下降超过 50% 的次数

---

## 四、重要参考文档

| 文档 | 位置 | 内容 | 重要性 |
|---|---|---|---|
| 方案评估 | Pass/goal_reform_proposals.md | 三个改造方案的详细分析 | ★★★★★ |
| DPT-Agent 分析 | Pass/dpt_agent_analysis.md | DPT-Agent 架构分析和启发 | ★★★★☆ |
| 本文档 | Pass/v3_reform_strategy.md | 最终实验策略 | ★★★★★ |
| 当前代码 | pass/ (git tag v2.0-mockllm) | v2 完整代码，改造基础 | ★★★★★ |
| 环境源码 | pass/env/overcooked_env/overcooked_MA_V1.py | 理解 obs/action/reward 结构 | ★★★★☆ |
| SMC 核心 | pass/pass_marl/smc/smc.py | 改造的主要目标文件 | ★★★★☆ |
| EnvsRunner | pass/pass_marl/cores/pass/envs_runner.py | obs 拼接和 reward 融合逻辑 | ★★★★☆ |
| DPT mid_planner | DPT-Agent/agents/mid_planner.py | 参考其子任务分解设计 | ★★★☆☆ |
| DPT comm_infer | DPT-Agent/agents/comm_infer_llm_agent.py | 参考其 System1/2 切换 | ★★★☆☆ |

---

## 五、最终架构：LLM CoT 直接输出 Subtask + 意图共享

### 架构总览

```
LLM（CoT 结构化推理，一次调用）
  阶段1-分析：状态感知 + 瓶颈识别 + 冲突检测
  阶段2-分配：输出每个 agent 的 subtask 序列
  阶段2-自检：重复分配？遗漏瓶颈？→ 当场修正
  ↓
  输出：{agent_0: [2,6,9], agent_1: [1,7,9], agent_2: [4,8]}
  ↓
意图共享：每个 agent 的 obs 包含所有 agent 的当前 subtask
  ↓
RL Actor：根据 obs + subtask_hint 选择 macro action
```

**与 v2 的关键区别：**
- v2：LLM 输出抽象 goal → 需要翻译层 → 多轮 Verify/Refine → 崩溃
- v3：LLM 一次 CoT 直接输出 subtask 序列 → 内部自检 → 稳定

### LLM CoT Prompt 结构

```
你是一个多 agent 协作厨房的任务规划器。

## 当前状态
{state_text}  ← StateTextualizer 生成

## 阶段 1：分析（必须输出）

### 1.1 Agent 状态
逐个分析每个 agent 的位置、持有物、当前是否空闲、离各资源的距离。

### 1.2 流水线进度
分析任务完成进度：哪些食材已取、已切、已装盘？哪个环节是当前瓶颈？

### 1.3 协调冲突检测
检查是否有多个 agent 在争抢同一资源（同一个切菜台、同一种食材）。

## 阶段 2：分配 + 自检

### 2.1 Subtask 分配
为每个 agent 输出 subtask 序列（macro action ID 列表）：
```json
{
  "agent_0": [2, 6, 9],
  "agent_1": [1, 7, 9],
  "agent_2": [4, 8]
}
```

### 2.2 自检
- [ ] 是否有两个 agent 被分配了相同的 subtask 序列？
- [ ] 是否所有瓶颈环节都有 agent 负责？
- [ ] 是否有 agent 被分配了当前不可执行的 subtask？
如果任一项不通过，在下方修正后重新输出。

### 2.3 最终输出（如有修正则输出修正版）
```json
{ ... }
```
```

### 两种触发模式

**模式 1：Episode 开始时（常规分配）**

每个 episode 开始时调用一次 LLM CoT，做完整的分析 + 分配。
这是主要的调用时机，确保每局游戏开始时有合理的分工。

**模式 2：卡点检测时（动态重分配）**

训练过程中，如果检测到以下异常，触发 LLM 重新分析：
- 某 agent 连续 N 步（如 30 步）没有完成任何 subtask
- 某 agent 的 subtask 序列已全部完成但任务未结束
- 环境状态发生重大变化（如某食材被其他 agent 拿走了）

卡点模式的 prompt 额外包含：
```
## 卡点信息
Agent {id} 在执行 subtask {name} 时卡住了，已持续 {n} 步无进展。
可能原因：路径被阻挡 / 资源被占用 / subtask 前置条件未满足

请重新分析并调整分配。
```

### 为什么这个方案合理

**1. LLM 的能力匹配**

LLM 擅长的是：理解自然语言描述的状态 → 结构化推理 → 输出结构化结果。
CoT 的阶段 1（分析）正好利用了 LLM 的推理能力。
直接输出 subtask 列表（macro action ID）是一个简单的结构化输出任务，LLM 完全胜任。

**2. 一次调用解决所有问题**

v2 的 Reason + Verify + Refine 需要 3 次 LLM 调用 + 2 次 Critic 评估。
v3 的 CoT 只需要 1 次 LLM 调用，内部完成分析 + 分配 + 自检 + 修正。
减少调用次数 → 减少延迟 → 减少 goal 切换 → 消除崩溃风险。

**3. 自检替代 Critic Verify**

v2 用 Critic V-value 做 Verify，但训练早期 Critic 不准确，导致误判。
v3 的自检是 LLM 自己做的逻辑检查（重复分配、遗漏瓶颈），不依赖 Critic。
这在训练早期更可靠——LLM 的逻辑检查能力不受 Critic 训练状态影响。

**4. 卡点模式避免了固定周期触发的问题**

v2 每 30 步固定触发 SMC → 频繁切换 goal → 崩溃。
v3 只在检测到卡点时触发 → 正常情况下 subtask 序列不变 → 稳定。

### 训练时的 mock 实现

训练时不调用真正的 LLM（太慢），用 rule_based mock 模拟 CoT 输出：

```python
class MockCoTPlanner:
    """模拟 LLM CoT 输出，用于训练。"""
    
    def plan(self, env_state, task_name, n_agent):
        # 阶段 1：分析（rule_based 版本）
        ingredients = self._parse_ingredients(task_name)
        agent_states = self._analyze_agents(env_state)
        bottleneck = self._find_bottleneck(env_state, ingredients)
        
        # 阶段 2：分配
        plans = self._assign_subtasks(ingredients, agent_states, n_agent)
        
        # 阶段 2：自检
        plans = self._self_check(plans, n_agent)
        
        return plans
```

训练时用 MockCoTPlanner（确定性、零开销），部署/评估时可切换为真正的 LLM CoT。
消融实验对比 MockCoT vs LLM CoT，证明 LLM 在复杂场景下更好。

### obs 编码

```python
# 每个 agent 的 obs:
#   env_obs(32)
#   + my_subtask_hint(14)                    # 我当前该做什么 macro action
#   + teammate_0_subtask_hint(14)            # 队友 0 当前在做什么
#   + teammate_1_subtask_hint(14)            # 队友 1 当前在做什么（3-agent）
#   + my_progress(1)                         # 我在序列的第几步
#
# 2-agent: 32 + 14*2 + 1 = 61 维
# 3-agent: 32 + 14*3 + 1 = 75 维
```

### 论文创新点（最终版）

```
1. 三层架构弥合 LLM 推理与 RL 执行的语义鸿沟
   - LLM CoT 直接输出 subtask 序列（不是抽象 goal）
   - subtask 直接对应 macro action，actor 能直接理解
   
2. 结构化 CoT 推理保证分配质量
   - 强制分析→分配→自检的推理链
   - 一次调用完成，避免多轮 Verify/Refine 的不稳定性
   
3. 意图共享通信机制
   - 每个 agent 看到所有 agent 的当前 subtask
   - 提供了 obs 中原本没有的协调信息
   
4. 事件驱动的动态重分配
   - 正常情况不干预（subtask 序列稳定执行）
   - 卡点时 LLM 分析原因并重新分配
   
vs DPT-Agent：PASS 有 RL 学习能力，不依赖实时 LLM 推理
vs M3HF：PASS 的 LLM 输出是结构化 subtask（不是 reward function）
vs CommNet/TarMAC：PASS 的通信内容由 LLM 生成（不是端到端学习）
```

---

## 六、更新后的实验计划

### 第一阶段：Subtask Sequence + 意图共享（2-3 天）

核心改动：
- SubtaskPlanner（rule_based 版本）
- obs 编码：env_obs + all_agent_subtask_hints + progress
- 去掉 reward_fn、lambda_llm、pseudo-termination GAE
- subtask 推进逻辑（mac_done 时推进到下一个 subtask）

| 编号 | 场景 | 方法 | 目的 |
|---|---|---|---|
| E1 | 7×7, 3a, obs_r=2, task6 | MAPPO | baseline |
| E2 | 7×7, 3a, obs_r=2, task6 | PASS v3 no-subtask | 确认不受损 |
| E3 | 7×7, 3a, obs_r=2, task6 | PASS v3 subtask (self only) | 只有自己的 subtask |
| E4 | 7×7, 3a, obs_r=2, task6 | PASS v3 subtask (all agents) | 意图共享 |
| E5 | 7×7, 3a, obs_r=1, task6 | MAPPO | 部分可观测 baseline |
| E6 | 7×7, 3a, obs_r=1, task6 | PASS v3 subtask (all agents) | **预期优势场景** |
| E7 | 9×9, 3a, obs_r=2, task6 | MAPPO | 大地图 baseline |
| E8 | 9×9, 3a, obs_r=2, task6 | PASS v3 subtask (all agents) | 大地图验证 |

### 第二阶段：LLM Subtask Planner（3-5 天）

把 SubtaskPlanner 从 rule_based 换成 mock_llm（模拟 LLM 推理）：

| 编号 | 场景 | 方法 | 目的 |
|---|---|---|---|
| E9 | 7×7, 3a, obs_r=1, task6 | PASS v3 + LLM planner | LLM 价值验证 |
| E10 | 7×7, 3a, obs_r=1, random_task | PASS v3 rule_based | rule_based 在随机任务下 |
| E11 | 7×7, 3a, obs_r=1, random_task | PASS v3 + LLM planner | LLM 在随机任务下 |

### 第三阶段：ReAct 动态调整（5-7 天）

加入 ReAct 风格的动态 replan：

| 编号 | 场景 | 方法 | 目的 |
|---|---|---|---|
| E12 | 7×7, 3a, obs_r=1, task6 | PASS v3 + ReAct replan | 动态调整价值 |
| E13 | 9×9, 3a, obs_r=1, task6 | PASS v3 + ReAct replan | 最难场景 |

---

## 七、改动文件清单（第一阶段）

```
文件                                    改动内容
──────────────────────────────────────────────────────────────
pass/pass_marl/smc/subtask_planner.py   新增：SubtaskPlanner 类（rule_based 版本）
                                        为每种 task 生成 agent subtask 序列
pass/pass_marl/cores/pass/envs_runner.py  obs 编码改为 subtask_hint + progress
                                          去掉 reward_fn 融合逻辑
                                          加入 subtask 推进逻辑（mac_done 时推进）
                                          意图共享：拼接所有 agent 的 subtask_hint
pass/pass_marl/cores/pass/learner.py      去掉 pseudo-termination GAE
                                          去掉 goal_switch_mask
pass/pass_marl/cores/pass/memory.py       obs_size 计算调整
pass/pass_marl/cores/pass/controller.py   PASSMAC obs_size 调整
pass/pass_marl/algs/pass_acac.py          去掉 lambda_llm 衰减
                                          obs_size 计算调整
                                          SubtaskPlanner 初始化
pass/pass_marl/smc/smc.py                 去掉 reward_fn 生成
                                          去掉 lambda_llm 机制
                                          集成 SubtaskPlanner
pass/scripts/params/*.json                新增 obs_radius=1 配置
                                          新增 9×9 地图配置
baselines/ippo/train_ippo.py              新增 obs_radius 参数支持
baselines/mappo/train_mappo.py            新增 obs_radius 参数支持
```

---

## 八、严格自评：风险、漏洞与诚实预期

### 8.1 subtask_hint 会不会和 v2 的 goal one-hot 一样成为干扰？

**v2 goal one-hot 干扰的根因（逐条对照）：**

| v2 干扰原因 | v3 subtask_hint 是否存在同样问题 |
|---|---|
| goal 语义 actor 学不到（FETCH_LETTUCE → ？） | **不存在**。subtask_hint[2]=1 → action 2，映射是直接的 |
| reward_fn 不区分 goal → 无法通过 reward 学到 goal 含义 | **不存在**。v3 去掉了 reward shaping，不改变 reward 结构 |
| lambda_llm 衰减导致 reward 信号消失但 obs 噪声还在 | **不存在**。v3 没有 lambda_llm |
| Verify→Refine 频繁切换 goal → obs 分布不稳定 | **不存在**。一次 CoT 调用，subtask 序列在 episode 内稳定 |

**v3 可能的新干扰：**

obs 维度从 32 增加到 75（3-agent），增加了 134%。即使 subtask_hint 是有用的信息，网络也需要更多样本来学习利用它。

**在简单场景下的预期：**
- 最好情况：subtask_hint 提供正确先验，收敛加速 10-30%
- 中间情况：actor 学会部分利用 hint，收敛速度持平
- 最坏情况：obs 维度增加导致收敛略慢 5-15%，但**不会崩溃**

**为什么不会崩溃（和 v2 的本质区别）：**

v2 崩溃的直接原因是 reward 被污染（lambda_llm * reward_fn 改变了 reward 结构）+ goal 频繁切换（obs 分布不稳定）。v3 不改变 reward，subtask 序列在 episode 内稳定。即使 subtask_hint 完全没用，actor 也只是多了一些需要忽略的 obs 维度，不会导致策略崩溃。

**缓解方案：**
- 用 4 维 learned embedding 替代 14 维 one-hot，减少 obs 膨胀（32+4*3+1=45 维 vs 75 维）
- 消融实验 E2（no-subtask）vs E4（subtask）直接验证

### 8.2 增加 obs 维度是否合理？为什么之前的工作不加？

**为什么 IPPO/MAPPO/ACAC 不加额外 obs 维度：**

它们是纯 RL 方法，没有外部信息源。obs 就是环境给的 32 维。

**为什么 CommNet/TarMAC 等通信方法加了但方式不同：**

它们在 agent 之间传递学习到的 hidden state 向量，不是外部注入的结构化信息。通信内容是端到端学习的，可能有用也可能无用。

**PASS v3 加 subtask_hint 的本质：**

是"外部注入的结构化通信"——通信内容由 LLM/rule_based 生成，有明确语义（"我在做 get_lettuce"）。这和 CommNet 的"学习通信"是两种不同的范式。

**合理性论证：**

在部分可观测环境（obs_radius=1）下，agent 看不到其他 agent 的位置（29/32 维为 0）。此时 subtask_hint 提供的"队友在做什么"是 obs 中唯一的协调信息来源。这是增加 obs 维度的核心理由。

在全局可观测环境（obs_radius=2, 7×7 地图）下，agent 已经能看到大部分信息，subtask_hint 的边际价值较小。这也是为什么我们需要在 obs_radius=1 的场景下做实验——那里才是 subtask_hint 的价值空间。

### 8.3 是不是应该让 LLM 代替意图共享？

**你的质疑：** LLM 在 CoT 分析阶段已经考虑了全局协调，输出的 subtask 序列本身就是协调好的。那还需要意图共享吗？

**分析：**

LLM 只在 episode 开始和卡点时调用。在两次调用之间（可能几十到几百步），环境状态在变化：
- Agent 0 可能已经完成了 get_lettuce，进入了 chop 阶段
- Agent 1 不知道 Agent 0 的进度（obs 里没有这个信息）
- 如果 Agent 1 的 subtask 依赖 Agent 0 的进度（比如"等 Agent 0 切完再装盘"），它无法判断时机

意图共享解决的是"两次 LLM 调用之间的实时微观协调"。

**但如果 LLM 的分配已经足够好（每个 agent 的 subtask 序列互不依赖），意图共享的边际价值就很小。**

**结论：意图共享是可选增强，不是核心创新。** 实验设计中 E3（self only）vs E4（all agents）的消融会给出答案。如果效果一样，论文可以不强调意图共享；如果 E4 更好，意图共享就是一个额外贡献。

### 8.4 论文创新点逻辑是否顺畅？

**当前逻辑链条：**

```
观察：纯 RL 在复杂 MARL 协调任务中收敛慢
  ↓
想法：引入 LLM 做高层协调指导
  ↓
v2 尝试：LLM 输出抽象 goal → 失败（语义鸿沟 + reward 污染 + 频繁切换）
  ↓
v3 改进：LLM CoT 直接输出 subtask 序列（macro action ID）
  - 消除语义鸿沟：subtask 直接对应 action
  - 消除 reward 污染：不做 reward shaping
  - 消除频繁切换：一次 CoT + 事件驱动触发
  ↓
额外增强：意图共享（每个 agent 看到所有 agent 的 subtask）
```

**有没有绕圈子？**

有一个潜在的绕圈：如果 subtask_hint 直接告诉 actor "选 action 2"，那为什么不直接让 LLM 控制 agent（像 DPT 那样）？

**回答：因为 LLM 太慢，不能每步调用。** LLM 输出的是一个 plan（subtask 序列），RL actor 负责逐步执行。RL 的价值在于：
- 处理 LLM plan 和实际执行之间的偏差（路被挡了、碰撞了）
- 学习何时遵循 hint、何时偏离（RL 的灵活性）
- 训练后不需要 LLM 也能执行（rule_based mock 就够）

这个逻辑是通的，但需要在论文里明确说清楚。

**LLM 的引入是否完全必要？**

在固定菜谱实验中：rule_based 的 subtask 分配就够了，LLM 和 rule_based 效果持平。

**LLM 的必要性必须通过以下至少一个实验证明：**
- 随机菜谱：每局随机选一道菜，rule_based 需要为每种菜谱写规则，LLM 可以零样本推理
- 卡点恢复：人为制造卡点（比如某 agent 初始位置不利），LLM 能分析卡点原因并重分配
- 如果这两个实验都做不了或效果不明显，LLM 的必要性就不够强

### 8.5 诚实的风险评估

| 风险 | 概率 | 影响 | 缓解 |
|---|---|---|---|
| 简单场景下 subtask 略慢于 no-goal | 40% | 低（差距在 10% 以内） | 用 embedding 减少 obs 膨胀 |
| 复杂场景下 subtask 没有显著优势 | 25% | 高（论文核心论点不成立） | 确保 obs_radius=1 场景足够难 |
| 意图共享没有额外价值 | 50% | 中（去掉这个贡献点即可） | 消融实验 E3 vs E4 |
| LLM 在固定菜谱下和 rule_based 持平 | 80% | 中（需要动态场景实验） | 加随机菜谱实验 |
| LLM CoT 输出格式不稳定 | 30% | 中（解析失败回退 rule_based） | mock 模式兜底 |

### 8.6 最终建议：实验优先级

**必须做的实验（证明核心论点）：**
1. E2 vs E4：subtask 机制本身的价值（no-subtask vs subtask）
2. E5 vs E6：在 obs_radius=1 下的优势（MAPPO vs PASS v3）
3. E3 vs E4：意图共享的边际价值（self-only vs all-agents）

**应该做的实验（证明 LLM 必要性）：**
4. 随机菜谱：rule_based planner vs LLM planner
5. 卡点恢复：有/无 LLM 动态重分配

**可选的实验（锦上添花）：**
6. 9×9 大地图
7. Map B/C 泛化性
8. obs embedding 维度消融（14-dim one-hot vs 4-dim embedding）
