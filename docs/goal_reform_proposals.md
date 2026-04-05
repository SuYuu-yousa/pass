# PASS Goal 机制改造方案评估

## 问题诊断

### 当前实验结果

| 场景 | PASS no-goal | PASS rule_based | PASS mock_llm | MAPPO |
|---|---|---|---|---|
| Easy (2a, task3) | 216.7 ✅ | 216.9 ✅ | 203.1 ❌崩溃 | 216.7 ✅ |
| Hard (3a, task6) | 226.2 ✅ | 226.4→崩溃 | 169.2→崩溃 | 226.7 ✅ |

结论：引入 goal 后，Easy 场景持平或略好但无统计显著性，Hard 场景反而导致策略崩溃。

### 根因分析

**1. Goal 与 Action 语义重叠**

Overcooked 的 macro action space 已经是语义级别的：
```
action 1: get tomato    ←→  Goal: FETCH_TOMATO
action 2: get lettuce   ←→  Goal: FETCH_LETTUCE
action 9: chop          ←→  Goal: FOCUS_CHOP
action 8: deliver       ←→  Goal: FOCUS_DELIVER
```
Goal one-hot 在 obs 中传递的信息，action space 本身已经包含了。Goal 是冗余信号。

**2. reward_fn 与 goal 无关**

当前所有策略（rule_based / mock_llm）的 reward_fn 都是：
```python
lambda obs, action, agent_id: 0.02 if action != 0 else -0.01
```
这只是"别闲着"的惩罚，不区分 goal 类型。agent 无法通过 reward 学到"不同 goal → 不同行为"的映射。

**3. reward shaping 量级过小**

lambda_llm=0.1 时，reward_fn 贡献 = 0.1 × 0.02 = 0.002。相比 env reward（delivery=+200, subtask=+10, step=-0.1），这个量级可以忽略。

**4. Verify→Refine 导致 goal 频繁切换**

mock_llm 的 avg_iterations=3.0，每次 SMC 调用都改变 goal 分配。频繁变化的 goal one-hot 导致 obs 分布不稳定 + GAE pseudo-termination 频繁截断 advantage 传播。

### 环境约束

- 最大 3 个 agent（4 个报错 IndexError）
- 地图支持 7×7 和 9×9（11×11 报错）
- Map A/B/C 三种布局
- obs_radius=2 时，7×7 地图上 agent 能看到约 25-30% 的物品；9×9 地图上降到约 10-20%
- obs_radius=1 时，几乎什么都看不到（29/32 维为 0）

---

## 方案 A：Goal 作为 Attention 协调信号

### 核心思路

Goal 不告诉 agent "做什么 action"，而是影响 ACAC 的 attention-based critic 中 agent 之间的注意力权重。

### 具体设计

在 ACAC 的 cross-agent attention 模块中，引入 goal-conditioned attention bias：

```python
# 原始 attention
attn_weights = softmax(Q @ K^T / sqrt(d))

# 改造后
goal_bias = goal_compatibility_matrix(goal_i, goal_j)  # n_agent × n_agent
attn_weights = softmax(Q @ K^T / sqrt(d) + lambda * goal_bias)
```

其中 `goal_compatibility_matrix` 编码了 goal 之间的协调关系：
- 相同 goal 的 agent → 负 bias（避免冲突）
- 互补 goal 的 agent → 正 bias（鼓励协调）
  - 例如 FETCH_LETTUCE + FOCUS_CHOP → 正 bias（一个拿一个切）

### 改动范围

```
文件                          改动内容
────────────────────────────────────────────────
pass_marl/cores/pass/models   Critic attention 加 goal bias
pass_marl/smc/smc.py          GoalSpace 加 compatibility matrix
pass_marl/cores/pass/learner  Critic forward 传入 goal_ids
```

### 优势

- Goal 影响的是 critic（价值评估），不是 actor（动作选择），不会直接约束 action
- 在简单场景下，attention bias 的影响可以被学习到的 Q/K 覆盖（不会变慢）
- 在复杂场景下，goal bias 提供了先验的协调结构

### 风险

- **改动深度大**：需要修改 ACAC 的 transformer/attention 模块，这是核心网络结构
- **调参敏感**：lambda（goal bias 强度）需要仔细调，太大会破坏 attention 学习，太小没效果
- **理论支撑弱**：attention bias 的设计（哪些 goal 互补、哪些冲突）需要人工定义，不够通用
- **简单场景下可能无效**：2-3 agent 的 attention 本身就很简单，加 bias 的边际收益小

### 预期效果

- Easy 场景：持平或略好（attention bias 帮助避免两个 agent 做同一件事）
- Hard 场景：可能有 5-10% 的收敛速度提升
- 不太可能突破环境 reward 上限

### 评分：实现难度 ★★★★☆ | 预期收益 ★★☆☆☆ | 学术价值 ★★★☆☆

---

## 方案 B：Goal 作为 Communication Channel（意图共享）

### 核心思路

每个 agent 的 obs 不仅包含自己的 goal，还包含所有其他 agent 的 goal。Goal 的作用从"指导自己的行为"变成"让我知道队友打算做什么"。

### 具体设计

obs 结构变化：
```
当前：  obs(32) + my_goal(10) = 42 维
改造后：obs(32) + all_goals(10 × n_agent) = 52 维 (2-agent) / 62 维 (3-agent)
```

每个 agent 看到的 goal 向量包含所有 agent 的 goal 分配：
```python
# agent_0 的 obs
obs_0 = [env_obs(32), goal_agent0(10), goal_agent1(10), goal_agent2(10)]

# agent_1 的 obs  
obs_1 = [env_obs(32), goal_agent0(10), goal_agent1(10), goal_agent2(10)]
```

所有 agent 看到相同的 goal 向量（全局 goal 分配是公开信息）。

### 改动范围

```
文件                              改动内容
────────────────────────────────────────────────────
pass_marl/cores/pass/envs_runner  _make_goal_onehot 改为 all-agent 版本
                                  _concat_goal_to_obs 拼接所有 agent 的 goal
pass_marl/cores/pass/memory       obs_size 计算调整
pass_marl/cores/pass/controller   PASSMAC obs_size 调整
pass_marl/cores/pass/learner      _get_input_shape 调整
pass_marl/smc/smc.py              不变
pass_marl/algs/pass_acac.py       obs_size_with_goal 计算调整
```

### 关键设计决策

**reward_fn 和 lambda_llm 怎么处理？**

两个选择：

选项 1：**完全去掉 reward shaping**。Goal 的价值纯粹通过 obs 信息增益体现。
- 优点：消除 reward shaping 导致策略崩溃的风险；实现简单
- 缺点：goal 信号只通过 obs 间接影响学习，可能太弱

选项 2：**保留 reward shaping 但改为 goal-aware**。reward_fn 基于 env_state 计算 goal-specific 的 intrinsic reward。
- 优点：goal 信号更强
- 缺点：需要在 worker 里计算 env_state-based reward，改动更大

**建议先用选项 1**（去掉 reward shaping），如果效果不够再加选项 2。

**pseudo-termination GAE 怎么处理？**

如果 goal 不再影响 reward，pseudo-termination 就没有必要了。Goal 切换只改变 obs 的 goal 维度，不改变 reward 结构，GAE 不需要截断。

**建议去掉 pseudo-termination**，简化 learner。

### 优势

- **改动最小**：主要是 obs 拼接逻辑的调整，不涉及网络结构
- **简单场景不受损**：额外的 goal 维度只是信息，不是约束。网络可以学会忽略无用的 goal 信息
- **复杂场景有明确价值**：在部分可观测（obs_radius=1）或 9×9 大地图下，agent 看不到其他 agent 的位置，但能通过 goal 知道其他 agent 的意图
- **去掉 reward shaping 后消除崩溃风险**：当前崩溃的主要原因是 reward_fn 干扰了 env reward 的学习信号
- **学术叙事清晰**：LLM 生成的 goal 作为 agent 间的通信协议，与 CommNet/TarMAC 等通信方法形成对比

### 风险

- **信息冗余**：在 obs_radius=0（全局可观测）的 7×7 地图上，agent 已经能看到其他 agent 的位置，goal 信息的边际价值有限
- **goal 质量依赖 SMC**：如果 SMC 分配的 goal 不合理（比如两个 agent 都分配 FETCH_LETTUCE），通信的内容本身就是错误的
- **obs 维度增加**：从 42 维增加到 52/62 维，网络需要更多参数来处理，可能略微减慢收敛

### 预期效果

- Easy 场景（7×7, obs_radius=2, 2-agent）：持平。agent 已经能看到大部分信息，goal 通信的边际价值小
- Hard 场景（7×7, obs_radius=2, 3-agent）：可能有 10-20% 的收敛速度提升。3 个 agent 的协调更复杂，意图共享有价值
- **关键验证场景**（9×9, obs_radius=1, 3-agent）：预期有显著提升。agent 几乎看不到其他 agent（29/32 维为 0），goal 通信是唯一的协调信息来源

### 评分：实现难度 ★★☆☆☆ | 预期收益 ★★★☆☆ | 学术价值 ★★★★☆

---

## 方案 C：Goal 作为 Subtask Decomposition（子任务序列分解）

### 核心思路

不分配单一 goal，而是分配一个有序的子任务序列。每个 agent 收到一个"执行计划"，按顺序完成子任务。

### 具体设计

Goal 从 one-hot 变成 sequence：
```python
# 当前：单一 goal
goal_agent_0 = FETCH_LETTUCE  # one-hot(10)

# 改造后：子任务序列
plan_agent_0 = [FETCH_LETTUCE, GO_TO_KNIFE, CHOP, FETCH_PLATE, DELIVER]
plan_agent_1 = [FETCH_TOMATO, GO_TO_KNIFE, CHOP, WAIT]
```

obs 中编码当前子任务 + 进度：
```python
# obs = env_obs(32) + current_subtask(10) + progress(1) + plan_length(1) = 44 维
```

当 agent 完成当前子任务（通过 env_state 检测），自动推进到下一个子任务。

### 改动范围

```
文件                              改动内容
────────────────────────────────────────────────────────
pass_marl/goal/goal_space.py      新增 SubtaskPlan 类
pass_marl/smc/smc.py              SMC 生成 plan 而非单一 goal
pass_marl/smc/llm_client.py       LLM prompt 改为生成 plan
pass_marl/cores/pass/envs_runner  子任务完成检测 + 自动推进逻辑
                                  obs 拼接改为 current_subtask + progress
pass_marl/cores/pass/learner      pseudo-termination 改为子任务边界
pass_marl/cores/pass/memory       obs_size 调整
pass_marl/cores/pass/controller   obs_size 调整
pass_marl/algs/pass_acac.py       plan 管理逻辑
```

### 子任务完成检测

这是最关键也最复杂的部分。需要在 worker 里检测：
```python
def check_subtask_done(env_state, agent_id, subtask):
    agent = env_state['agents'][agent_id]
    if subtask == 'FETCH_LETTUCE':
        return agent['holding'] == 'Lettuce'
    elif subtask == 'GO_TO_KNIFE':
        for knife in env_state['items']:
            if knife['type'] == 'Knife':
                if manhattan_dist(agent, knife) <= 1:
                    return True
        return False
    elif subtask == 'CHOP':
        # 检查是否有食材在切菜台上且切完了
        ...
```

### 优势

- **信息量最大**：plan 包含了完整的执行策略，不仅是当前该做什么，还有接下来的步骤
- **自然的 reward shaping**：子任务完成时可以给 intrinsic reward，这个 reward 是明确的、goal-specific 的
- **与 Hierarchical RL 文献对接**：子任务分解是 HRL 的核心概念，学术叙事最强

### 风险

- **实现复杂度最高**：子任务完成检测需要深入理解 env 内部状态，容易出 bug
- **plan 质量高度依赖 SMC**：如果 LLM/rule_based 生成的 plan 不合理，agent 会被错误的 plan 误导
- **plan 与实际执行的不一致**：agent 可能因为碰撞、其他 agent 干扰等原因无法按 plan 执行，需要 replan 机制
- **简单场景下过度设计**：2-agent lettuce-tomato 任务的最优 plan 是固定的，plan 机制没有价值
- **obs 维度问题**：如果要编码完整 plan（比如 5 步），obs 会增加很多维度

### 预期效果

- Easy 场景：可能变慢。plan 机制增加了系统复杂度，但任务本身不需要 plan
- Hard 场景：如果 plan 质量好，可能有 20-30% 的收敛提升。但 plan 质量差的话会更糟
- 高度依赖 plan 生成质量，方差大

### 评分：实现难度 ★★★★★ | 预期收益 ★★★☆☆ | 学术价值 ★★★★★

---

## 综合评估与建议

### 三方案对比

| 维度 | 方案 A (Attention) | 方案 B (Communication) | 方案 C (Subtask) |
|---|---|---|---|
| 实现难度 | 高（改网络结构） | 低（改 obs 拼接） | 极高（子任务检测） |
| 简单场景风险 | 低（bias 可被覆盖） | 低（信息不约束） | 中（过度设计） |
| 复杂场景收益 | 中 | 中-高 | 高（如果 plan 好） |
| 崩溃风险 | 低 | 低（去掉 reward shaping） | 中（plan 不一致） |
| 学术叙事 | 中 | 高 | 最高 |
| 实现周期 | 3-5 天 | 1-2 天 | 7-10 天 |
| 对环境约束的适应 | 好 | 好 | 好 |

### 建议路线

**第一步：实现方案 B（1-2 天）**

改动最小、风险最低、学术价值足够。核心改动：
1. obs 拼接所有 agent 的 goal（而非只有自己的）
2. 去掉 reward_fn 和 lambda_llm 机制
3. 去掉 pseudo-termination GAE

在以下场景验证：
- 7×7, 3-agent, obs_radius=2（当前 Hard 场景）→ 预期持平或略好
- 9×9, 3-agent, obs_radius=2（更大地图）→ 预期有提升
- 7×7, 3-agent, obs_radius=1（部分可观测）→ 预期有显著提升

**第二步：如果方案 B 效果好，叠加方案 C 的简化版（3-5 天）**

不做完整的子任务序列，而是做"当前子任务 + 下一个子任务"的 2-step plan：
```
obs = env_obs(32) + all_goals(10*3) + next_goals(10*3) = 92 维
```

这比完整 plan 简单得多，但比单一 goal 信息量更大。

**第三步：如果需要更强的结果，加方案 A 的 attention bias（2-3 天）**

在方案 B 的基础上，给 critic 的 attention 加 goal-based bias。这是锦上添花，不是必须的。

### 关键实验设计

为了让论文有说服力，需要以下对照实验：

| 实验 | 目的 |
|---|---|
| 7×7, 2a, obs_radius=2 | 简单场景 baseline，证明不受损 |
| 7×7, 3a, obs_radius=2 | 当前 Hard 场景，与已有结果对比 |
| 9×9, 3a, obs_radius=2 | 更大地图，协调更难 |
| 7×7, 3a, obs_radius=1 | 部分可观测，goal 通信价值最大 |
| 9×9, 3a, obs_radius=1 | 最难场景，预期差异最大 |
| Map B, 3a, obs_radius=2 | 不同布局泛化性 |
