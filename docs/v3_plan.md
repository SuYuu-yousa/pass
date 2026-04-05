# PASS v3 执行计划

## 问题回顾

v2 引入 goal one-hot 后效果不如 no-goal，根因：
1. Goal（FETCH_LETTUCE）和 Action（get_lettuce）语义重叠，goal 是冗余噪声
2. reward_fn 不区分 goal 类型，actor 无法学到 goal→行为映射
3. Verify→Refine 多轮调用导致 goal 频繁切换，策略崩溃

## v3 方案

### 架构

```
LLM CoT（episode 开始 + 卡点时调用）
  阶段1：分析状态 / 识别瓶颈 / 检测冲突
  阶段2：输出每个 agent 的 subtask 序列 + 自检修正
  ↓
  输出：{agent_0: [2,6,9], agent_1: [1,7,9], agent_2: [4,8]}
  （数字 = macro action ID，直接对应 action space）
  ↓
obs 编码：env_obs(32) + my_subtask_hint(14) + teammates_hints(14*(n-1)) + progress(1)
  ↓
RL Actor：根据 obs 选择 macro action
```

### 为什么能解决 v2 的问题

| v2 问题 | v3 如何解决 |
|---|---|
| goal 语义 actor 学不到 | subtask_hint[k]=1 → action k，映射直接 |
| reward shaping 污染 reward | 去掉 reward_fn 和 lambda_llm |
| 多轮 Verify/Refine 频繁切换 | 一次 CoT 调用，内部自检，episode 内 subtask 稳定 |

### 为什么不会像 v2 一样在简单场景下造成干扰

v2 崩溃的直接原因是 reward 被污染 + goal 频繁切换。v3 不改 reward，subtask 在 episode 内稳定。即使 subtask_hint 没用，actor 也只是多了需要忽略的 obs 维度，不会崩溃。

最坏情况：简单场景下收敛略慢 5-15%（obs 维度增加的代价）。不会更差。

### LLM 的角色

LLM 做全局任务分配和协作指导（分析状态→分配 subtask→自检），这是 LLM 擅长的。

训练时用 rule_based mock（零开销），部署/评估时可切换为真正的 LLM。

LLM 的必要性需要通过"随机菜谱"实验证明——固定菜谱下 rule_based 就够了。

### 意图共享

每个 agent 看到所有 agent 的当前 subtask。是可选增强，通过消融实验（self-only vs all-agents）验证价值。

## 实验计划

### 第一阶段：核心验证（2-3 天）

改动：subtask 机制 + 去掉 reward shaping + 去掉 pseudo-termination GAE

| 编号 | 场景 | 方法 | 目的 |
|---|---|---|---|
| E1 | 7×7, 3a, obs_r=2 | PASS v3 no-subtask | baseline，确认不受损 |
| E2 | 7×7, 3a, obs_r=2 | PASS v3 subtask (all) | subtask 机制价值 |
| E3 | 7×7, 3a, obs_r=1 | MAPPO | 部分可观测 baseline |
| E4 | 7×7, 3a, obs_r=1 | PASS v3 subtask (all) | **预期优势场景** |
| E5 | 7×7, 3a, obs_r=2 | PASS v3 subtask (self only) | 意图共享消融 |

### 第二阶段：LLM 必要性验证（3-5 天）

| 编号 | 场景 | 方法 | 目的 |
|---|---|---|---|
| E6 | 7×7, 3a, obs_r=1, random_task | PASS v3 rule_based | rule_based 在随机任务下 |
| E7 | 7×7, 3a, obs_r=1, random_task | PASS v3 LLM CoT | LLM 在随机任务下 |
| E8 | 9×9, 3a, obs_r=2 | PASS v3 subtask (all) | 大地图验证 |

### 评估指标

- 收敛速度：达到 90% 最优 eval return 所需 timesteps
- 稳定性：最后 10 次 eval 标准差
- 崩溃率：eval return 从峰值下降超过 50% 的次数

## 改动文件

```
新增：pass/pass_marl/smc/subtask_planner.py    SubtaskPlanner（rule_based + mock CoT）
修改：pass/pass_marl/cores/pass/envs_runner.py  subtask obs 编码 + 推进逻辑，去掉 reward_fn
修改：pass/pass_marl/cores/pass/learner.py      去掉 pseudo-termination GAE
修改：pass/pass_marl/algs/pass_acac.py          去掉 lambda_llm，集成 SubtaskPlanner
修改：pass/pass_marl/smc/smc.py                 去掉 reward_fn，集成 SubtaskPlanner
修改：pass/pass_marl/cores/pass/controller.py   obs_size 调整
修改：pass/pass_marl/cores/pass/memory.py       obs_size 调整
新增：pass/scripts/params/*_obs1.json           obs_radius=1 配置
新增：pass/scripts/params/*_9x9.json            9×9 地图配置
修改：baselines/*/train_*.py                     obs_radius 参数支持
```

## 风险

| 风险 | 概率 | 缓解 |
|---|---|---|
| 简单场景 subtask 略慢于 no-goal | 40% | 用 embedding 减少 obs 膨胀 |
| 意图共享没有额外价值 | 50% | 消融实验 E2 vs E5，去掉即可 |
| LLM 在固定菜谱下和 rule_based 持平 | 80% | 随机菜谱实验 E6 vs E7 |
