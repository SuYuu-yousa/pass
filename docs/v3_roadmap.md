# PASS v3 完整路线图

## 核心思路（M3HF 风格）

平时纯 RL 自主学习，不干预。当检测到 agent 协作卡住或性能停滞时，LLM 介入做宏观协作指导（subtask 分配），指导完毕后退出，RL 继续自主学习。

LLM 是"救火队员"，不是"常驻指挥官"。

### 和 M3HF 的区别

| 维度 | M3HF | PASS |
|---|---|---|
| LLM 介入方式 | 修改 reward function | 分配 subtask（注入 obs） |
| 对 RL 的影响 | 间接（通过 reward 引导行为） | 直接（告诉 agent 该做什么，但不强制） |
| agent 自主性 | reward 变了，agent 被迫适应 | hint 只是 obs 的一部分，agent 可以忽略 |
| 可解释性 | reward function 是黑盒 | subtask 分配有明确语义 |

### 和 DPT-Agent 的区别

| 维度 | DPT-Agent | PASS |
|---|---|---|
| LLM 角色 | 常驻指挥官（每 25 步调用） | 救火队员（卡住时才调用） |
| 学习能力 | 无（纯推理） | 有（RL 持续学习） |
| 部署依赖 | 必须有 LLM | 训练后可脱离 LLM |

---

## 三阶段实施计划

### 阶段 1：验证 subtask hint 机制不崩 ✅ 正在跑

**目标：** 证明往 obs 里加 subtask hint 不会破坏 RL 训练

**做法：**
- SubtaskPlanner（rule_based）每 episode 开始分配一次 subtask 序列
- subtask hint 始终注入 obs（32→36 维）
- 不改 reward，不改 GAE，标准 ACAC 训练

**对比 baseline：**
- ACAC no-goal (2a easy): ~216
- ACAC no-goal (3a hard): ~226

**预期结果：** 持平或略好（简单场景下 subtask 价值空间小）

**当前进度：** easy ep 3800/40000, hard ep 2600/40000，在正常爬坡

---

### 阶段 2：按需触发模式（核心创新）

**目标：** 回到 M3HF 思路——平时不干预，卡住时 LLM 介入

**改动：**

#### 2.1 卡点检测器（StallDetector）

监控以下信号，任一触发则启动 LLM 介入：

```
信号 1：性能停滞
  连续 M 个 eval 周期（比如 M=5，即 1000 episode）eval_return 没有提升
  → 触发全局重分配

信号 2：agent 级卡住
  某 agent 连续 K 个 macro step（比如 K=20）执行的都是 stay 或重复动作
  → 触发该 agent 的 subtask 重分配

信号 3：协作冲突
  多个 agent 在同一位置反复碰撞（从 env_state 检测）
  → 触发冲突 agent 的 subtask 重分配
```

#### 2.2 双模式 obs

```
平时（无干预）：
  obs = env_obs(32) + zeros(n_agent + 1) = 36 维
  subtask hint 全 0，表示"没有外部指导，自主决策"

LLM 介入时：
  obs = env_obs(32) + subtask_hints(n_agent) + progress(1) = 36 维
  subtask hint 填入实际值，持续到当前 subtask 序列执行完毕
  执行完毕后回到全 0（LLM 退出）
```

obs 维度始终是 36，不会因为 LLM 介入/退出而变化。RL 网络学到的是：
- hint 全 0 → 自主决策
- hint 非 0 → 有外部建议，可以参考

#### 2.3 训练时的 mock 实现

训练时不调真 LLM，用 rule_based mock 模拟：
- 正常情况：hint 全 0（大部分时间）
- 触发卡点检测时：rule_based planner 生成 subtask hint
- 这样 RL 在训练时就学会了"大部分时间自主 + 偶尔接受外部指导"的模式

#### 2.4 实验设计

| 编号 | 方法 | 说明 |
|---|---|---|
| E1 | ACAC no-goal | baseline（已有） |
| E2 | v3 always-hint | 阶段 1 的结果（正在跑） |
| E3 | v3 on-demand (rule_based) | 按需触发 + rule_based mock |
| E4 | v3 on-demand (LLM) | 按需触发 + 真 LLM（部署时） |

关键对比：
- E1 vs E2：subtask hint 机制本身的影响
- E1 vs E3：按需触发模式的价值
- E3 vs E4：LLM 比 rule_based 好在哪

---

### 阶段 3：LLM CoT Planner

**目标：** 证明 LLM 在复杂/动态场景下比 rule_based 更好

**做法：**

#### 3.1 LLM CoT Prompt

```
你是一个多 agent 协作厨房的任务规划器。

## 当前状态
{state_text}  ← StateTextualizer 生成

## 卡点信息（如果有）
Agent {id} 连续 {n} 步无进展，可能原因：{reason}

## 请分析并输出 subtask 分配
1. 分析每个 agent 的当前状态和位置
2. 识别协作瓶颈
3. 为每个 agent 分配 subtask 序列

输出格式：
{"agent_0": [2, 6, 9], "agent_1": [3, 7, 9], "agent_2": [1, 6, 9]}
```

#### 3.2 LLM 必要性实验

| 场景 | rule_based | LLM | 预期 |
|---|---|---|---|
| 固定菜谱 (task6) | 能处理 | 能处理 | 持平 |
| 随机菜谱 (每局随机) | 硬编码，脆弱 | 零样本推理 | LLM 更好 |
| 人为卡点 (初始位置不利) | 简单超时重置 | 分析原因重分配 | LLM 更好 |

---

## 代码改动清单

### 阶段 2 需要改的文件

```
新增：pass/pass_marl/smc/stall_detector.py     卡点检测器
修改：pass/pass_marl/cores/pass/envs_runner.py  双模式 obs + 卡点检测集成
修改：pass/pass_marl/algs/pass_acac.py          StallDetector 初始化 + 诊断日志
新增：pass/scripts/params/v3_*_ondemand.json    按需触发配置
```

### 阶段 3 需要改的文件

```
修改：pass/pass_marl/smc/subtask_planner.py     加 LLM 后端
修改：pass/pass_marl/smc/llm_client.py          CoT prompt 模板
新增：pass/scripts/params/v3_*_llm.json         LLM 配置
```

---

## 论文叙事

```
标题方向：LLM-Guided On-Demand Coordination for Multi-Agent Reinforcement Learning

故事线：
1. 纯 RL (IPPO/MAPPO/ACAC) 在复杂协调任务中能收敛，但遇到协作瓶颈时恢复慢
2. 始终有 LLM 指导 (DPT) 不可扩展（依赖实时推理，无学习能力）
3. PASS 的方案：RL 自主学习 + LLM 在卡点时按需介入
   - 平时 RL 自主探索和学习
   - 检测到协作卡点时，LLM 分析状态并分配 subtask
   - subtask hint 作为 obs 的一部分注入，agent 可以参考但不被强制
   - 卡点解除后 LLM 退出，RL 继续自主学习
4. 实验证明：按需介入模式在复杂场景下加速收敛，且不影响简单场景性能

创新点：
1. 按需触发的 LLM 协调机制（vs M3HF 的 reward shaping，vs DPT 的常驻推理）
2. subtask hint 作为可选协调信号（agent 可以学会何时遵循、何时忽略）
3. 训练时用 mock，部署时用真 LLM 的分离架构
```

---

## 时间线估算

| 阶段 | 内容 | 时间 |
|---|---|---|
| 阶段 1 | 验证 subtask 不崩（正在跑） | 今晚出结果 |
| 阶段 2 | StallDetector + 双模式 obs + 实验 | 2-3 天 |
| 阶段 3 | LLM CoT Planner + 随机菜谱实验 | 3-5 天 |
| 论文 | 写作 + 画图 | 和实验并行 |
