# Actor Goal Integration Analysis

## 问题分析

### 当前状态
1. ✅ GoalConditionedGRUActor已实现
2. ✅ GoalConditionedGRUCritic已集成到learner
3. ❌ Controller仍使用AgentCentricGRUActor
4. ❌ Learner训练Actor时未传递goal参数

### Actor在RL流程中的两个使用场景

#### 1. 推理阶段（Inference/Rollout）
- **位置**: `envs_runner.py` → `controller.select_action()`
- **目的**: 在环境中执行动作，收集经验
- **当前实现**: 使用AgentCentricGRUActor（不需要goal）
- **是否需要Goal**: **需要** - Actor应该根据当前goal选择动作

#### 2. 训练阶段（Training）
- **位置**: `learner_acac.py` → `train()`
- **目的**: 计算策略梯度，更新Actor参数
- **当前实现**: 
  - Line 118: `action_logits_agent = agent.actor_net(obs_agent, eps=eps, time_emb=obs_seq_agent)[0]`
  - Line 160: `action_logits_agent = agent.actor_net(obs_agent, eps=eps, time_emb=obs_seq_agent)[0]`
- **是否需要Goal**: **需要** - 计算在给定goal下的策略

## 强化学习语义分析

### Goal-Conditioned RL的核心思想
- **Critic**: V(s, g) - "在goal g下，状态s的价值"
- **Actor**: π(a|s, g) - "为了达成goal g，在状态s下应采取的动作分布"

### 为什么Actor需要Goal？
1. **策略一致性**: Actor生成的动作应该与Critic评估的goal一致
2. **训练对齐**: PPO算法中，advantage = Q(s,a,g) - V(s,g)，Actor需要学习π(a|s,g)
3. **语义正确性**: 不同goal下，相同状态应该有不同的最优动作

## 需要修改的组件

### 1. Controller (controller.py)
- **修改点1**: 导入GoalConditionedGRUActor
- **修改点2**: `_build_agent()`中使用GoalConditionedGRUActor
- **修改点3**: `select_action()`中传递goal参数

### 2. Learner (learner_acac.py)
- **修改点1**: Line 118 - 计算old_log_pi时传递goal
- **修改点2**: Line 160 - 计算当前log_pi时传递goal

### 3. EnvsRunner (envs_runner.py)
- **修改点**: `_step()`中调用select_action时传递goal

## 实现计划

### Step 1: 修改Controller
1. 导入GoalConditionedGRUActor
2. 在`_build_agent()`中替换Actor类
3. 在`select_action()`中添加goal参数并传递

### Step 2: 修改Learner
1. 在两处actor_net调用中添加goal_agent参数

### Step 3: 修改EnvsRunner
1. 在`_step()`中传递当前goal到select_action

### Step 4: 端到端测试
1. 测试推理流程（envs_runner → controller → actor）
2. 测试训练流程（learner → actor）
3. 验证goal梯度传播

## 潜在问题

### 问题1: select_action中的goal来源
- **当前**: envs_runner中每个agent有self.goals[env_idx][agent_idx]
- **解决**: 将goals传递给select_action

### 问题2: goal的维度
- **推理时**: 需要[n_envs, n_agent]的goal indices
- **训练时**: 已有[batch, trace_len, n_agent]的goal_agent
- **解决**: 在不同场景下正确处理维度

### 问题3: 向后兼容性
- **问题**: 修改后可能影响原始ACAC
- **解决**: 保持AgentCentricGRUActor不变，只在PASS中使用GoalConditionedGRUActor
