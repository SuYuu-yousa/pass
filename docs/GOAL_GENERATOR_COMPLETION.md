# Goal Generator Implementation Completion Report

**日期**: 2025-12-16  
**任务**: 任务4 - 实现Goal生成器  
**状态**: ✅ 完成

---

## 概述

实现了Goal生成器系统，支持动态Goal切换，保持强化学习语义的合理性。

## 核心设计原则

### 1. 语义合理性
**关键约束**: Goal只在宏动作完成时更新（`valid=True`）

**原因**:
- 宏动作执行过程中切换Goal会导致语义不一致
- Actor学习的是"为了达成Goal g，执行宏动作a"
- 中途切换Goal会破坏这个因果关系

**实现**:
```python
def generate(self, obs, valid, prev_goals):
    new_goals = []
    for i in range(self.n_agent):
        if valid[i]:  # 宏动作完成，可以切换Goal
            new_goals.append(self._select_new_goal(obs[i]))
        else:  # 宏动作未完成，保持当前Goal
            new_goals.append(prev_goals[i])
    return new_goals
```

### 2. 模块化设计
- 基类`GoalGenerator`定义接口
- 多种具体实现满足不同需求
- 工厂模式支持配置化选择

---

## 实现的Goal生成器

### 1. StaticGoalGenerator
**用途**: 所有智能体使用固定Goal

**特点**:
- 最简单的实现
- 用于调试和基线对比
- 不考虑环境状态

**代码**:
```python
class StaticGoalGenerator(GoalGenerator):
    def __init__(self, goal_id: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.goal_id = goal_id
    
    def generate(self, obs, valid, prev_goals):
        return [self.goal_id] * self.n_agent
```

### 2. RandomGoalGenerator
**用途**: 在宏动作完成时随机切换Goal

**特点**:
- 探索不同Goal组合
- 适合训练早期
- 保证Goal多样性

**代码**:
```python
class RandomGoalGenerator(GoalGenerator):
    def generate(self, obs, valid, prev_goals):
        new_goals = []
        for i in range(self.n_agent):
            if valid[i]:
                new_goals.append(np.random.randint(0, self.num_goals))
            else:
                new_goals.append(prev_goals[i])
        return new_goals
```

### 3. RoundRobinGoalGenerator
**用途**: 按顺序循环切换Goal

**特点**:
- 确定性切换
- 保证所有Goal被访问
- 适合系统测试

**代码**:
```python
class RoundRobinGoalGenerator(GoalGenerator):
    def generate(self, obs, valid, prev_goals):
        new_goals = []
        for i in range(self.n_agent):
            if valid[i]:
                new_goals.append((prev_goals[i] + 1) % self.num_goals)
            else:
                new_goals.append(prev_goals[i])
        return new_goals
```

### 4. ObservationBasedGoalGenerator
**用途**: 根据观察特征选择Goal

**特点**:
- 考虑环境状态
- 启发式规则
- 可扩展为学习型生成器

**代码**:
```python
class ObservationBasedGoalGenerator(GoalGenerator):
    def generate(self, obs, valid, prev_goals):
        new_goals = []
        for i in range(self.n_agent):
            if valid[i]:
                obs_mean = float(obs[i].mean())
                goal_id = int(abs(obs_mean * 10)) % self.num_goals
                new_goals.append(goal_id)
            else:
                new_goals.append(prev_goals[i])
        return new_goals
```

---

## 系统集成

### 1. Worker函数修改

**添加goal_generator参数**:
```python
def worker(child, env, gamma, seed, worker_idx, goal_generator=None):
```

**初始化Goal**:
```python
# reset时
if goal_generator is not None:
    current_goals = goal_generator.generate(last_obs, [True] * env.n_agent, [0] * env.n_agent)
else:
    current_goals = [0] * env.n_agent
```

**更新Goal**:
```python
# step时
if goal_generator is not None:
    current_goals = goal_generator.generate(obs, valid, current_goals)
```

### 2. EnvsRunner修改

**添加goal_generator参数**:
```python
def __init__(self, ..., goal_generator=None):
    self.goal_generator = goal_generator
    self.envs = [Process(target=worker, args=(..., goal_generator)) 
                 for idx, child in enumerate(self.children)]
```

**接收和存储goals**:
```python
def _exp_to_tensor(self, env_idx, exp, eps):
    ...
    goals = exp[10]  # 接收goals
    return (..., goals)

def _step(self, ...):
    ...
    if len(env_return) > 12:
        self.goals[idx] = env_return[12]
```

### 3. ACAC算法修改

**创建goal_generator**:
```python
goal_generator = None
if use_goal_conditioned:
    from pass_framework.goal_generator import create_goal_generator
    goal_generator = create_goal_generator(
        generator_type=goal_generator_type,
        num_goals=num_goals,
        n_agent=self.env.n_agent
    )
```

**传递给EnvsRunner**:
```python
self.envs_runner = EnvsRunner(..., goal_generator)
```

### 4. 配置文件

**default.json**:
```json
{
    "use_goal_conditioned": false,
    "goal_dim": 64,
    "num_goals": 12,
    "goal_generator_type": "static"
}
```

---

## 数据流

```
Environment Reset
    ↓
goal_generator.generate(obs, [True]*n_agent, [0]*n_agent)
    ↓ (initial goals)
Worker (current_goals)
    ↓
Environment Step
    ↓ (obs, valid)
goal_generator.generate(obs, valid, current_goals)
    ↓ (updated goals)
Worker → EnvsRunner
    ↓ (goals in experience)
Buffer → Learner
    ↓ (goal_agent tensor)
Actor/Critic Training
```

---

## 测试结果

### 单元测试 (test_goal_generator.py)

✅ **测试1: 静态Goal生成器**
- ✓ 所有智能体使用固定Goal

✅ **测试2: 随机Goal生成器**
- ✓ valid=True时随机切换
- ✓ valid=False时保持不变

✅ **测试3: 轮询Goal生成器**
- ✓ valid=True时递增Goal
- ✓ 正确循环（11→0）
- ✓ valid=False时保持不变

✅ **测试4: 基于观察的Goal生成器**
- ✓ 根据观察特征选择Goal
- ✓ valid=False时保持不变

✅ **测试5: 工厂函数**
- ✓ 正确创建所有类型的生成器
- ✓ 无效类型抛出异常

### 测试命令
```bash
python tests/test_goal_generator.py
```

---

## 使用方法

### 1. 基本使用
```bash
python scripts/pass_main.py \
    --use_goal_conditioned=True \
    --goal_generator_type="random" \
    --num_goals=12
```

### 2. 不同生成器类型
```bash
# 静态Goal
--goal_generator_type="static"

# 随机Goal
--goal_generator_type="random"

# 轮询Goal
--goal_generator_type="round_robin"

# 基于观察的Goal
--goal_generator_type="observation"
```

### 3. 向后兼容
```bash
# 不使用Goal-Conditioned（原始ACAC）
--use_goal_conditioned=False
```

---

## 扩展性

### 添加新的Goal生成器

1. **继承基类**:
```python
class MyGoalGenerator(GoalGenerator):
    def generate(self, obs, valid, prev_goals):
        # 实现你的逻辑
        new_goals = []
        for i in range(self.n_agent):
            if valid[i]:
                # 选择新Goal
                new_goals.append(my_selection_logic(obs[i]))
            else:
                # 保持当前Goal
                new_goals.append(prev_goals[i])
        return new_goals
```

2. **注册到工厂**:
```python
def create_goal_generator(generator_type, **kwargs):
    generators = {
        ...
        "my_generator": MyGoalGenerator,
    }
    return generators[generator_type](**kwargs)
```

### 未来方向

1. **学习型Goal生成器**
   - 基于强化学习的Goal选择
   - 元学习Goal策略

2. **协作型Goal生成器**
   - 考虑多智能体协作
   - 团队Goal分配

3. **LLM驱动的Goal生成器**
   - 自然语言Goal描述
   - 上下文感知的Goal选择

---

## 修改的文件列表

1. `pass_framework/goal_generator.py` - Goal生成器实现
2. `acac/acac_marl/cores/acac/envs_runner.py` - Worker和EnvsRunner集成
3. `acac/acac_marl/algs/acac.py` - ACAC算法集成
4. `scripts/params/default.json` - 配置参数
5. `tests/test_goal_generator.py` - 单元测试

---

## 总结

✅ **任务4完成**: Goal生成器系统实现

**关键成就**:
1. 4种Goal生成器满足不同需求
2. 保持强化学习语义合理性（只在宏动作完成时切换）
3. 模块化设计易于扩展
4. 完整的系统集成
5. 所有单元测试通过

**当前状态**: Goal-Conditioned RL框架已完整实现，支持动态Goal切换，可以进行端到端训练和实验。
