# PASS Framework 代码修改位置详细说明

## 核心修改点

### 1. Actor网络修改
**文件**: `acac/acac_marl/cores/acac/models.py`
**位置**: 第150-200行 (Actor类定义)
**修改内容**:
```python
# 原始 (约第150行)
class Actor(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=256):
        self.input_dim = obs_dim

# 修改为 (约第150行)
class GoalConditionedActor(nn.Module):
    def __init__(self, obs_dim, action_dim, goal_dim=64, num_goals=6, hidden_dim=256):
        self.input_dim = obs_dim + goal_dim
        self.goal_embedding = nn.Embedding(num_goals, goal_dim)
```

### 2. Critic网络修改
**文件**: `acac/acac_marl/cores/acac/models.py`
**位置**: 第250-300行 (Critic类定义)
**修改内容**:
```python
# 原始 (约第250行)
class Critic(nn.Module):
    def __init__(self, state_dim, hidden_dim=256):
        self.input_dim = state_dim

# 修改为 (约第250行)
class GoalConditionedCritic(nn.Module):
    def __init__(self, state_dim, num_agents, goal_dim=64, num_goals=6, hidden_dim=256):
        self.input_dim = state_dim + num_agents * goal_dim
        self.goal_embedding = nn.Embedding(num_goals, goal_dim)
```

### 3. 主算法修改
**文件**: `acac/acac_marl/cores/acac/acac.py`
**位置**: 第80-120行 (ACAC类初始化)
**修改内容**:
```python
# 在__init__中添加 (约第100行)
self.goal_space = GoalSpace(goal_dim=64)
self.current_goals = [0] * self.n_agents
self.goal_versions = [0] * self.n_agents
```

**位置**: 第200-250行 (采样函数)
**修改内容**:
```python
# 原始 sample_action (约第200行)
def sample_action(self, obs, agent_id):
    action = self.actor(obs)

# 修改为 (约第200行)
def sample_action(self, obs, agent_id):
    goal_index = self.current_goals[agent_id]
    action = self.actor(obs, goal_index)
```

### 4. Buffer修改
**文件**: `acac/acac_marl/cores/acac/buffer.py`
**位置**: 第50-100行 (Buffer类定义)
**修改内容**:
```python
# 在Buffer.__init__中添加 (约第60行)
self.goals = []
self.goal_versions = []

# 在store方法中添加 (约第80行)
def store(self, obs, action, reward, goal_index, goal_version, ...):
    self.goals.append(goal_index)
    self.goal_versions.append(goal_version)
```

## 新增文件结构

```
pass_framework/
├── __init__.py                    # 包初始化
├── goal_space.py                  # Goal空间定义 (新增)
├── mock_goal_generator.py         # 模拟Goal生成器 (新增)
├── trigger.py                     # 性能停滞触发器 (新增)
├── value_shield.py                # 价值屏蔽机制 (新增)
├── feedback_loop.py               # 反馈闭环 (新增)
├── semantic_controller.py         # 语义元控制器 (新增)
├── llm_interface.py               # LLM接口 (新增)
├── env_analyzer.py                # 环境分析器 (新增)
└── prompts/
    └── goal_generation_prompt.txt # LLM提示模板 (新增)
```

## 配置文件修改

### 训练脚本
**文件**: `scripts/pass_main.py` (新增)
**功能**: 替代原有的acac_main.py，集成PASS框架

### 参数配置
**文件**: `scripts/params/pass_params.py` (新增)
**功能**: PASS框架专用参数配置

## 测试文件

```
tests/
├── test_goal_conditioning.py      # Goal条件化测试
├── test_trigger.py                # 触发器测试
├── test_value_shield.py           # 价值屏蔽测试
├── test_pass_framework.py         # 完整框架测试
└── test_llm_integration.py        # LLM集成测试
```

## 关键修改原则

1. **向后兼容**: 通过配置开关保留原ACAC功能
2. **模块化**: 新功能独立模块，便于测试和维护
3. **渐进式**: 三阶段实施，每阶段可独立验证
4. **文档同步**: 每个修改都有对应文档说明
