# 阶段一：基础架构改造（Goal-Conditioned ACAC）

## 目标
在ACAC基础上实现目标条件化，使用模拟Goal输入进行训练，验证Goal向量能够影响智能体策略。

## 时间安排
- 第1-2天：Goal空间设计与实现
- 第3-5天：网络架构修改
- 第6-8天：训练流程改造
- 第9-10天：验证与调试
- 第11-14天：消融实验与优化

---

## 任务1：Goal空间设计与实现

### 1.1 创建Goal空间模块
**文件**：`pass_framework/goal_space.py`

**功能**：
- 定义语义目标空间
- 提供Goal到索引的映射
- 提供可学习的Goal Embedding层

**代码结构**：
```python
class GoalSpace:
    """语义目标空间定义"""
    def __init__(self, goal_dim=64):
        self.goals = {
            "Explore": 0,
            "Focus_Chopping": 1,
            "Focus_Cooking": 2,
            "Focus_Delivery": 3,
            "Assist_Teammate": 4,
            "Wait": 5
        }
        self.goal_dim = goal_dim
        self.num_goals = len(self.goals)
    
    def get_goal_index(self, goal_name):
        """获取Goal索引"""
        pass
    
    def get_goal_name(self, goal_index):
        """获取Goal名称"""
        pass

class GoalEmbedding(nn.Module):
    """可学习的Goal嵌入层"""
    def __init__(self, num_goals, goal_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_goals, goal_dim)
    
    def forward(self, goal_indices):
        """goal_indices: [batch_size] -> [batch_size, goal_dim]"""
        pass
```

**验证点**：
- [ ] Goal空间定义完整
- [ ] 索引映射正确
- [ ] Embedding层可训练

---

## 任务2：网络架构修改

### 2.1 修改Actor网络
**文件**：`acac/acac_marl/cores/acac/models.py`

**修改点1：Actor输入层**
```python
# 原始代码（大约在第150行）
class Actor(nn.Module):
    def __init__(self, obs_dim, action_dim, ...):
        # 原始输入只有observation
        self.input_dim = obs_dim
        
# 修改为：
class GoalConditionedActor(nn.Module):
    def __init__(self, obs_dim, action_dim, goal_dim, ...):
        # 新增goal_dim参数
        self.input_dim = obs_dim + goal_dim  # 拼接Goal向量
        self.goal_embedding = GoalEmbedding(num_goals, goal_dim)
```

**修改点2：Actor前向传播**
```python
# 原始forward（大约在第180行）
def forward(self, obs, hidden_state):
    x = self.encoder(obs)
    ...
    
# 修改为：
def forward(self, obs, goal_index, hidden_state):
    # 1. 编码observation
    obs_feat = self.encoder(obs)
    
    # 2. 嵌入goal
    goal_feat = self.goal_embedding(goal_index)
    
    # 3. 拼接
    x = torch.cat([obs_feat, goal_feat], dim=-1)
    
    # 4. 后续处理保持不变
    ...
```

### 2.2 修改Critic网络
**文件**：`acac/acac_marl/cores/acac/models.py`

**修改点1：Critic输入层**
```python
# 原始Critic（大约在第250行）
class Critic(nn.Module):
    def __init__(self, state_dim, ...):
        self.input_dim = state_dim
        
# 修改为：
class GoalConditionedCritic(nn.Module):
    def __init__(self, state_dim, num_agents, goal_dim, ...):
        # 全局状态 + 所有智能体的Goal
        self.input_dim = state_dim + num_agents * goal_dim
        self.goal_embedding = GoalEmbedding(num_goals, goal_dim)
```

**修改点2：Critic前向传播**
```python
def forward(self, global_state, all_goal_indices):
    """
    global_state: [batch, state_dim]
    all_goal_indices: [batch, num_agents]
    """
    # 1. 嵌入所有智能体的Goal
    all_goal_feats = self.goal_embedding(all_goal_indices)  # [batch, num_agents, goal_dim]
    all_goal_feats = all_goal_feats.view(batch_size, -1)    # [batch, num_agents*goal_dim]
    
    # 2. 拼接全局状态和Goal
    x = torch.cat([global_state, all_goal_feats], dim=-1)
    
    # 3. 价值估计
    value = self.value_head(x)
    return value
```

**验证点**：
- [ ] Actor能接收Goal输入
- [ ] Critic能接收多智能体Goal
- [ ] 网络维度匹配正确
- [ ] 梯度能正常反向传播

---

## 任务3：训练流程改造

### 3.1 修改经验回放Buffer
**文件**：`acac/acac_marl/cores/acac/buffer.py`

**修改点：添加Goal字段**
```python
# 原始Buffer（大约在第50行）
class Buffer:
    def __init__(self, ...):
        self.obs = []
        self.actions = []
        self.rewards = []
        ...
        
# 修改为：
class GoalConditionedBuffer:
    def __init__(self, ...):
        self.obs = []
        self.actions = []
        self.rewards = []
        self.goals = []  # 新增：存储每个时间步的Goal
        self.goal_versions = []  # 新增：Goal版本号
        ...
    
    def store(self, obs, action, reward, goal_index, ...):
        """存储时包含Goal信息"""
        self.goals.append(goal_index)
        ...
```

### 3.2 修改主算法
**文件**：`acac/acac_marl/cores/acac/acac.py`

**修改点1：初始化Goal寄存器**
```python
# 在ACAC类的__init__中添加（大约在第80行）
class ACAC:
    def __init__(self, ...):
        ...
        # 新增：Goal管理
        self.goal_space = GoalSpace(goal_dim=64)
        self.current_goals = [0] * self.n_agents  # 初始化为"Explore"
        self.goal_versions = [0] * self.n_agents
```

**修改点2：采样时传入Goal**
```python
# 原始采样（大约在第200行）
def sample_action(self, obs, agent_id):
    action = self.actor(obs)
    ...
    
# 修改为：
def sample_action(self, obs, agent_id):
    goal_index = self.current_goals[agent_id]
    action = self.actor(obs, goal_index)
    ...
```

**修改点3：更新时使用Goal**
```python
# 原始更新（大约在第350行）
def update(self, buffer):
    # 计算优势函数
    advantages = self.compute_gae(buffer)
    
    # 更新Actor
    actor_loss = self.update_actor(buffer, advantages)
    
    # 更新Critic
    critic_loss = self.update_critic(buffer)
    ...
    
# 修改为：
def update(self, buffer):
    # 从buffer中提取Goal信息
    goals = buffer.goals
    
    # 计算Goal-Conditioned优势函数
    advantages = self.compute_goal_conditioned_gae(buffer, goals)
    
    # 更新Actor（传入Goal）
    actor_loss = self.update_actor(buffer, goals, advantages)
    
    # 更新Critic（传入Goal）
    critic_loss = self.update_critic(buffer, goals)
    ...
```

### 3.3 创建模拟Goal生成器
**文件**：`pass_framework/mock_goal_generator.py`

**功能**：阶段一使用规则生成Goal，验证框架

```python
class MockGoalGenerator:
    """模拟Goal生成器（阶段一使用）"""
    def __init__(self, goal_space, switch_interval=100):
        self.goal_space = goal_space
        self.switch_interval = switch_interval
        self.step_counter = 0
    
    def generate_goals(self, num_agents, env_state=None):
        """
        简单规则：
        - 前100步：所有智能体Explore
        - 100-200步：智能体0 Focus_Chopping, 智能体1 Focus_Cooking
        - 200-300步：轮换
        """
        self.step_counter += 1
        phase = (self.step_counter // self.switch_interval) % 3
        
        if phase == 0:
            return [0] * num_agents  # Explore
        elif phase == 1:
            return [1, 2] if num_agents == 2 else [1, 2, 3]
        else:
            return [2, 1] if num_agents == 2 else [2, 3, 1]
```

**验证点**：
- [ ] Buffer能存储Goal信息
- [ ] 采样时Goal正确传入网络
- [ ] 更新时Goal参与梯度计算
- [ ] 模拟Goal生成器工作正常

---

## 任务4：创建训练脚本

### 4.1 创建PASS训练主脚本
**文件**：`scripts/pass_main.py`

```python
import argparse
from acac.acac_marl.algs import ACAC
from pass_framework.goal_space import GoalSpace
from pass_framework.mock_goal_generator import MockGoalGenerator

def main(args):
    # 1. 初始化环境
    env = make_env(args.env_name)
    
    # 2. 初始化Goal空间
    goal_space = GoalSpace(goal_dim=args.goal_dim)
    
    # 3. 初始化算法（使用Goal-Conditioned版本）
    alg = ACAC(
        obs_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        goal_dim=args.goal_dim,
        num_goals=goal_space.num_goals,
        use_goal_conditioning=True,  # 新增开关
        ...
    )
    
    # 4. 初始化模拟Goal生成器
    goal_generator = MockGoalGenerator(goal_space, switch_interval=100)
    
    # 5. 训练循环
    for episode in range(args.num_episodes):
        obs = env.reset()
        done = False
        
        while not done:
            # 生成Goal（阶段一使用规则）
            goals = goal_generator.generate_goals(env.n_agents)
            
            # 采样动作（传入Goal）
            actions = alg.sample_actions(obs, goals)
            
            # 环境交互
            next_obs, rewards, done, info = env.step(actions)
            
            # 存储经验（包含Goal）
            alg.store_transition(obs, actions, rewards, goals, ...)
            
            obs = next_obs
        
        # 更新网络
        if episode % args.update_interval == 0:
            alg.update()
        
        # 记录日志
        logger.log(episode, rewards, ...)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--env_name', type=str, default='ovcA7')
    parser.add_argument('--goal_dim', type=int, default=64)
    parser.add_argument('--num_episodes', type=int, default=5000)
    ...
    args = parser.parse_args()
    main(args)
```

### 4.2 创建参数配置
**文件**：`scripts/params/pass_params.py`

```python
def get_pass_params(args):
    """PASS框架参数配置"""
    params = get_env_params(args)  # 继承原ACAC参数
    
    # 新增PASS参数
    params.update({
        'use_goal_conditioning': True,
        'goal_dim': 64,
        'goal_switch_interval': 100,  # 阶段一固定切换
        'goal_embedding_lr': 1e-4,
        ...
    })
    
    return params
```

**验证点**：
- [ ] 训练脚本能正常运行
- [ ] Goal能正确传入训练循环
- [ ] 日志记录Goal信息

---

## 任务5：验证与测试

### 5.1 单元测试
**文件**：`tests/test_goal_conditioning.py`

```python
import pytest
import torch
from pass_framework.goal_space import GoalSpace, GoalEmbedding

def test_goal_space():
    """测试Goal空间定义"""
    goal_space = GoalSpace()
    assert goal_space.num_goals == 6
    assert goal_space.get_goal_index("Explore") == 0
    assert goal_space.get_goal_name(1) == "Focus_Chopping"

def test_goal_embedding():
    """测试Goal嵌入层"""
    embedding = GoalEmbedding(num_goals=6, goal_dim=64)
    goal_indices = torch.tensor([0, 1, 2])
    goal_feats = embedding(goal_indices)
    assert goal_feats.shape == (3, 64)

def test_actor_with_goal():
    """测试Actor接收Goal"""
    actor = GoalConditionedActor(obs_dim=100, action_dim=10, goal_dim=64, num_goals=6)
    obs = torch.randn(32, 100)
    goals = torch.randint(0, 6, (32,))
    actions = actor(obs, goals)
    assert actions.shape == (32, 10)

def test_critic_with_goals():
    """测试Critic接收多智能体Goal"""
    critic = GoalConditionedCritic(state_dim=200, num_agents=2, goal_dim=64, num_goals=6)
    state = torch.randn(32, 200)
    goals = torch.randint(0, 6, (32, 2))
    values = critic(state, goals)
    assert values.shape == (32, 1)
```

### 5.2 集成测试
**测试1：不同Goal下策略差异**
```python
# 测试脚本：tests/test_goal_effect.py
def test_goal_effect_on_policy():
    """验证不同Goal导致不同策略"""
    env = make_env('ovcA7')
    alg = ACAC(use_goal_conditioning=True, ...)
    
    obs = env.reset()
    
    # Goal 1: Focus_Chopping
    actions_chop = alg.sample_actions(obs, goals=[1, 1])
    
    # Goal 2: Focus_Delivery
    actions_deliver = alg.sample_actions(obs, goals=[3, 3])
    
    # 验证动作分布有显著差异
    assert not torch.allclose(actions_chop, actions_deliver, atol=0.1)
```

**测试2：训练收敛性**
```bash
# 运行短期训练，验证能收敛
python scripts/pass_main.py --env_name=ovcA7 --num_episodes=500 --seed=0
```

**验证点**：
- [ ] 所有单元测试通过
- [ ] 不同Goal下策略有差异
- [ ] 训练能正常收敛
- [ ] 性能不低于原ACAC

---

## 任务6：消融实验

### 6.1 实验设计
**实验1：Goal维度影响**
- 测试goal_dim = [32, 64, 128]
- 对比训练速度和最终性能

**实验2：Goal切换频率**
- 测试switch_interval = [50, 100, 200]
- 观察智能体适应速度

**实验3：Goal空间大小**
- 测试3个Goal vs 6个Goal
- 验证Goal粒度影响

### 6.2 评估指标
- 训练收敛速度（达到baseline 80%性能的步数）
- 最终性能（平均回报）
- Goal切换后的适应速度
- 不同Goal下的策略多样性

**验证点**：
- [ ] 完成至少3组消融实验
- [ ] 确定最优超参数
- [ ] 性能达到或超过原ACAC

---

## 阶段一交付清单

### 代码文件
- [x] `pass_framework/goal_space.py`
- [x] `pass_framework/mock_goal_generator.py`
- [x] `acac/acac_marl/cores/acac/models.py`（修改）
- [x] `acac/acac_marl/cores/acac/acac.py`（修改）
- [x] `acac/acac_marl/cores/acac/buffer.py`（修改）
- [x] `scripts/pass_main.py`
- [x] `scripts/params/pass_params.py`

### 测试文件
- [x] `tests/test_goal_conditioning.py`
- [x] `tests/test_goal_effect.py`

### 文档
- [x] 代码注释完整
- [x] 修改点文档
- [x] 实验结果报告

### 验证标准
- [x] 所有单元测试通过
- [x] 集成测试通过
- [x] 消融实验完成
- [x] 性能达标

---

## 常见问题与解决方案

### Q1：Goal向量维度如何选择？
A：建议从64开始，通过消融实验调整。维度过小可能表达能力不足，过大可能过拟合。

### Q2：Goal Embedding是否需要预训练？
A：阶段一不需要。让它随着RL训练一起学习，这样能更好地对齐环境物理含义。

### Q3：如何验证Goal确实影响了策略？
A：固定环境初始状态，输入不同Goal，观察动作分布的KL散度。应该显著大于0。

### Q4：训练不收敛怎么办？
A：
1. 检查Goal向量是否正确拼接
2. 降低Goal Embedding的学习率
3. 先用固定Goal训练，确保基础架构正确

---

## 下一步
完成阶段一后，进入阶段二：模拟LLM集成。
