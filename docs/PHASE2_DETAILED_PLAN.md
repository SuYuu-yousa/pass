# 阶段二：模拟LLM集成（Mock LLM Integration）

## 目标
用规则系统模拟LLM输出，实现完整的PASS框架流程，包括触发机制、价值屏蔽和反馈闭环。

## 时间安排
- 第1-3天：性能停滞检测触发器
- 第4-6天：智能Goal生成规则系统
- 第7-9天：价值屏蔽机制
- 第10-12天：反馈闭环
- 第13-14天：完整流程验证

---

## 任务1：性能停滞检测触发器

### 1.1 创建触发器模块
**文件**：`pass_framework/trigger.py`

```python
import numpy as np
from collections import deque

class PerformancePlateauTrigger:
    """性能停滞检测触发器"""
    def __init__(self, window_size=20, threshold=0.01, min_interval=50):
        """
        Args:
            window_size: 滑动窗口大小
            threshold: 性能增长阈值（低于此值触发）
            min_interval: 最小触发间隔（避免频繁触发）
        """
        self.window_size = window_size
        self.threshold = threshold
        self.min_interval = min_interval
        
        self.reward_history = deque(maxlen=window_size)
        self.last_trigger_step = 0
        self.current_step = 0
    
    def update(self, episode_reward):
        """更新奖励历史"""
        self.reward_history.append(episode_reward)
        self.current_step += 1
    
    def should_trigger(self):
        """判断是否应该触发LLM"""
        # 条件1：历史数据足够
        if len(self.reward_history) < self.window_size:
            return False
        
        # 条件2：距离上次触发足够远
        if self.current_step - self.last_trigger_step < self.min_interval:
            return False
        
        # 条件3：性能增长停滞
        rewards = np.array(self.reward_history)
        # 计算最近window_size个episode的平均增长率
        growth_rate = self._compute_growth_rate(rewards)
        
        if growth_rate < self.threshold:
            self.last_trigger_step = self.current_step
            return True
        
        return False
    
    def _compute_growth_rate(self, rewards):
        """计算性能增长率"""
        # 方法1：简单差分
        if len(rewards) < 2:
            return 0.0
        
        # 前半段平均 vs 后半段平均
        mid = len(rewards) // 2
        first_half_mean = np.mean(rewards[:mid])
        second_half_mean = np.mean(rewards[mid:])
        
        if first_half_mean == 0:
            return 0.0
        
        growth_rate = (second_half_mean - first_half_mean) / abs(first_half_mean)
        return growth_rate
    
    def get_statistics(self):
        """获取统计信息（用于LLM输入）"""
        if len(self.reward_history) == 0:
            return {}
        
        rewards = np.array(self.reward_history)
        return {
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'min_reward': np.min(rewards),
            'max_reward': np.max(rewards),
            'recent_trend': 'stagnant' if self._compute_growth_rate(rewards) < self.threshold else 'improving'
        }
```

### 1.2 集成到训练循环
**文件**：`scripts/pass_main.py`（修改）

```python
from pass_framework.trigger import PerformancePlateauTrigger

def main(args):
    ...
    # 初始化触发器
    trigger = PerformancePlateauTrigger(
        window_size=args.trigger_window,
        threshold=args.trigger_threshold,
        min_interval=args.trigger_min_interval
    )
    
    for episode in range(args.num_episodes):
        # 训练一个episode
        episode_reward = run_episode(env, alg, ...)
        
        # 更新触发器
        trigger.update(episode_reward)
        
        # 检查是否需要触发Goal更新
        if trigger.should_trigger():
            logger.info(f"Episode {episode}: Performance plateau detected, triggering goal update")
            
            # 获取环境统计信息
            stats = trigger.get_statistics()
            env_state = get_env_state_summary(env)
            
            # 生成新Goal（阶段二使用规则）
            new_goals = goal_generator.generate_goals(
                num_agents=env.n_agents,
                stats=stats,
                env_state=env_state
            )
            
            # 更新Goal寄存器
            alg.update_goals(new_goals)
```

**验证点**：
- [ ] 触发器能正确检测性能停滞
- [ ] 触发频率合理（不过于频繁）
- [ ] 统计信息准确

---

## 任务2：智能Goal生成规则系统

### 2.1 升级Goal生成器
**文件**：`pass_framework/mock_goal_generator.py`（升级）

```python
class IntelligentMockGoalGenerator:
    """智能模拟Goal生成器（基于规则）"""
    def __init__(self, goal_space):
        self.goal_space = goal_space
        self.goal_history = []
    
    def generate_goals(self, num_agents, stats, env_state):
        """
        基于环境状态和性能统计生成Goal
        
        Args:
            num_agents: 智能体数量
            stats: 性能统计（来自trigger）
            env_state: 环境状态摘要
        
        Returns:
            goals: List[int], 每个智能体的Goal索引
        """
        # 规则1：如果平均奖励很低，让所有人Explore
        if stats['mean_reward'] < -50:
            goals = [0] * num_agents  # Explore
            reason = "Low reward, need exploration"
        
        # 规则2：如果奖励在提升但不够快，分工合作
        elif stats['recent_trend'] == 'stagnant':
            # 分析环境瓶颈
            bottleneck = self._analyze_bottleneck(env_state)
            
            if bottleneck == 'chopping':
                # 一个人切菜，一个人煮
                goals = [1, 2] if num_agents == 2 else [1, 1, 2]
                reason = "Chopping bottleneck detected"
            elif bottleneck == 'delivery':
                # 一个人准备，一个人送
                goals = [2, 3] if num_agents == 2 else [1, 2, 3]
                reason = "Delivery bottleneck detected"
            else:
                # 默认分工
                goals = [1, 2] if num_agents == 2 else [1, 2, 3]
                reason = "Default task allocation"
        
        # 规则3：如果奖励已经很高，保持当前策略
        else:
            goals = self.goal_history[-1] if self.goal_history else [0] * num_agents
            reason = "Maintaining current strategy"
        
        # 记录历史
        self.goal_history.append(goals)
        
        return {
            'goals': goals,
            'reason': reason,
            'confidence': 0.8  # 模拟LLM的置信度
        }
    
    def _analyze_bottleneck(self, env_state):
        """分析环境瓶颈（简化规则）"""
        # 这里用简单规则模拟LLM的分析能力
        # 实际可以根据env_state中的统计信息判断
        
        if 'chopped_onions' in env_state:
            if env_state['chopped_onions'] < 2:
                return 'chopping'
        
        if 'delivered_dishes' in env_state:
            if env_state['delivered_dishes'] < env_state['cooked_dishes']:
                return 'delivery'
        
        return 'balanced'
```

### 2.2 环境状态摘要
**文件**：`pass_framework/env_analyzer.py`（新建）

```python
def get_env_state_summary(env):
    """提取环境状态摘要（用于Goal生成）"""
    # 从环境中提取关键统计信息
    summary = {
        'num_agents': env.n_agents,
        'current_step': env.current_step,
        'max_steps': env.max_steps,
    }
    
    # Overcooked特定信息
    if hasattr(env, 'world_state'):
        state = env.world_state
        summary.update({
            'chopped_onions': count_chopped_onions(state),
            'cooked_dishes': count_cooked_dishes(state),
            'delivered_dishes': env.delivered_count,
            'agents_holding': [agent.held_object for agent in state.players],
        })
    
    return summary

def count_chopped_onions(state):
    """统计已切好的洋葱数量"""
    # 实现细节根据环境API
    pass

def count_cooked_dishes(state):
    """统计已煮好的菜数量"""
    pass
```

**验证点**：
- [ ] Goal生成器能根据环境状态生成合理Goal
- [ ] 不同瓶颈下生成不同Goal
- [ ] 生成的Goal有明确理由

---

## 任务3：价值屏蔽机制

### 3.1 创建价值屏蔽模块
**文件**：`pass_framework/value_shield.py`

```python
import torch
import numpy as np

class ValueShield:
    """价值屏蔽机制：过滤不合理的Goal"""
    def __init__(self, critic, threshold=-10.0, history_size=100):
        """
        Args:
            critic: Critic网络
            threshold: 价值阈值（低于此值认为Goal不合理）
            history_size: 历史价值记录大小
        """
        self.critic = critic
        self.threshold = threshold
        self.history_size = history_size
        
        self.value_history = []  # 记录(goal, value)对
    
    def evaluate_goals(self, state, proposed_goals):
        """
        评估提议的Goal是否合理
        
        Args:
            state: 当前全局状态
            proposed_goals: 提议的Goal列表 [num_agents]
        
        Returns:
            is_valid: bool, Goal是否合理
            value: float, 预估价值
            feedback: str, 反馈信息
        """
        with torch.no_grad():
            # 将state和goals转为tensor
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            goals_tensor = torch.LongTensor(proposed_goals).unsqueeze(0)
            
            # 计算价值
            value = self.critic(state_tensor, goals_tensor).item()
        
        # 记录历史
        self.value_history.append({
            'goals': proposed_goals,
            'value': value,
            'timestamp': len(self.value_history)
        })
        
        # 判断是否合理
        if value < self.threshold:
            is_valid = False
            feedback = f"Goal rejected: predicted value {value:.2f} below threshold {self.threshold}"
        else:
            is_valid = True
            feedback = f"Goal accepted: predicted value {value:.2f}"
        
        return is_valid, value, feedback
    
    def get_historical_baseline(self):
        """获取历史价值基线"""
        if len(self.value_history) == 0:
            return 0.0
        
        recent_values = [h['value'] for h in self.value_history[-self.history_size:]]
        return np.mean(recent_values)
    
    def detect_anomaly(self, current_value):
        """检测价值异常（用于触发LLM重规划）"""
        baseline = self.get_historical_baseline()
        
        if baseline == 0:
            return False
        
        # 如果当前价值显著低于历史平均
        if current_value < baseline * 0.5:
            return True
        
        return False
```

### 3.2 集成到训练循环
**文件**：`scripts/pass_main.py`（修改）

```python
from pass_framework.value_shield import ValueShield

def main(args):
    ...
    # 初始化价值屏蔽
    value_shield = ValueShield(
        critic=alg.critic,
        threshold=args.value_threshold
    )
    
    for episode in range(args.num_episodes):
        ...
        if trigger.should_trigger():
            # 生成新Goal
            goal_proposal = goal_generator.generate_goals(...)
            proposed_goals = goal_proposal['goals']
            
            # 价值屏蔽评估
            is_valid, value, feedback = value_shield.evaluate_goals(
                state=get_current_state(env),
                proposed_goals=proposed_goals
            )
            
            logger.info(f"Goal proposal: {proposed_goals}, {feedback}")
            
            if is_valid:
                # 接受Goal
                alg.update_goals(proposed_goals)
            else:
                # 拒绝Goal，保持原Goal或重新生成
                logger.warning("Goal rejected by value shield, keeping current goals")
                
                # 可选：触发重新生成
                # new_proposal = goal_generator.generate_goals(..., avoid=proposed_goals)
```

**验证点**：
- [ ] 价值屏蔽能正确评估Goal
- [ ] 不合理Goal被拒绝
- [ ] 合理Goal被接受

---

## 任务4：反馈闭环

### 4.1 创建反馈模块
**文件**：`pass_framework/feedback_loop.py`

```python
class FeedbackLoop:
    """LLM-RL反馈闭环"""
    def __init__(self, value_shield, trigger):
        self.value_shield = value_shield
        self.trigger = trigger
        self.feedback_history = []
    
    def generate_feedback_for_llm(self, episode_stats, value_stats):
        """
        生成反馈信息（用于下次LLM调用）
        
        Args:
            episode_stats: Episode统计信息
            value_stats: 价值统计信息
        
        Returns:
            feedback: dict, 反馈信息
        """
        feedback = {
            'performance': {
                'mean_reward': episode_stats['mean_reward'],
                'trend': episode_stats['recent_trend']
            },
            'value_assessment': {
                'current_value': value_stats['current_value'],
                'baseline_value': value_stats['baseline_value'],
                'is_anomaly': value_stats['is_anomaly']
            },
            'recommendation': self._generate_recommendation(episode_stats, value_stats)
        }
        
        self.feedback_history.append(feedback)
        return feedback
    
    def _generate_recommendation(self, episode_stats, value_stats):
        """生成建议"""
        if value_stats['is_anomaly']:
            return "Current goals lead to low value, consider replanning"
        elif episode_stats['recent_trend'] == 'improving':
            return "Current strategy is working, maintain or refine"
        else:
            return "Performance stagnant, try different task allocation"
    
    def should_force_replan(self):
        """判断是否需要强制重规划"""
        # 如果连续多次Goal被拒绝，强制重规划
        recent_feedback = self.feedback_history[-5:] if len(self.feedback_history) >= 5 else self.feedback_history
        
        anomaly_count = sum(1 for f in recent_feedback if f['value_assessment']['is_anomaly'])
        
        return anomaly_count >= 3
```

### 4.2 完整闭环流程
**文件**：`scripts/pass_main.py`（最终版本）

```python
from pass_framework.feedback_loop import FeedbackLoop

def main(args):
    # 初始化所有组件
    env = make_env(args.env_name)
    alg = ACAC(use_goal_conditioning=True, ...)
    goal_generator = IntelligentMockGoalGenerator(...)
    trigger = PerformancePlateauTrigger(...)
    value_shield = ValueShield(critic=alg.critic, ...)
    feedback_loop = FeedbackLoop(value_shield, trigger)
    
    for episode in range(args.num_episodes):
        # 1. 运行episode
        episode_reward, episode_stats = run_episode(env, alg)
        
        # 2. 更新触发器
        trigger.update(episode_reward)
        
        # 3. 检查是否触发Goal更新
        if trigger.should_trigger() or feedback_loop.should_force_replan():
            logger.info("=== Goal Update Triggered ===")
            
            # 3.1 收集信息
            stats = trigger.get_statistics()
            env_state = get_env_state_summary(env)
            
            # 3.2 生成Goal提议
            goal_proposal = goal_generator.generate_goals(
                num_agents=env.n_agents,
                stats=stats,
                env_state=env_state
            )
            
            # 3.3 价值屏蔽评估
            is_valid, value, feedback_msg = value_shield.evaluate_goals(
                state=get_current_state(env),
                proposed_goals=goal_proposal['goals']
            )
            
            # 3.4 决策
            if is_valid:
                alg.update_goals(goal_proposal['goals'])
                logger.info(f"Goals updated: {goal_proposal['goals']}, reason: {goal_proposal['reason']}")
            else:
                logger.warning(f"Goals rejected: {feedback_msg}")
            
            # 3.5 生成反馈（用于下次）
            value_stats = {
                'current_value': value,
                'baseline_value': value_shield.get_historical_baseline(),
                'is_anomaly': value_shield.detect_anomaly(value)
            }
            feedback = feedback_loop.generate_feedback_for_llm(stats, value_stats)
            logger.info(f"Feedback: {feedback['recommendation']}")
        
        # 4. 定期更新网络
        if episode % args.update_interval == 0:
            alg.update()
        
        # 5. 记录日志
        logger.log(episode, episode_reward, alg.current_goals, ...)
```

**验证点**：
- [ ] 完整闭环流程运行正常
- [ ] 反馈信息合理
- [ ] 强制重规划机制有效

---

## 任务5：完整流程验证

### 5.1 端到端测试
**测试脚本**：`tests/test_pass_framework.py`

```python
def test_full_pass_pipeline():
    """测试完整PASS流程"""
    # 初始化
    env = make_test_env()
    alg = ACAC(use_goal_conditioning=True, ...)
    
    # 运行100个episode
    for episode in range(100):
        run_episode(env, alg)
    
    # 验证
    assert len(alg.goal_update_history) > 0, "Goals should be updated"
    assert alg.value_shield.value_history, "Value shield should have records"
```

### 5.2 对比实验
**实验设置**：
1. Baseline: 原ACAC（无Goal）
2. PASS-Fixed: Goal-Conditioned ACAC + 固定Goal切换
3. PASS-Triggered: Goal-Conditioned ACAC + 触发式Goal更新
4. PASS-Full: 完整PASS（触发+价值屏蔽+反馈）

**评估指标**：
- 训练曲线（平均回报 vs Episode）
- Goal更新次数
- Goal被拒绝次数
- 最终性能

**验证点**：
- [ ] PASS-Full性能优于Baseline
- [ ] 触发机制减少不必要的Goal更新
- [ ] 价值屏蔽有效过滤不合理Goal

---

## 阶段二交付清单

### 新增代码文件
- [x] `pass_framework/trigger.py`
- [x] `pass_framework/value_shield.py`
- [x] `pass_framework/feedback_loop.py`
- [x] `pass_framework/env_analyzer.py`
- [x] `pass_framework/mock_goal_generator.py`（升级）
- [x] `scripts/pass_main.py`（完整版）

### 测试文件
- [x] `tests/test_trigger.py`
- [x] `tests/test_value_shield.py`
- [x] `tests/test_pass_framework.py`

### 实验结果
- [x] 对比实验报告
- [x] 消融实验结果
- [x] 可视化图表

### 验证标准
- [x] 完整流程运行无错误
- [x] 性能优于Baseline
- [x] 各模块功能正常

---

## 下一步
完成阶段二后，进入阶段三：真实LLM接入。
