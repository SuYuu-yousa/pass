"""
Goal Generator for PASS Framework
根据环境状态和智能体行为生成Goal
"""
import numpy as np
from typing import List, Optional


class GoalGenerator:
    """基础Goal生成器"""
    
    def __init__(self, num_goals: int = 12, n_agent: int = 3):
        """
        Args:
            num_goals: Goal空间大小
            n_agent: 智能体数量
        """
        self.num_goals = num_goals
        self.n_agent = n_agent
    
    def generate(self, obs: List, valid: List[bool], prev_goals: List[int]) -> List[int]:
        """
        生成新的Goal
        
        Args:
            obs: 观察列表 [agent_obs, ...]
            valid: 宏动作完成标志 [bool, ...]
            prev_goals: 上一步的Goal [int, ...]
        
        Returns:
            新的Goal列表 [int, ...]
        """
        raise NotImplementedError


class StaticGoalGenerator(GoalGenerator):
    """静态Goal生成器：所有智能体使用固定Goal"""
    
    def __init__(self, goal_id: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.goal_id = goal_id
    
    def generate(self, obs, valid, prev_goals):
        return [self.goal_id] * self.n_agent


class RandomGoalGenerator(GoalGenerator):
    """随机Goal生成器：在宏动作完成时随机切换Goal"""
    
    def generate(self, obs, valid, prev_goals):
        new_goals = []
        for i in range(self.n_agent):
            if valid[i]:  # 宏动作完成，可以切换Goal
                new_goals.append(np.random.randint(0, self.num_goals))
            else:  # 宏动作未完成，保持当前Goal
                new_goals.append(prev_goals[i])
        return new_goals


class RoundRobinGoalGenerator(GoalGenerator):
    """轮询Goal生成器：按顺序循环切换Goal"""
    
    def generate(self, obs, valid, prev_goals):
        new_goals = []
        for i in range(self.n_agent):
            if valid[i]:  # 宏动作完成，切换到下一个Goal
                new_goals.append((prev_goals[i] + 1) % self.num_goals)
            else:  # 宏动作未完成，保持当前Goal
                new_goals.append(prev_goals[i])
        return new_goals


class ObservationBasedGoalGenerator(GoalGenerator):
    """基于观察的Goal生成器：根据观察特征选择Goal"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 简单的启发式规则：根据观察的某些特征选择Goal
        # 这里使用占位符实现，实际应该根据具体环境设计
    
    def generate(self, obs, valid, prev_goals):
        new_goals = []
        for i in range(self.n_agent):
            if valid[i]:  # 宏动作完成，根据观察选择新Goal
                # 简单启发式：根据观察向量的均值选择Goal
                if hasattr(obs[i], 'mean'):
                    obs_mean = float(obs[i].mean())
                    # 将观察均值映射到Goal空间
                    goal_id = int(abs(obs_mean * 10)) % self.num_goals
                else:
                    goal_id = prev_goals[i]  # 无法处理时保持不变
                new_goals.append(goal_id)
            else:  # 宏动作未完成，保持当前Goal
                new_goals.append(prev_goals[i])
        return new_goals


def create_goal_generator(generator_type: str = "static", **kwargs) -> GoalGenerator:
    """
    工厂函数：创建Goal生成器
    
    Args:
        generator_type: 生成器类型
            - "static": 静态Goal
            - "random": 随机Goal
            - "round_robin": 轮询Goal
            - "observation": 基于观察的Goal
        **kwargs: 传递给生成器的参数
    
    Returns:
        GoalGenerator实例
    """
    generators = {
        "static": StaticGoalGenerator,
        "random": RandomGoalGenerator,
        "round_robin": RoundRobinGoalGenerator,
        "observation": ObservationBasedGoalGenerator,
    }
    
    if generator_type not in generators:
        raise ValueError(f"Unknown generator type: {generator_type}. "
                        f"Available: {list(generators.keys())}")
    
    return generators[generator_type](**kwargs)
