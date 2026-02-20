"""Goal Space Definition and Embedding Layer for PASS Framework"""

import torch
import torch.nn as nn


class GoalSpace:
    """语义目标空间定义"""
    
    def __init__(self, goal_dim=64):
        """
        初始化Goal空间（任务导向设计，对齐Overcooked宏动作）
        
        Args:
            goal_dim: Goal嵌入向量的维度
        """
        self.goals = {
            # === 基础状态 ===
            "Idle": 0,                      # 待命/观察
            
            # === 食材准备 ===
            "Get_Tomato": 1,                # 获取番茄
            "Get_Onion": 2,                 # 获取洋葱  
            "Chop_Ingredient": 3,           # 切食材（通用）
            
            # === 组装与送餐 ===
            "Get_Plate": 4,                 # 获取盘子
            "Assemble_Dish": 5,             # 组装菜品
            "Deliver_Dish": 6,              # 送餐
            
            # === 协作支援 ===
            "Assist_Chopping": 7,           # 支援切菜（拿食材到切菜台）
            "Assist_Assembly": 8,           # 支援组装（准备食材/盘子）
            "Coordinate_Delivery": 9,       # 协调送餐（避免冲突）
            
            # === 资源管理 ===
            "Clear_Counter": 10,            # 清理台面
            "Manage_Workspace": 11,         # 管理工作区
        }
        self.goal_dim = goal_dim
        self.num_goals = len(self.goals)
        
        # 创建反向映射
        self._index_to_name = {v: k for k, v in self.goals.items()}
    
    def get_goal_index(self, goal_name):
        """获取Goal索引"""
        if goal_name not in self.goals:
            raise ValueError(f"Unknown goal: {goal_name}. Available goals: {list(self.goals.keys())}")
        return self.goals[goal_name]
    
    def get_goal_name(self, goal_index):
        """获取Goal名称"""
        if goal_index not in self._index_to_name:
            raise ValueError(f"Invalid goal index: {goal_index}. Valid range: [0, {self.num_goals-1}]")
        return self._index_to_name[goal_index]
    
    def get_all_goals(self):
        """获取所有Goal名称列表"""
        return list(self.goals.keys())


class GoalEmbedding(nn.Module):
    """可学习的Goal嵌入层"""
    
    def __init__(self, num_goals, goal_dim):
        """
        初始化Goal嵌入层
        
        Args:
            num_goals: Goal的数量
            goal_dim: 嵌入向量的维度
        """
        super().__init__()
        self.num_goals = num_goals
        self.goal_dim = goal_dim
        self.embedding = nn.Embedding(num_goals, goal_dim)
    
    def forward(self, goal_indices):
        """
        前向传播
        
        Args:
            goal_indices: [batch_size] 或 [batch_size, num_agents] 的Goal索引张量
            
        Returns:
            goal_embeddings: [batch_size, goal_dim] 或 [batch_size, num_agents, goal_dim]
        """
        return self.embedding(goal_indices)
