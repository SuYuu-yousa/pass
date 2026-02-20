"""Unit tests for Goal Space module"""

import pytest
import torch
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pass_framework.goal_space import GoalSpace, GoalEmbedding


def test_goal_space_initialization():
    """测试GoalSpace初始化"""
    goal_space = GoalSpace(goal_dim=64)
    
    assert goal_space.num_goals == 6
    assert goal_space.goal_dim == 64
    assert len(goal_space.goals) == 6


def test_goal_space_mapping():
    """测试Goal名称和索引的映射"""
    goal_space = GoalSpace()
    
    # 测试名称到索引
    assert goal_space.get_goal_index("Explore") == 0
    assert goal_space.get_goal_index("Focus_Chopping") == 1
    assert goal_space.get_goal_index("Focus_Cooking") == 2
    assert goal_space.get_goal_index("Focus_Delivery") == 3
    assert goal_space.get_goal_index("Assist_Teammate") == 4
    assert goal_space.get_goal_index("Wait") == 5
    
    # 测试索引到名称
    assert goal_space.get_goal_name(0) == "Explore"
    assert goal_space.get_goal_name(1) == "Focus_Chopping"
    assert goal_space.get_goal_name(2) == "Focus_Cooking"
    assert goal_space.get_goal_name(3) == "Focus_Delivery"
    assert goal_space.get_goal_name(4) == "Assist_Teammate"
    assert goal_space.get_goal_name(5) == "Wait"


def test_goal_space_invalid_inputs():
    """测试无效输入的错误处理"""
    goal_space = GoalSpace()
    
    # 测试无效的Goal名称
    with pytest.raises(ValueError):
        goal_space.get_goal_index("InvalidGoal")
    
    # 测试无效的Goal索引
    with pytest.raises(ValueError):
        goal_space.get_goal_name(10)
    
    with pytest.raises(ValueError):
        goal_space.get_goal_name(-1)


def test_goal_space_get_all_goals():
    """测试获取所有Goal名称"""
    goal_space = GoalSpace()
    all_goals = goal_space.get_all_goals()
    
    assert len(all_goals) == 6
    assert "Explore" in all_goals
    assert "Focus_Chopping" in all_goals


def test_goal_embedding_initialization():
    """测试GoalEmbedding初始化"""
    embedding = GoalEmbedding(num_goals=6, goal_dim=64)
    
    assert embedding.num_goals == 6
    assert embedding.goal_dim == 64
    assert isinstance(embedding.embedding, torch.nn.Embedding)


def test_goal_embedding_forward_single():
    """测试GoalEmbedding前向传播（单个智能体）"""
    embedding = GoalEmbedding(num_goals=6, goal_dim=64)
    
    # 测试单个batch
    goal_indices = torch.tensor([0, 1, 2, 3, 4, 5])
    goal_feats = embedding(goal_indices)
    
    assert goal_feats.shape == (6, 64)
    assert goal_feats.dtype == torch.float32


def test_goal_embedding_forward_multi():
    """测试GoalEmbedding前向传播（多个智能体）"""
    embedding = GoalEmbedding(num_goals=6, goal_dim=64)
    
    # 测试多智能体场景 [batch_size, num_agents]
    batch_size, num_agents = 32, 2
    goal_indices = torch.randint(0, 6, (batch_size, num_agents))
    goal_feats = embedding(goal_indices)
    
    assert goal_feats.shape == (batch_size, num_agents, 64)


def test_goal_embedding_gradient():
    """测试GoalEmbedding梯度反向传播"""
    embedding = GoalEmbedding(num_goals=6, goal_dim=64)
    
    goal_indices = torch.tensor([0, 1, 2])
    goal_feats = embedding(goal_indices)
    
    # 计算一个简单的损失
    loss = goal_feats.sum()
    loss.backward()
    
    # 验证梯度存在
    assert embedding.embedding.weight.grad is not None
    assert embedding.embedding.weight.grad.shape == (6, 64)


def test_goal_embedding_different_goals():
    """测试不同Goal产生不同的嵌入向量"""
    embedding = GoalEmbedding(num_goals=6, goal_dim=64)
    
    goal_0 = embedding(torch.tensor([0]))
    goal_1 = embedding(torch.tensor([1]))
    
    # 不同的Goal应该产生不同的嵌入向量
    assert not torch.allclose(goal_0, goal_1)


def test_integration_goal_space_and_embedding():
    """集成测试：GoalSpace和GoalEmbedding配合使用"""
    goal_space = GoalSpace(goal_dim=64)
    embedding = GoalEmbedding(num_goals=goal_space.num_goals, goal_dim=goal_space.goal_dim)
    
    # 通过名称获取索引，然后嵌入
    goal_name = "Focus_Chopping"
    goal_index = goal_space.get_goal_index(goal_name)
    goal_feat = embedding(torch.tensor([goal_index]))
    
    assert goal_feat.shape == (1, 64)


if __name__ == "__main__":
    # 运行所有测试
    pytest.main([__file__, "-v"])
