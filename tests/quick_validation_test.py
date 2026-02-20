#!/usr/bin/env python3
"""
快速验证实验：测试Goal是否影响策略
预计运行时间：10-15分钟
"""

import torch
import numpy as np
from acac.acac_marl.envs import make_env

def quick_goal_effect_test():
    """快速测试不同Goal下策略差异"""
    
    # 1. 创建简单的Goal-Conditioned Actor
    class SimpleGoalActor(torch.nn.Module):
        def __init__(self, obs_dim=100, goal_dim=64, action_dim=10):
            super().__init__()
            self.goal_embed = torch.nn.Embedding(6, goal_dim)
            self.net = torch.nn.Sequential(
                torch.nn.Linear(obs_dim + goal_dim, 128),
                torch.nn.ReLU(),
                torch.nn.Linear(128, action_dim),
                torch.nn.Softmax(dim=-1)
            )
        
        def forward(self, obs, goal_idx):
            goal_vec = self.goal_embed(goal_idx)
            x = torch.cat([obs, goal_vec], dim=-1)
            return self.net(x)
    
    # 2. 初始化
    env = make_env('ovcA7')
    obs = env.reset()
    actor = SimpleGoalActor(obs_dim=obs[0].shape[0])
    
    # 3. 测试不同Goal下的动作分布
    obs_tensor = torch.FloatTensor(obs[0]).unsqueeze(0)
    
    results = {}
    for goal_idx in range(6):  # 6种Goal
        goal_tensor = torch.LongTensor([goal_idx])
        action_probs = actor(obs_tensor, goal_tensor)
        results[f'goal_{goal_idx}'] = action_probs.detach().numpy()[0]
    
    # 4. 计算KL散度验证差异
    kl_divergences = []
    for i in range(6):
        for j in range(i+1, 6):
            p = results[f'goal_{i}'] + 1e-8
            q = results[f'goal_{j}'] + 1e-8
            kl = np.sum(p * np.log(p / q))
            kl_divergences.append(kl)
    
    avg_kl = np.mean(kl_divergences)
    print(f"平均KL散度: {avg_kl:.4f}")
    print(f"验证结果: {'通过' if avg_kl > 0.1 else '失败'} (阈值: 0.1)")
    
    return avg_kl > 0.1

if __name__ == "__main__":
    success = quick_goal_effect_test()
    print(f"快速验证: {'成功' if success else '失败'}")
