"""
PHASE1 Actor-Critic 集成验证
验证 Goal-Conditioned Actor 和 Critic 的配合使用
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import numpy as np
from pass_framework.goal_space import GoalSpace
from acac.acac_marl.cores.acac.models import GoalConditionedGRUActor, GoalConditionedGRUCritic


def test_actor_critic_integration():
    """测试 Actor 和 Critic 的集成使用"""
    print("\n" + "=" * 80)
    print("Actor-Critic 集成测试")
    print("=" * 80)
    
    # 初始化
    goal_space = GoalSpace(goal_dim=64)
    obs_dim = 100
    action_dim = 10
    n_agent = 2
    batch_size = 4
    trace_len = 5
    
    # 创建 Actor 和 Critic
    actors = [
        GoalConditionedGRUActor(
            input_dim=obs_dim,
            output_dim=action_dim,
            goal_dim=goal_space.goal_dim,
            num_goals=goal_space.num_goals
        ) for _ in range(n_agent)
    ]
    
    critic = GoalConditionedGRUCritic(
        input_dim=obs_dim,
        output_dim=1,
        goal_dim=goal_space.goal_dim,
        num_goals=goal_space.num_goals,
        n_agent=n_agent
    )
    
    print(f"\n✓ 初始化完成")
    print(f"  - {n_agent} 个 Actor")
    print(f"  - 1 个 Critic")
    print(f"  - Goal 空间: {goal_space.num_goals} 个目标")
    
    # 模拟一个 episode
    print(f"\n模拟 episode (batch_size={batch_size}, trace_len={trace_len}):")
    
    # 1. 生成观测和 Goal
    obs_list = [torch.randn(batch_size, trace_len, obs_dim) for _ in range(n_agent)]
    goal_indices = torch.randint(0, goal_space.num_goals, (batch_size, trace_len, n_agent))
    
    print(f"  1. 生成观测和Goal")
    print(f"     - 观测shape: {obs_list[0].shape} × {n_agent}")
    print(f"     - Goal shape: {goal_indices.shape}")
    
    # 2. Actor 采样动作
    actions_list = []
    action_logits_list = []
    h_actors = [None] * n_agent
    
    for agent_idx in range(n_agent):
        obs = obs_list[agent_idx]
        goals = goal_indices[:, :, agent_idx]
        action_logits, h = actors[agent_idx](obs, goals, h=h_actors[agent_idx])
        actions = torch.multinomial(torch.exp(action_logits.reshape(-1, action_dim)), 1).reshape(batch_size, trace_len)
        
        actions_list.append(actions)
        action_logits_list.append(action_logits)
        h_actors[agent_idx] = h
    
    print(f"  2. Actor采样动作")
    print(f"     - 动作shape: {actions_list[0].shape} × {n_agent}")
    
    # 3. Critic 评估价值
    x = torch.cat(obs_list, dim=-1)  # [batch, trace_len, n_agent * obs_dim]
    v = torch.ones(batch_size, trace_len, n_agent)
    state_value, h_critic = critic(x, v, goal_indices)
    
    print(f"  3. Critic评估价值")
    print(f"     - 价值shape: {state_value.shape}")
    print(f"     - 平均价值: {state_value.mean().item():.4f}")
    
    # 4. 计算损失并反向传播
    # Actor loss (简化的策略梯度)
    rewards = torch.randn(batch_size, trace_len, 1)
    advantages = rewards - state_value.detach()
    
    actor_losses = []
    for agent_idx in range(n_agent):
        action_logits = action_logits_list[agent_idx]
        actions = actions_list[agent_idx]
        log_probs = action_logits.gather(-1, actions.unsqueeze(-1))
        actor_loss = -(log_probs * advantages).mean()
        actor_losses.append(actor_loss)
    
    total_actor_loss = sum(actor_losses)
    
    # Critic loss
    target_value = rewards + 0.99 * torch.randn(batch_size, trace_len, 1)
    critic_loss = nn.MSELoss()(state_value, target_value)
    
    print(f"  4. 计算损失")
    print(f"     - Actor loss: {total_actor_loss.item():.4f}")
    print(f"     - Critic loss: {critic_loss.item():.4f}")
    
    # 5. 反向传播
    total_actor_loss.backward()
    critic_loss.backward()
    
    # 检查梯度
    actor_grad_norms = []
    for agent_idx, actor in enumerate(actors):
        grad_norm = sum(p.grad.norm().item() for p in actor.parameters() if p.grad is not None)
        actor_grad_norms.append(grad_norm)
    
    critic_grad_norm = sum(
        p.grad.norm().item() 
        for n, p in critic.named_parameters() 
        if p.grad is not None and 'wte' not in n
    )
    
    print(f"  5. 反向传播")
    print(f"     - Actor梯度范数: {[f'{g:.4f}' for g in actor_grad_norms]}")
    print(f"     - Critic梯度范数: {critic_grad_norm:.4f}")
    
    # 验证
    all_have_grad = all(g > 0 for g in actor_grad_norms) and critic_grad_norm > 0
    
    if all_have_grad:
        print(f"\n✓ 集成测试通过：Actor和Critic可以正常配合训练")
        return True
    else:
        print(f"\n✗ 集成测试失败：部分网络没有梯度")
        return False


def test_goal_value_shielding():
    """测试价值屏蔽机制"""
    print("\n" + "=" * 80)
    print("价值屏蔽机制测试")
    print("=" * 80)
    
    goal_space = GoalSpace(goal_dim=64)
    obs_dim = 100
    n_agent = 2
    
    critic = GoalConditionedGRUCritic(
        input_dim=obs_dim,
        output_dim=1,
        goal_dim=goal_space.goal_dim,
        num_goals=goal_space.num_goals,
        n_agent=n_agent
    )
    
    # 固定状态
    x = torch.randn(1, 1, n_agent * obs_dim)
    v = torch.ones(1, 1, n_agent)
    
    # 测试不同的 Goal 组合
    print(f"\n测试不同Goal组合的价值估计:")
    
    goal_combinations = [
        ("协作", [[[goal_space.get_goal_index("Get_Tomato"), 
                    goal_space.get_goal_index("Get_Onion")]]]),
        ("冲突", [[[goal_space.get_goal_index("Get_Tomato"), 
                    goal_space.get_goal_index("Get_Tomato")]]]),
        ("互补", [[[goal_space.get_goal_index("Chop_Ingredient"), 
                    goal_space.get_goal_index("Get_Plate")]]]),
    ]
    
    values = {}
    for name, goals in goal_combinations:
        all_goal_indices = torch.tensor(goals)
        value, _ = critic(x, v, all_goal_indices)
        values[name] = value.item()
        print(f"  {name:6s}: {value.item():8.4f}")
    
    # 验证：不同组合应该有不同的价值
    value_list = list(values.values())
    value_std = np.std(value_list)
    
    print(f"\n价值标准差: {value_std:.6f}")
    
    if value_std > 0.01:
        print(f"✓ 价值屏蔽机制有效：不同Goal组合产生不同价值")
        return True
    else:
        print(f"✗ 价值屏蔽机制无效：所有Goal组合价值相同")
        return False


def test_goal_consistency():
    """测试 Goal 在 Actor 和 Critic 之间的一致性"""
    print("\n" + "=" * 80)
    print("Goal 一致性测试")
    print("=" * 80)
    
    goal_space = GoalSpace(goal_dim=64)
    obs_dim = 100
    action_dim = 10
    n_agent = 2
    
    # 创建网络
    actor = GoalConditionedGRUActor(
        input_dim=obs_dim,
        output_dim=action_dim,
        goal_dim=goal_space.goal_dim,
        num_goals=goal_space.num_goals
    )
    
    critic = GoalConditionedGRUCritic(
        input_dim=obs_dim,
        output_dim=1,
        goal_dim=goal_space.goal_dim,
        num_goals=goal_space.num_goals,
        n_agent=n_agent
    )
    
    print(f"\n测试Goal在Actor和Critic之间的一致性:")
    
    # 测试所有 Goal
    consistency_errors = []
    for goal_name in goal_space.get_all_goals():
        goal_idx = goal_space.get_goal_index(goal_name)
        
        # Actor 使用这个 Goal
        obs = torch.randn(1, 1, obs_dim)
        goal_tensor = torch.tensor([goal_idx])
        try:
            action_logits, _ = actor(obs, goal_tensor)
            actor_ok = True
        except Exception as e:
            actor_ok = False
            consistency_errors.append(f"Actor: {goal_name} -> {str(e)}")
        
        # Critic 使用这个 Goal
        x = torch.randn(1, 1, n_agent * obs_dim)
        v = torch.ones(1, 1, n_agent)
        all_goal_indices = torch.tensor([[[goal_idx, goal_idx]]])
        try:
            state_value, _ = critic(x, v, all_goal_indices)
            critic_ok = True
        except Exception as e:
            critic_ok = False
            consistency_errors.append(f"Critic: {goal_name} -> {str(e)}")
        
        if actor_ok and critic_ok:
            print(f"  ✓ {goal_name:20s}: Actor和Critic都支持")
    
    if len(consistency_errors) == 0:
        print(f"\n✓ Goal一致性测试通过：所有Goal在Actor和Critic中都可用")
        return True
    else:
        print(f"\n✗ Goal一致性测试失败:")
        for error in consistency_errors:
            print(f"  - {error}")
        return False


def main():
    """主函数"""
    print("\n" + "=" * 80)
    print("PHASE1 Actor-Critic 集成验证")
    print("=" * 80)
    
    results = []
    
    # 测试1：Actor-Critic集成
    results.append(("Actor-Critic集成", test_actor_critic_integration()))
    
    # 测试2：价值屏蔽机制
    results.append(("价值屏蔽机制", test_goal_value_shielding()))
    
    # 测试3：Goal一致性
    results.append(("Goal一致性", test_goal_consistency()))
    
    # 总结
    print("\n" + "=" * 80)
    print("集成验证总结")
    print("=" * 80)
    
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{name:20s}: {status}")
    
    all_passed = all(r[1] for r in results)
    
    print("=" * 80)
    if all_passed:
        print("\n✓✓✓ 所有集成测试通过！✓✓✓\n")
        return 0
    else:
        print("\n✗✗✗ 部分集成测试失败！✗✗✗\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
