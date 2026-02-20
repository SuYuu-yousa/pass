"""
端到端评估测试
测试Goal-Conditioned ACAC的完整功能、性能和合理性
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
from collections import defaultdict


def test_1_goal_policy_diversity():
    """测试1: Goal对策略的影响 - 不同Goal应产生不同策略"""
    print("\n" + "="*80)
    print("测试1: Goal策略多样性")
    print("="*80)
    
    from acac.acac_marl.cores.acac.controller import MAC
    
    # 创建mock环境
    class MockEnv:
        n_agent = 2
        obs_size = [50, 50]
        n_action = [10, 10]
    
    env = MockEnv()
    
    # 创建Goal-Conditioned Controller
    controller = MAC(
        env, obs_last_action=False,
        a_mlp_layer_size=[32, 32], a_rnn_layer_size=32,
        c_mlp_layer_size=[32, 32], c_rnn_layer_size=32,
        device='cpu', init_critic=False,
        use_goal_conditioned=True,
        goal_dim=32,
        num_goals=6
    )
    
    # 固定观察
    obs = torch.randn(1, 1, 50)
    
    # 测试不同Goal下的动作分布
    action_logits_by_goal = {}
    for goal_id in range(6):
        goal_idx = torch.tensor([goal_id], dtype=torch.long)
        logits, _ = controller.agents[0].actor_net(obs, goal_idx)
        action_logits_by_goal[goal_id] = logits.detach()
    
    # 计算KL散度
    kl_divergences = []
    for i in range(6):
        for j in range(i+1, 6):
            p = torch.softmax(action_logits_by_goal[i], dim=-1).squeeze()
            q = torch.softmax(action_logits_by_goal[j], dim=-1).squeeze()
            kl = torch.sum(p * torch.log((p + 1e-8) / (q + 1e-8)))
            kl_divergences.append(kl.item())
    
    avg_kl = np.mean(kl_divergences)
    max_kl = np.max(kl_divergences)
    min_kl = np.min(kl_divergences)
    
    print(f"\n   KL散度统计:")
    print(f"   - 平均KL散度: {avg_kl:.4f}")
    print(f"   - 最大KL散度: {max_kl:.4f}")
    print(f"   - 最小KL散度: {min_kl:.4f}")
    print(f"   - 目标阈值: > 0.1")
    
    # 评估标准：平均KL散度应该 > 0.1
    if avg_kl > 0.1:
        print(f"   ✓ 通过: 不同Goal产生显著不同的策略")
        return True, {"avg_kl": avg_kl, "max_kl": max_kl}
    else:
        print(f"   ✗ 失败: Goal对策略影响不足")
        return False, {"avg_kl": avg_kl, "max_kl": max_kl}


def test_2_goal_gradient_flow():
    """测试2: Goal梯度传播 - Goal embedding应该有梯度"""
    print("\n" + "="*80)
    print("测试2: Goal梯度传播")
    print("="*80)
    
    from acac.acac_marl.cores.acac.controller import MAC
    from acac.acac_marl.cores.acac import Learner_ACAC
    from acac.acac_marl.cores.acac.memory import Memory_epi
    
    # 创建mock环境
    class MockEnv:
        n_agent = 2
        obs_size = [50, 50]
        n_action = [10, 10]
    
    env = MockEnv()
    
    # 创建controller和learner
    controller = MAC(
        env, obs_last_action=False,
        a_mlp_layer_size=[32, 32], a_rnn_layer_size=32,
        c_mlp_layer_size=[32, 32], c_rnn_layer_size=32,
        device='cpu', init_critic=False,
        use_goal_conditioned=True,
        goal_dim=32,
        num_goals=6
    )
    
    memory = Memory_epi(env.obs_size, env.n_action, obs_last_action=False, size=10)
    
    learner = Learner_ACAC(
        env, controller, memory,
        gamma=0.99, obs_last_action=False,
        a_lr=0.001, c_lr=0.001,
        c_mlp_layer_size=[32, 32], c_rnn_layer_size=32,
        device='cpu'
    )
    
    # 创建模拟数据
    batch_size = 4
    trace_len = 5
    obs = torch.randn(batch_size, trace_len, 50)
    goals = torch.randint(0, 6, (batch_size, trace_len))
    
    # Actor forward
    actor = controller.agents[0].actor_net
    logits, _ = actor(obs, goals)
    
    # 计算损失
    loss = logits.mean()
    loss.backward()
    
    # 检查Goal embedding梯度
    has_actor_goal_grad = False
    has_critic_goal_grad = False
    
    if hasattr(actor, 'goal_embedding'):
        for param in actor.goal_embedding.parameters():
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_actor_goal_grad = True
                print(f"   ✓ Actor Goal Embedding有梯度: {param.grad.abs().mean():.6f}")
                break
    
    if hasattr(learner.joint_critic_net, 'goal_embedding'):
        for param in learner.joint_critic_net.goal_embedding.parameters():
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_critic_goal_grad = True
                print(f"   ✓ Critic Goal Embedding有梯度: {param.grad.abs().mean():.6f}")
                break
    
    success = has_actor_goal_grad and has_critic_goal_grad
    
    if success:
        print(f"   ✓ 通过: Goal梯度正常传播")
    else:
        print(f"   ⚠ 警告: 部分Goal梯度缺失")
        if not has_actor_goal_grad:
            print(f"      - Actor Goal Embedding无梯度")
        if not has_critic_goal_grad:
            print(f"      - Critic Goal Embedding无梯度")
    
    return success, {
        "actor_goal_grad": has_actor_goal_grad,
        "critic_goal_grad": has_critic_goal_grad
    }


def test_3_goal_generator_semantics():
    """测试3: Goal生成器语义合理性 - Goal只在宏动作完成时更新"""
    print("\n" + "="*80)
    print("测试3: Goal生成器语义合理性")
    print("="*80)
    
    from pass_framework.goal_generator import RandomGoalGenerator
    
    generator = RandomGoalGenerator(num_goals=6, n_agent=3)
    
    # 模拟场景
    obs = [np.random.randn(50) for _ in range(3)]
    prev_goals = [0, 1, 2]
    
    # 测试1: valid=False时Goal应保持不变
    valid = [False, False, False]
    new_goals = generator.generate(obs, valid, prev_goals)
    
    unchanged = all(new_goals[i] == prev_goals[i] for i in range(3))
    print(f"\n   测试1: 宏动作未完成时Goal保持不变")
    print(f"   - 输入: valid={valid}, prev_goals={prev_goals}")
    print(f"   - 输出: new_goals={new_goals}")
    print(f"   - 结果: {'✓ 通过' if unchanged else '✗ 失败'}")
    
    # 测试2: valid=True时Goal可以改变
    valid = [True, True, True]
    new_goals = generator.generate(obs, valid, prev_goals)
    
    print(f"\n   测试2: 宏动作完成时Goal可以更新")
    print(f"   - 输入: valid={valid}, prev_goals={prev_goals}")
    print(f"   - 输出: new_goals={new_goals}")
    print(f"   - 结果: ✓ Goal已更新")
    
    # 测试3: 混合场景
    valid = [True, False, True]
    new_goals = generator.generate(obs, valid, prev_goals)
    
    correct = (new_goals[1] == prev_goals[1])  # agent 1应保持不变
    print(f"\n   测试3: 混合场景（部分完成）")
    print(f"   - 输入: valid={valid}, prev_goals={prev_goals}")
    print(f"   - 输出: new_goals={new_goals}")
    print(f"   - Agent 1保持不变: {'✓ 通过' if correct else '✗ 失败'}")
    
    success = unchanged and correct
    
    if success:
        print(f"\n   ✓ 通过: Goal生成器语义正确")
    else:
        print(f"\n   ✗ 失败: Goal生成器语义不正确")
    
    return success, {"semantic_correct": success}


def test_4_system_integration():
    """测试4: 系统集成 - 完整数据流测试"""
    print("\n" + "="*80)
    print("测试4: 系统集成测试")
    print("="*80)
    
    from acac.acac_marl.cores.acac.controller import MAC
    from acac.acac_marl.cores.acac.memory import Memory_epi
    from pass_framework.goal_generator import StaticGoalGenerator
    
    # 创建mock环境
    class MockEnv:
        n_agent = 2
        obs_size = [50, 50]
        n_action = [10, 10]
    
    env = MockEnv()
    
    # 创建组件
    print("\n   [1/4] 创建Controller...")
    controller = MAC(
        env, obs_last_action=False,
        a_mlp_layer_size=[32, 32], a_rnn_layer_size=32,
        c_mlp_layer_size=[32, 32], c_rnn_layer_size=32,
        device='cpu', init_critic=False,
        use_goal_conditioned=True,
        goal_dim=32,
        num_goals=6
    )
    print("      ✓ Controller创建成功")
    
    print("\n   [2/4] 创建Goal生成器...")
    goal_generator = StaticGoalGenerator(goal_id=2, num_goals=6, n_agent=2)
    print("      ✓ Goal生成器创建成功")
    
    print("\n   [3/4] 模拟推理流程...")
    # 模拟环境状态
    obs_history = torch.randn(1, 2, 1, 50)  # [n_envs, n_agent, seq_len, obs_dim]
    h_states = torch.zeros(1, 2, 32)  # [n_envs, n_agent, hidden_dim]
    valids = [[True, True]]
    avail_actions = [[torch.ones(10), torch.ones(10)]]
    
    # 生成Goal
    obs_list = [np.random.randn(50) for _ in range(2)]
    goals = [goal_generator.generate(obs_list, [True, True], [0, 0])]
    
    # 调用select_action
    try:
        actions, new_h_states = controller.select_action(
            None, h_states, valids, avail_actions,
            eps=0.1, test_mode=False,
            obs_history=obs_history,
            attn_mask=None,
            time_seq=None,
            goals=goals
        )
        print(f"      ✓ select_action成功")
        print(f"      - Goals: {goals}")
        print(f"      - Actions: {actions}")
    except Exception as e:
        print(f"      ✗ select_action失败: {e}")
        return False, {"error": str(e)}
    
    print("\n   [4/4] 验证数据流...")
    # 验证actions格式
    assert len(actions) == 1, "应该有1个环境"
    assert len(actions[0]) == 2, "应该有2个智能体"
    print(f"      ✓ 数据流正确")
    
    print(f"\n   ✓ 通过: 系统集成正常")
    return True, {"integration_success": True}


def test_5_backward_compatibility():
    """测试5: 向后兼容性 - 不使用Goal时应该正常工作"""
    print("\n" + "="*80)
    print("测试5: 向后兼容性")
    print("="*80)
    
    from acac.acac_marl.cores.acac.controller import MAC
    
    # 创建mock环境
    class MockEnv:
        n_agent = 2
        obs_size = [50, 50]
        n_action = [10, 10]
    
    env = MockEnv()
    
    # 测试1: use_goal_conditioned=False
    print("\n   测试1: 创建非Goal-Conditioned Controller...")
    try:
        controller_normal = MAC(
            env, obs_last_action=False,
            a_mlp_layer_size=[32, 32], a_rnn_layer_size=32,
            c_mlp_layer_size=[32, 32], c_rnn_layer_size=32,
            device='cpu', init_critic=False,
            use_goal_conditioned=False
        )
        actor_type = type(controller_normal.agents[0].actor_net).__name__
        print(f"      ✓ 创建成功，Actor类型: {actor_type}")
        assert "AgentCentricGRUActor" in actor_type
    except Exception as e:
        print(f"      ✗ 创建失败: {e}")
        return False, {"error": str(e)}
    
    # 测试2: 不传递goals参数
    print("\n   测试2: select_action不传递goals...")
    obs_history = torch.randn(1, 2, 1, 50)
    h_states = torch.zeros(1, 2, 32)
    valids = [[True, True]]
    avail_actions = [[torch.ones(10), torch.ones(10)]]
    
    try:
        actions, _ = controller_normal.select_action(
            None, h_states, valids, avail_actions,
            eps=0.1, test_mode=False,
            obs_history=obs_history,
            attn_mask=None,
            time_seq=None,
            goals=None  # 不传递goals
        )
        print(f"      ✓ select_action成功（无goals）")
    except Exception as e:
        print(f"      ✗ select_action失败: {e}")
        return False, {"error": str(e)}
    
    print(f"\n   ✓ 通过: 向后兼容性正常")
    return True, {"backward_compatible": True}


def test_6_performance_overhead():
    """测试6: 性能开销 - Goal-Conditioned版本的额外开销"""
    print("\n" + "="*80)
    print("测试6: 性能开销评估")
    print("="*80)
    
    import time
    from acac.acac_marl.cores.acac.controller import MAC
    
    # 创建mock环境
    class MockEnv:
        n_agent = 2
        obs_size = [50, 50]
        n_action = [10, 10]
    
    env = MockEnv()
    
    # 创建两个版本的controller
    print("\n   创建Controller...")
    controller_normal = MAC(
        env, obs_last_action=False,
        a_mlp_layer_size=[32, 32], a_rnn_layer_size=32,
        device='cpu', init_critic=False,
        use_goal_conditioned=False
    )
    
    controller_goal = MAC(
        env, obs_last_action=False,
        a_mlp_layer_size=[32, 32], a_rnn_layer_size=32,
        device='cpu', init_critic=False,
        use_goal_conditioned=True,
        goal_dim=32,
        num_goals=6
    )
    
    # 准备测试数据
    obs = torch.randn(32, 1, 50)
    goals = torch.randint(0, 6, (32,))
    
    # 测试推理速度
    n_iterations = 100
    
    print(f"\n   测试推理速度（{n_iterations}次迭代）...")
    
    # 普通版本
    start = time.time()
    for _ in range(n_iterations):
        _ = controller_normal.agents[0].actor_net(obs)
    time_normal = time.time() - start
    
    # Goal版本
    start = time.time()
    for _ in range(n_iterations):
        _ = controller_goal.agents[0].actor_net(obs, goals)
    time_goal = time.time() - start
    
    overhead = (time_goal - time_normal) / time_normal * 100
    
    print(f"   - 普通版本: {time_normal:.4f}s")
    print(f"   - Goal版本: {time_goal:.4f}s")
    print(f"   - 额外开销: {overhead:.2f}%")
    print(f"   - 目标: < 20%")
    
    # 测试内存使用
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters())
    
    params_normal = count_parameters(controller_normal.agents[0].actor_net)
    params_goal = count_parameters(controller_goal.agents[0].actor_net)
    memory_overhead = (params_goal - params_normal) / params_normal * 100
    
    print(f"\n   内存使用:")
    print(f"   - 普通版本参数: {params_normal:,}")
    print(f"   - Goal版本参数: {params_goal:,}")
    print(f"   - 额外参数: {memory_overhead:.2f}%")
    print(f"   - 目标: < 20%")
    
    success = overhead < 20 and memory_overhead < 20
    
    if success:
        print(f"\n   ✓ 通过: 性能开销在可接受范围内")
    else:
        print(f"\n   ⚠ 警告: 性能开销较大")
    
    return success, {
        "time_overhead": overhead,
        "memory_overhead": memory_overhead
    }


def generate_evaluation_report(results):
    """生成评估报告"""
    print("\n" + "="*80)
    print("评估报告")
    print("="*80)
    
    total_tests = len(results)
    passed_tests = sum(1 for success, _ in results.values() if success)
    
    print(f"\n总体结果: {passed_tests}/{total_tests} 测试通过")
    print("\n详细结果:")
    
    for test_name, (success, metrics) in results.items():
        status = "✓ 通过" if success else "✗ 失败"
        print(f"\n{test_name}: {status}")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"  - {key}: {value:.4f}")
            else:
                print(f"  - {key}: {value}")
    
    # 关键指标总结
    print("\n" + "="*80)
    print("关键指标总结")
    print("="*80)
    
    if "测试1" in results:
        _, metrics = results["测试1"]
        print(f"\n策略多样性:")
        print(f"  - 平均KL散度: {metrics.get('avg_kl', 0):.4f} (目标: > 0.1)")
    
    if "测试2" in results:
        _, metrics = results["测试2"]
        print(f"\n梯度传播:")
        print(f"  - Actor Goal梯度: {'✓' if metrics.get('actor_goal_grad') else '✗'}")
        print(f"  - Critic Goal梯度: {'✓' if metrics.get('critic_goal_grad') else '✗'}")
    
    if "测试6" in results:
        _, metrics = results["测试6"]
        print(f"\n性能开销:")
        print(f"  - 时间开销: {metrics.get('time_overhead', 0):.2f}% (目标: < 20%)")
        print(f"  - 内存开销: {metrics.get('memory_overhead', 0):.2f}% (目标: < 20%)")
    
    # 最终评估
    print("\n" + "="*80)
    print("最终评估")
    print("="*80)
    
    if passed_tests == total_tests:
        print("\n✓ 所有测试通过！Goal-Conditioned ACAC功能完整且性能良好。")
        print("\n建议:")
        print("  1. 可以进行完整训练实验")
        print("  2. 对比带Goal和不带Goal的性能")
        print("  3. 进行消融实验验证各模块贡献")
    elif passed_tests >= total_tests * 0.8:
        print("\n⚠ 大部分测试通过，但存在一些问题。")
        print("\n建议:")
        print("  1. 修复失败的测试")
        print("  2. 进行小规模训练验证")
    else:
        print("\n✗ 多个测试失败，需要修复。")
        print("\n建议:")
        print("  1. 优先修复核心功能测试")
        print("  2. 检查Goal集成是否正确")
    
    return passed_tests == total_tests


def main():
    """运行所有测试"""
    print("\n" + "="*80)
    print("Goal-Conditioned ACAC 端到端评估")
    print("="*80)
    
    results = {}
    
    # 运行所有测试
    tests = [
        ("测试1", test_1_goal_policy_diversity),
        ("测试2", test_2_goal_gradient_flow),
        ("测试3", test_3_goal_generator_semantics),
        ("测试4", test_4_system_integration),
        ("测试5", test_5_backward_compatibility),
        ("测试6", test_6_performance_overhead),
    ]
    
    for test_name, test_func in tests:
        try:
            success, metrics = test_func()
            results[test_name] = (success, metrics)
        except Exception as e:
            print(f"\n✗ {test_name}异常: {e}")
            import traceback
            traceback.print_exc()
            results[test_name] = (False, {"error": str(e)})
    
    # 生成报告
    all_passed = generate_evaluation_report(results)
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    exit(main())
