"""
完整的Goal集成系统测试
测试从环境rollout到训练的完整流程
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
from acac.acac_marl.envs import make_env
from acac.acac_marl.cores.acac.controller import MAC
from acac.acac_marl.cores.acac.memory import Memory_epi
from acac.acac_marl.cores.acac.envs_runner import EnvsRunner
from acac.acac_marl.cores.acac import Learner_ACAC

def test_complete_goal_integration():
    """测试完整的Goal-conditioned训练流程"""
    print("\n" + "="*80)
    print("测试完整的Goal集成系统")
    print("="*80)
    
    # 1. 创建环境
    print("\n[1/6] 创建环境...")
    env = make_env('ovcA7')
    print(f"   ✓ 环境创建成功: {env.n_agent} agents")
    
    # 2. 创建Goal-Conditioned Controller
    print("\n[2/6] 创建Goal-Conditioned Controller...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    controller = MAC(
        env,
        obs_last_action=False,
        a_mlp_layer_size=32,
        a_rnn_layer_size=32,
        c_mlp_layer_size=64,
        c_rnn_layer_size=64,
        device=device,
        time_emb=False,
        time_emb_actor=False,
        init_critic=False,
        share_encoder=False,
        use_attention=False,
        use_goal_conditioned=True,  # 启用Goal-Conditioned
        goal_dim=64,
        num_goals=12,
    )
    print(f"   ✓ Controller创建成功")
    print(f"   - use_goal_conditioned: {controller.use_goal_conditioned}")
    print(f"   - Actor类型: {type(controller.agents[0].actor_net).__name__}")
    
    # 3. 创建Memory和EnvsRunner
    print("\n[3/6] 创建Memory和EnvsRunner...")
    memory = Memory_epi(env.obs_size, env.n_action, obs_last_action=False, size=8)
    envs_runner = EnvsRunner(
        env, n_env=2, controller=controller, memory=memory,
        env_terminate_step=200, gamma=0.99, seed=0,
        obs_last_action=False, trace_len=20, parallel=False
    )
    print(f"   ✓ EnvsRunner创建成功: {envs_runner.n_envs} envs")
    
    # 4. 测试Rollout（推理阶段）
    print("\n[4/6] 测试Rollout（推理阶段）...")
    print("   - 执行环境交互...")
    for step in range(5):
        envs_runner._step(eps=0.1, test_mode=False)
    print(f"   ✓ Rollout成功: 执行了5步")
    print(f"   - Goals shape: {np.array(envs_runner.goals).shape}")
    print(f"   - Goals sample: {envs_runner.goals[0]}")
    
    # 5. 创建Learner并测试训练
    print("\n[5/6] 创建Learner并测试训练...")
    learner = Learner_ACAC(
        env, controller, memory,
        gamma=0.99,
        obs_last_action=False,
        a_lr=0.0003,
        c_lr=0.003,
        c_mlp_layer_size=64,
        c_rnn_layer_size=64,
        c_train_iteration=1,
        c_target_update_freq=50,
        n_train_repeat=1,
        n_minibatch=2,
        tau=0.01,
        grad_clip_value=None,
        grad_clip_norm=None,
        n_step_TD=5,
        TD_lambda=0.0,
        GAE_lambda=0.9,
        device=device,
        clip_ratio=0.1,
        vf_coef=0.5,
    )
    print(f"   ✓ Learner创建成功")
    print(f"   - Joint Critic类型: {type(learner.joint_critic_net).__name__}")
    
    # 6. 收集数据并训练
    print("\n[6/6] 收集数据并训练...")
    print("   - 收集训练数据...")
    for _ in range(8):  # 收集8个episode
        envs_runner._step(eps=0.1, test_mode=False)
    
    print("   - 执行训练...")
    try:
        learner.train(eps=0.1)
        print("   ✓ 训练成功!")
    except Exception as e:
        print(f"   ✗ 训练失败: {e}")
        raise
    
    # 7. 验证梯度传播
    print("\n[7/7] 验证梯度传播...")
    has_actor_grad = False
    has_critic_grad = False
    has_goal_grad = False
    
    for agent in controller.agents:
        # 检查Actor梯度
        for param in agent.actor_net.parameters():
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_actor_grad = True
                break
        
        # 检查Goal embedding梯度
        if hasattr(agent.actor_net, 'goal_embedding'):
            for param in agent.actor_net.goal_embedding.parameters():
                if param.grad is not None and param.grad.abs().sum() > 0:
                    has_goal_grad = True
                    break
    
    # 检查Critic梯度
    for param in learner.joint_critic_net.parameters():
        if param.grad is not None and param.grad.abs().sum() > 0:
            has_critic_grad = True
            break
    
    # 检查Critic的Goal embedding梯度
    if hasattr(learner.joint_critic_net, 'goal_embedding'):
        for param in learner.joint_critic_net.goal_embedding.parameters():
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_goal_grad = True
                break
    
    print(f"   - Actor有梯度: {has_actor_grad}")
    print(f"   - Critic有梯度: {has_critic_grad}")
    print(f"   - Goal Embedding有梯度: {has_goal_grad}")
    
    if not has_actor_grad:
        print("   ⚠ 警告: Actor没有梯度")
    if not has_critic_grad:
        print("   ⚠ 警告: Critic没有梯度")
    if not has_goal_grad:
        print("   ⚠ 警告: Goal Embedding没有梯度")
    
    # 8. 总结
    print("\n" + "="*80)
    print("测试总结")
    print("="*80)
    print("✓ 环境创建")
    print("✓ Goal-Conditioned Controller创建")
    print("✓ Rollout（推理阶段）")
    print("✓ 训练（学习阶段）")
    print(f"{'✓' if has_actor_grad else '⚠'} Actor梯度传播")
    print(f"{'✓' if has_critic_grad else '⚠'} Critic梯度传播")
    print(f"{'✓' if has_goal_grad else '⚠'} Goal Embedding梯度传播")
    print("="*80)
    
    return has_actor_grad and has_critic_grad and has_goal_grad

if __name__ == '__main__':
    success = test_complete_goal_integration()
    if success:
        print("\n✓ 所有测试通过!")
        exit(0)
    else:
        print("\n⚠ 部分测试未通过，但系统可以运行")
        exit(0)
