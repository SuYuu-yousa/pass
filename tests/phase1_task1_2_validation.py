"""
PHASE1 任务1和2综合验证脚本
验证 Goal Space、Goal-Conditioned Actor 和 Goal-Conditioned Critic 的正确性
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import numpy as np
from pass_framework.goal_space import GoalSpace, GoalEmbedding
from acac.acac_marl.cores.acac.models import (
    GoalConditionedGRUActor, 
    GoalConditionedGRUCritic,
    AgentCentricGRUActor,
    AgentCentricGRUCritic
)


class ValidationReport:
    """验证报告类"""
    def __init__(self):
        self.tests = []
        self.passed = 0
        self.failed = 0
    
    def add_test(self, name, passed, details=""):
        self.tests.append({
            'name': name,
            'passed': passed,
            'details': details
        })
        if passed:
            self.passed += 1
        else:
            self.failed += 1
    
    def print_report(self):
        print("\n" + "=" * 80)
        print("PHASE1 任务1和2综合验证报告")
        print("=" * 80)
        
        for i, test in enumerate(self.tests, 1):
            status = "✓ PASS" if test['passed'] else "✗ FAIL"
            print(f"\n{i}. {test['name']}: {status}")
            if test['details']:
                print(f"   {test['details']}")
        
        print("\n" + "=" * 80)
        print(f"总计: {len(self.tests)} 个测试")
        print(f"通过: {self.passed} 个")
        print(f"失败: {self.failed} 个")
        print(f"通过率: {self.passed/len(self.tests)*100:.1f}%")
        print("=" * 80)
        
        return self.failed == 0


def test_task1_goal_space(report):
    """任务1：Goal空间验证"""
    print("\n" + "=" * 80)
    print("任务1：Goal空间验证")
    print("=" * 80)
    
    try:
        # 1.1 Goal空间定义完整性
        goal_space = GoalSpace(goal_dim=64)
        
        expected_goals = 12
        actual_goals = goal_space.num_goals
        test_passed = actual_goals == expected_goals
        report.add_test(
            "1.1 Goal空间定义完整性",
            test_passed,
            f"期望 {expected_goals} 个Goal，实际 {actual_goals} 个"
        )
        
        # 1.2 Goal语义合理性（针对Overcooked场景）
        required_goals = [
            "Idle", "Get_Tomato", "Get_Onion", "Chop_Ingredient",
            "Get_Plate", "Assemble_Dish", "Deliver_Dish",
            "Assist_Chopping", "Assist_Assembly", "Coordinate_Delivery",
            "Clear_Counter", "Manage_Workspace"
        ]
        
        all_goals = goal_space.get_all_goals()
        missing_goals = [g for g in required_goals if g not in all_goals]
        test_passed = len(missing_goals) == 0
        report.add_test(
            "1.2 Goal语义合理性（Overcooked场景）",
            test_passed,
            f"缺失的Goal: {missing_goals}" if missing_goals else "所有必需Goal都存在"
        )
        
        # 1.3 索引映射双向一致性
        mapping_errors = []
        for name in all_goals:
            idx = goal_space.get_goal_index(name)
            recovered_name = goal_space.get_goal_name(idx)
            if recovered_name != name:
                mapping_errors.append(f"{name} -> {idx} -> {recovered_name}")
        
        test_passed = len(mapping_errors) == 0
        report.add_test(
            "1.3 索引映射双向一致性",
            test_passed,
            f"映射错误: {mapping_errors}" if mapping_errors else "双向映射一致"
        )
        
        # 1.4 Goal Embedding可训练性
        embedding = GoalEmbedding(num_goals=goal_space.num_goals, goal_dim=goal_space.goal_dim)
        goal_indices = torch.randint(0, goal_space.num_goals, (8, 5))
        goal_feats = embedding(goal_indices)
        
        loss = goal_feats.sum()
        loss.backward()
        
        has_grad = embedding.embedding.weight.grad is not None
        grad_norm = embedding.embedding.weight.grad.norm().item() if has_grad else 0
        test_passed = has_grad and grad_norm > 0
        report.add_test(
            "1.4 Goal Embedding可训练性",
            test_passed,
            f"梯度范数: {grad_norm:.6f}" if has_grad else "无梯度"
        )
        
        # 1.5 不同Goal产生不同嵌入
        embedding = GoalEmbedding(num_goals=goal_space.num_goals, goal_dim=goal_space.goal_dim)
        goal_0 = embedding(torch.tensor([0]))
        goal_1 = embedding(torch.tensor([1]))
        
        similarity = torch.cosine_similarity(goal_0, goal_1, dim=-1).item()
        test_passed = not torch.allclose(goal_0, goal_1, atol=1e-3)
        report.add_test(
            "1.5 不同Goal产生不同嵌入",
            test_passed,
            f"余弦相似度: {similarity:.4f} (应该 < 1.0)"
        )
        
    except Exception as e:
        report.add_test("任务1执行", False, f"异常: {str(e)}")
        import traceback
        traceback.print_exc()


def test_task2_actor(report):
    """任务2.1：Goal-Conditioned Actor验证"""
    print("\n" + "=" * 80)
    print("任务2.1：Goal-Conditioned Actor验证")
    print("=" * 80)
    
    try:
        goal_space = GoalSpace(goal_dim=64)
        obs_dim = 100
        action_dim = 10
        
        # 2.1.1 Actor接收Goal输入
        actor = GoalConditionedGRUActor(
            input_dim=obs_dim,
            output_dim=action_dim,
            goal_dim=goal_space.goal_dim,
            num_goals=goal_space.num_goals
        )
        
        obs = torch.randn(8, 5, obs_dim)
        goal_indices = torch.randint(0, goal_space.num_goals, (8, 5))
        
        try:
            action_logits, h = actor(obs, goal_indices)
            test_passed = action_logits.shape == (8, 5, action_dim)
            report.add_test(
                "2.1.1 Actor接收Goal输入",
                test_passed,
                f"输出shape: {action_logits.shape}"
            )
        except Exception as e:
            report.add_test("2.1.1 Actor接收Goal输入", False, f"异常: {str(e)}")
        
        # 2.1.2 网络维度匹配正确性
        test_cases = [
            ((1, 1, obs_dim), (1,)),
            ((16, 10, obs_dim), (16, 10)),
            ((32, 1, obs_dim), (32,)),
        ]
        
        dimension_errors = []
        for obs_shape, goal_shape in test_cases:
            obs = torch.randn(*obs_shape)
            goals = torch.randint(0, goal_space.num_goals, goal_shape)
            try:
                action_logits, h = actor(obs, goals)
                expected_shape = (obs_shape[0], obs_shape[1], action_dim)
                if action_logits.shape != expected_shape:
                    dimension_errors.append(f"{obs_shape}, {goal_shape} -> {action_logits.shape} (期望 {expected_shape})")
            except Exception as e:
                dimension_errors.append(f"{obs_shape}, {goal_shape} -> 异常: {str(e)}")
        
        test_passed = len(dimension_errors) == 0
        report.add_test(
            "2.1.2 网络维度匹配正确性",
            test_passed,
            f"错误: {dimension_errors}" if dimension_errors else "所有维度匹配正确"
        )
        
        # 2.1.3 梯度反向传播正确性
        actor = GoalConditionedGRUActor(
            input_dim=obs_dim,
            output_dim=action_dim,
            goal_dim=goal_space.goal_dim,
            num_goals=goal_space.num_goals
        )
        
        obs = torch.randn(8, 5, obs_dim)
        goal_indices = torch.randint(0, goal_space.num_goals, (8, 5))
        action_logits, h = actor(obs, goal_indices)
        
        target_actions = torch.randint(0, action_dim, (8, 5))
        loss = nn.CrossEntropyLoss()(
            action_logits.reshape(-1, action_dim),
            target_actions.reshape(-1)
        )
        loss.backward()
        
        # 检查关键参数的梯度
        key_params = ['goal_embedding.embedding.weight', 'fc3.weight', 'fc4.weight']
        grad_info = {}
        for name, param in actor.named_parameters():
            if any(key in name for key in key_params):
                has_grad = param.grad is not None
                grad_norm = param.grad.norm().item() if has_grad else 0
                grad_info[name] = (has_grad, grad_norm)
        
        all_have_grad = all(info[0] for info in grad_info.values())
        test_passed = all_have_grad
        report.add_test(
            "2.1.3 梯度反向传播正确性",
            test_passed,
            f"关键参数梯度: {[(k, f'{v[1]:.6f}') for k, v in grad_info.items()]}"
        )
        
        # 2.1.4 不同Goal产生不同策略
        actor = GoalConditionedGRUActor(
            input_dim=obs_dim,
            output_dim=action_dim,
            goal_dim=goal_space.goal_dim,
            num_goals=goal_space.num_goals
        )
        
        obs = torch.randn(1, 1, obs_dim)
        
        action_dists = []
        for goal_idx in range(min(3, goal_space.num_goals)):
            goal = torch.tensor([goal_idx])
            action_logits, _ = actor(obs, goal, test_mode=True)
            action_dist = torch.exp(action_logits[0, 0]).detach()
            action_dists.append(action_dist)
        
        # 计算不同Goal之间的KL散度
        kl_divs = []
        for i in range(len(action_dists)):
            for j in range(i+1, len(action_dists)):
                kl = torch.sum(action_dists[i] * torch.log(action_dists[i] / (action_dists[j] + 1e-10)))
                kl_divs.append(kl.item())
        
        avg_kl = np.mean(kl_divs) if kl_divs else 0
        test_passed = avg_kl > 0.01  # KL散度应该显著大于0
        report.add_test(
            "2.1.4 不同Goal产生不同策略",
            test_passed,
            f"平均KL散度: {avg_kl:.6f} (应该 > 0.01)"
        )
        
    except Exception as e:
        report.add_test("任务2.1执行", False, f"异常: {str(e)}")
        import traceback
        traceback.print_exc()


def test_task2_critic(report):
    """任务2.2：Goal-Conditioned Critic验证"""
    print("\n" + "=" * 80)
    print("任务2.2：Goal-Conditioned Critic验证")
    print("=" * 80)
    
    try:
        goal_space = GoalSpace(goal_dim=64)
        obs_dim = 100
        n_agent = 2
        
        # 2.2.1 Critic接收多智能体Goal输入
        critic = GoalConditionedGRUCritic(
            input_dim=obs_dim,
            output_dim=1,
            goal_dim=goal_space.goal_dim,
            num_goals=goal_space.num_goals,
            n_agent=n_agent
        )
        
        x = torch.randn(8, 5, n_agent * obs_dim)
        v = torch.ones(8, 5, n_agent)
        all_goal_indices = torch.randint(0, goal_space.num_goals, (8, 5, n_agent))
        
        try:
            state_value, h = critic(x, v, all_goal_indices)
            test_passed = state_value.shape == (8, 5, 1)
            report.add_test(
                "2.2.1 Critic接收多智能体Goal输入",
                test_passed,
                f"输出shape: {state_value.shape}"
            )
        except Exception as e:
            report.add_test("2.2.1 Critic接收多智能体Goal输入", False, f"异常: {str(e)}")
        
        # 2.2.2 网络维度匹配正确性
        test_cases = [
            ((4, 3, n_agent * obs_dim), (4, 3, n_agent), (4, 3, n_agent)),
            ((16, 10, n_agent * obs_dim), (16, 10, n_agent), (16, 10, n_agent)),
        ]
        
        dimension_errors = []
        for x_shape, v_shape, goal_shape in test_cases:
            x = torch.randn(*x_shape)
            v = torch.ones(*v_shape)
            goals = torch.randint(0, goal_space.num_goals, goal_shape)
            try:
                state_value, h = critic(x, v, goals)
                expected_shape = (x_shape[0], x_shape[1], 1)
                if state_value.shape != expected_shape:
                    dimension_errors.append(f"{x_shape} -> {state_value.shape} (期望 {expected_shape})")
            except Exception as e:
                dimension_errors.append(f"{x_shape} -> 异常: {str(e)}")
        
        test_passed = len(dimension_errors) == 0
        report.add_test(
            "2.2.2 网络维度匹配正确性",
            test_passed,
            f"错误: {dimension_errors}" if dimension_errors else "所有维度匹配正确"
        )
        
        # 2.2.3 梯度反向传播正确性
        critic = GoalConditionedGRUCritic(
            input_dim=obs_dim,
            output_dim=1,
            goal_dim=goal_space.goal_dim,
            num_goals=goal_space.num_goals,
            n_agent=n_agent
        )
        
        x = torch.randn(8, 5, n_agent * obs_dim)
        v = torch.ones(8, 5, n_agent)
        all_goal_indices = torch.randint(0, goal_space.num_goals, (8, 5, n_agent))
        
        state_value, h = critic(x, v, all_goal_indices)
        target_value = torch.randn(8, 5, 1)
        loss = nn.MSELoss()(state_value, target_value)
        loss.backward()
        
        # 检查关键参数的梯度（跳过transformer的wte）
        key_params = ['goal_embedding.embedding.weight', 'value.fc.weight']
        grad_info = {}
        for name, param in critic.named_parameters():
            if 'wte' in name:  # 跳过未使用的参数
                continue
            if any(key in name for key in key_params):
                has_grad = param.grad is not None
                grad_norm = param.grad.norm().item() if has_grad else 0
                grad_info[name] = (has_grad, grad_norm)
        
        all_have_grad = all(info[0] for info in grad_info.values())
        test_passed = all_have_grad
        report.add_test(
            "2.2.3 梯度反向传播正确性",
            test_passed,
            f"关键参数梯度: {[(k, f'{v[1]:.6f}') for k, v in grad_info.items()]}"
        )
        
        # 2.2.4 不同Goal组合产生不同价值估计
        critic = GoalConditionedGRUCritic(
            input_dim=obs_dim,
            output_dim=1,
            goal_dim=goal_space.goal_dim,
            num_goals=goal_space.num_goals,
            n_agent=n_agent
        )
        
        x = torch.randn(1, 1, n_agent * obs_dim)
        v = torch.ones(1, 1, n_agent)
        
        goal_combinations = [
            [[0, 0]],
            [[1, 2]],
            [[2, 1]],
        ]
        
        values = []
        for goals in goal_combinations:
            all_goal_indices = torch.tensor([goals])
            value, _ = critic(x, v, all_goal_indices)
            values.append(value.item())
        
        # 检查是否有显著差异
        value_std = np.std(values)
        test_passed = value_std > 0.01  # 标准差应该显著大于0
        report.add_test(
            "2.2.4 不同Goal组合产生不同价值估计",
            test_passed,
            f"价值: {[f'{v:.4f}' for v in values]}, 标准差: {value_std:.6f}"
        )
        
    except Exception as e:
        report.add_test("任务2.2执行", False, f"异常: {str(e)}")
        import traceback
        traceback.print_exc()


def main():
    """主函数"""
    report = ValidationReport()
    
    print("\n" + "=" * 80)
    print("PHASE1 任务1和2综合验证")
    print("=" * 80)
    print("\n开始验证...")
    
    # 任务1验证
    test_task1_goal_space(report)
    
    # 任务2.1验证
    test_task2_actor(report)
    
    # 任务2.2验证
    test_task2_critic(report)
    
    # 打印报告
    all_passed = report.print_report()
    
    if all_passed:
        print("\n✓✓✓ 所有验证通过！PHASE1 任务1和2实现正确。✓✓✓\n")
        return 0
    else:
        print("\n✗✗✗ 部分验证失败，请检查实现。✗✗✗\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
