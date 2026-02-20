"""
训练对比脚本：原版ACAC vs Goal-Conditioned ACAC
"""
import argparse
import os
import sys
import json
import numpy as np
import torch
import random
from datetime import datetime

PASS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PASS_DIR)

from acac.acac_marl.algs import ACAC
import gym
from acac.env import OvercookedMacEnvWrapper
from scripts.params.utils import get_env_params, make_env_name


def train_single_run(args, run_name, use_goal=False):
    """单次训练运行"""
    print(f"\n{'='*80}")
    print(f"开始训练: {run_name}")
    print(f"{'='*80}")
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # 创建环境
    env_params = get_env_params(args)
    env = gym.make(args.env_id, **env_params)
    if args.env_id.startswith("Overcooked-MA"):
        env = OvercookedMacEnvWrapper(env)
    
    # 设置必要参数
    args.env_name = make_env_name(args)
    args.save_dir = os.path.join('comparison_exp', args.env_name, run_name)
    
    # 创建所有必要的保存目录
    os.makedirs(os.path.join('data/policy_nns', args.save_dir), exist_ok=True)
    os.makedirs(os.path.join('data/train_data', args.save_dir), exist_ok=True)
    os.makedirs(os.path.join('data/performance', args.save_dir, 'ckpt'), exist_ok=True)
    
    args.use_goal_conditioned = use_goal
    if use_goal:
        args.goal_generator_type = "random"
    
    # 创建算法
    model = ACAC(env, **vars(args))
    
    # 训练
    print(f"\n开始训练 {args.total_epi} episodes...")
    model.learn()
    
    # 获取结果
    train_returns = model.envs_runner.train_returns_new[-100:] if len(model.envs_runner.train_returns_new) >= 100 else model.envs_runner.train_returns_new
    eval_returns = model.envs_runner.eval_returns_new if model.envs_runner.eval_returns_new else []
    
    results = {
        'run_name': run_name,
        'use_goal': use_goal,
        'train_returns': train_returns,
        'eval_returns': eval_returns,
        'mean_train_return': float(np.mean(train_returns)) if train_returns else 0,
        'std_train_return': float(np.std(train_returns)) if train_returns else 0,
        'mean_eval_return': float(np.mean(eval_returns)) if eval_returns else 0,
        'std_eval_return': float(np.std(eval_returns)) if eval_returns else 0,
    }
    
    print(f"\n训练完成: {run_name}")
    print(f"  平均训练回报: {results['mean_train_return']:.2f} ± {results['std_train_return']:.2f}")
    if eval_returns:
        print(f"  平均评估回报: {results['mean_eval_return']:.2f} ± {results['std_eval_return']:.2f}")
    
    return results


def compare_performance(baseline_results, goal_results):
    """对比性能"""
    print(f"\n{'='*80}")
    print("性能对比")
    print(f"{'='*80}")
    
    baseline_mean = baseline_results['mean_train_return']
    goal_mean = goal_results['mean_train_return']
    
    improvement = (goal_mean - baseline_mean) / baseline_mean * 100 if baseline_mean > 0 else 0
    
    print(f"\n训练性能:")
    print(f"  原版ACAC:           {baseline_mean:.2f} ± {baseline_results['std_train_return']:.2f}")
    print(f"  Goal-Conditioned:   {goal_mean:.2f} ± {goal_results['std_train_return']:.2f}")
    print(f"  改善:               {improvement:+.2f}%")
    
    if baseline_results['eval_returns'] and goal_results['eval_returns']:
        baseline_eval = baseline_results['mean_eval_return']
        goal_eval = goal_results['mean_eval_return']
        eval_improvement = (goal_eval - baseline_eval) / baseline_eval * 100 if baseline_eval > 0 else 0
        
        print(f"\n评估性能:")
        print(f"  原版ACAC:           {baseline_eval:.2f} ± {baseline_results['std_eval_return']:.2f}")
        print(f"  Goal-Conditioned:   {goal_eval:.2f} ± {goal_results['std_eval_return']:.2f}")
        print(f"  改善:               {eval_improvement:+.2f}%")
    
    # 统计显著性
    try:
        from scipy import stats
        if len(baseline_results['train_returns']) > 1 and len(goal_results['train_returns']) > 1:
            t_stat, p_value = stats.ttest_ind(baseline_results['train_returns'], 
                                              goal_results['train_returns'])
            print(f"\n统计显著性:")
            print(f"  t统计量: {t_stat:.4f}")
            print(f"  p值: {p_value:.4f}")
            if p_value < 0.05:
                print(f"  结论: 差异显著 (p < 0.05)")
            else:
                print(f"  结论: 差异不显著 (p >= 0.05)")
    except:
        pass
    
    return improvement


def save_results(baseline_results, goal_results, args):
    """保存结果"""
    results = {
        'baseline': baseline_results,
        'goal_conditioned': goal_results,
        'config': {
            'env_name': args.env_name,
            'total_epi': args.total_epi,
            'seed': args.seed,
            'n_env': args.n_env,
        },
        'timestamp': datetime.now().isoformat()
    }
    
    output_dir = os.path.join(PASS_DIR, 'data', 'comparison_results')
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, f'comparison_{args.env_name}_seed{args.seed}.json')
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n结果已保存到: {output_file}")


def main():
    parser = argparse.ArgumentParser()
    
    # 基本参数
    parser.add_argument('--env_name', type=str, default='ovcA7')
    parser.add_argument('--total_epi', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n_env', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--gpu', type=int, default=None)
    parser.add_argument('--duplicate', action='store_true', default=False)
    
    # 从default.json加载其他参数
    with open(os.path.join(PASS_DIR, "scripts", "params", "default.json"), "r") as f:
        default_params = json.load(f)
    
    args = parser.parse_args()
    
    # 合并默认参数
    for key, value in default_params.items():
        if not hasattr(args, key) or getattr(args, key) is None:
            setattr(args, key, value)
    
    # 设置GPU
    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        print(f"使用GPU: {args.gpu}")
    
    print(f"\n{'='*80}")
    print("训练对比实验")
    print(f"{'='*80}")
    print(f"环境: {args.env_name}")
    print(f"训练episodes: {args.total_epi}")
    print(f"随机种子: {args.seed}")
    print(f"并行环境数: {args.n_env}")
    if args.gpu is not None:
        print(f"GPU: {args.gpu}")
    
    # 训练1: 原版ACAC
    print(f"\n[1/2] 训练原版ACAC...")
    baseline_results = train_single_run(args, "Baseline_ACAC", use_goal=False)
    
    # 训练2: Goal-Conditioned ACAC
    print(f"\n[2/2] 训练Goal-Conditioned ACAC...")
    goal_results = train_single_run(args, "Goal_Conditioned_ACAC", use_goal=True)
    
    # 对比性能
    improvement = compare_performance(baseline_results, goal_results)
    
    # 保存结果
    save_results(baseline_results, goal_results, args)
    
    # 总结
    print(f"\n{'='*80}")
    print("实验总结")
    print(f"{'='*80}")
    
    if improvement > 5:
        print(f"✓ Goal-Conditioned ACAC显著优于原版 (+{improvement:.2f}%)")
    elif improvement > 0:
        print(f"⚠ Goal-Conditioned ACAC略优于原版 (+{improvement:.2f}%)")
    elif improvement > -5:
        print(f"⚠ 两者性能相近 ({improvement:+.2f}%)")
    else:
        print(f"✗ Goal-Conditioned ACAC表现较差 ({improvement:+.2f}%)")


if __name__ == '__main__':
    main()
