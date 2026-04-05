#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据可视化脚本
根据generation数据生成多种可视化图表
"""

import json
import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

# 设置图表样式
plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')

def load_generation_data(results_dir):
    """加载所有generation的数据"""
    data = {}
    results_path = Path(results_dir)
    
    # 查找所有generation目录
    for gen_num in range(1, 6):  # generation 1-5
        gen_dir = results_path / f"generation_{gen_num}"
        data_file = gen_dir / f"generation_{gen_num}_data.json"
        
        if data_file.exists():
            try:
                with open(data_file, 'r', encoding='utf-8') as f:
                    gen_data = json.load(f)
                    data[gen_num] = gen_data
                    print(f"✓ 加载 generation {gen_num} 数据")
            except Exception as e:
                print(f"✗ 无法读取 {data_file}: {e}")
    
    return data

def create_performance_trend(generation_data, output_dir):
    """创建性能趋势图"""
    generations = sorted(generation_data.keys())
    performances = [generation_data[g]['performance'] for g in generations]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(generations, performances, marker='o', linewidth=2, markersize=8, 
            color='#2E86AB', label='Performance')
    ax.fill_between(generations, performances, alpha=0.3, color='#2E86AB')
    
    ax.set_xlabel('Generation', fontsize=12, fontweight='bold')
    ax.set_ylabel('Performance Score', fontsize=12, fontweight='bold')
    ax.set_title('Performance Trend Across Generations', fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    # 添加数值标签
    for gen, perf in zip(generations, performances):
        ax.annotate(f'{perf:.1f}', (gen, perf), 
                   textcoords="offset points", xytext=(0,10), ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'performance_trend.png', dpi=300, bbox_inches='tight')
    print(f"✓ 性能趋势图已保存: performance_trend.png")
    plt.close()

def create_feedback_quality_trend(generation_data, output_dir):
    """创建反馈质量分数趋势图"""
    generations = sorted(generation_data.keys())
    
    # 提取每个generation的平均反馈质量分数
    avg_scores = []
    for gen in generations:
        scores = generation_data[gen]['feedback_quality_scores']
        avg_scores.append(np.mean(scores))
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(generations, avg_scores, marker='s', linewidth=2, markersize=8, 
            color='#A23B72', label='Average Feedback Quality Score')
    ax.fill_between(generations, avg_scores, alpha=0.3, color='#A23B72')
    
    ax.set_xlabel('Generation', fontsize=12, fontweight='bold')
    ax.set_ylabel('Average Feedback Quality Score', fontsize=12, fontweight='bold')
    ax.set_title('Feedback Quality Score Trend', fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    ax.set_ylim([0, 1])
    
    # 添加数值标签
    for gen, score in zip(generations, avg_scores):
        ax.annotate(f'{score:.3f}', (gen, score), 
                   textcoords="offset points", xytext=(0,10), ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'feedback_quality_trend.png', dpi=300, bbox_inches='tight')
    print(f"✓ 反馈质量趋势图已保存: feedback_quality_trend.png")
    plt.close()

def create_function_count_evolution(generation_data, output_dir):
    """创建函数数量演化图"""
    generations = sorted(generation_data.keys())
    
    # 提取每个agent的函数数量（假设所有agent相同）
    agent_0_func_counts = []
    for gen in generations:
        num_funcs = generation_data[gen]['agents_data']['agent_0']['num_functions']
        agent_0_func_counts.append(num_funcs)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(generations, agent_0_func_counts, marker='D', linewidth=2, markersize=10, 
            color='#F18F01', label='Number of Functions per Agent')
    
    ax.set_xlabel('Generation', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Functions', fontsize=12, fontweight='bold')
    ax.set_title('Function Count Evolution Across Generations', fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    ax.set_xticks(generations)
    
    # 添加数值标签
    for gen, count in zip(generations, agent_0_func_counts):
        ax.annotate(f'{count}', (gen, count), 
                   textcoords="offset points", xytext=(0,10), ha='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'function_count_evolution.png', dpi=300, bbox_inches='tight')
    print(f"✓ 函数数量演化图已保存: function_count_evolution.png")
    plt.close()

def create_weights_distribution(generation_data, output_dir):
    """创建权重分布热力图"""
    generations = sorted(generation_data.keys())
    max_functions = max([gen_data['agents_data']['agent_0']['num_functions'] 
                        for gen_data in generation_data.values()])
    
    # 创建权重矩阵
    weights_matrix = []
    for gen in generations:
        weights = generation_data[gen]['agents_data']['agent_0']['weights']
        # 补齐到最大长度
        padded_weights = weights + [0] * (max_functions - len(weights))
        weights_matrix.append(padded_weights)
    
    weights_matrix = np.array(weights_matrix)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(weights_matrix, aspect='auto', cmap='YlOrRd', interpolation='nearest')
    
    # 设置标签
    ax.set_xlabel('Function Index', fontsize=12, fontweight='bold')
    ax.set_ylabel('Generation', fontsize=12, fontweight='bold')
    ax.set_title('Function Weights Distribution Across Generations', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(range(max_functions))
    ax.set_xticklabels([f'Func {i+1}' for i in range(max_functions)])
    ax.set_yticks(range(len(generations)))
    ax.set_yticklabels([f'Gen {g}' for g in generations])
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Weight Value', fontsize=10)
    
    # 添加数值标注
    for i in range(len(generations)):
        for j in range(max_functions):
            if weights_matrix[i, j] > 0:
                text = ax.text(j, i, f'{weights_matrix[i, j]:.3f}',
                             ha="center", va="center", color="black", fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'weights_distribution.png', dpi=300, bbox_inches='tight')
    print(f"✓ 权重分布图已保存: weights_distribution.png")
    plt.close()

def create_performance_vs_feedback_quality(generation_data, output_dir):
    """创建性能与反馈质量的关系散点图"""
    generations = sorted(generation_data.keys())
    performances = []
    avg_quality_scores = []
    
    for gen in generations:
        perf = generation_data[gen]['performance']
        scores = generation_data[gen]['feedback_quality_scores']
        avg_quality_scores.append(np.mean(scores))
        performances.append(perf)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(avg_quality_scores, performances, 
                        s=200, alpha=0.6, c=generations, 
                        cmap='viridis', edgecolors='black', linewidth=2)
    
    # 添加generation标签
    for gen, qual, perf in zip(generations, avg_quality_scores, performances):
        ax.annotate(f'Gen {gen}', (qual, perf), 
                   textcoords="offset points", xytext=(10,10), 
                   fontsize=9, fontweight='bold')
    
    ax.set_xlabel('Average Feedback Quality Score', fontsize=12, fontweight='bold')
    ax.set_ylabel('Performance Score', fontsize=12, fontweight='bold')
    ax.set_title('Performance vs Feedback Quality Score', fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    
    # 添加颜色条
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Generation', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'performance_vs_feedback_quality.png', dpi=300, bbox_inches='tight')
    print(f"✓ 性能与反馈质量关系图已保存: performance_vs_feedback_quality.png")
    plt.close()

def create_comprehensive_dashboard(generation_data, output_dir):
    """创建综合仪表板"""
    generations = sorted(generation_data.keys())
    
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. 性能趋势 (左上，占2列)
    ax1 = fig.add_subplot(gs[0, :2])
    performances = [generation_data[g]['performance'] for g in generations]
    ax1.plot(generations, performances, marker='o', linewidth=2.5, markersize=10, 
            color='#2E86AB', label='Performance')
    ax1.fill_between(generations, performances, alpha=0.3, color='#2E86AB')
    ax1.set_xlabel('Generation', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Performance Score', fontsize=11, fontweight='bold')
    ax1.set_title('Performance Trend', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 2. 反馈质量趋势 (右上)
    ax2 = fig.add_subplot(gs[0, 2])
    avg_scores = [np.mean(generation_data[g]['feedback_quality_scores']) for g in generations]
    ax2.plot(generations, avg_scores, marker='s', linewidth=2, markersize=8, 
            color='#A23B72')
    ax2.set_xlabel('Generation', fontsize=10, fontweight='bold')
    ax2.set_ylabel('Avg Quality Score', fontsize=10, fontweight='bold')
    ax2.set_title('Feedback Quality', fontsize=11, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 3. 函数数量 (中左)
    ax3 = fig.add_subplot(gs[1, 0])
    func_counts = [generation_data[g]['agents_data']['agent_0']['num_functions'] for g in generations]
    ax3.bar(generations, func_counts, color='#F18F01', alpha=0.7, edgecolor='black')
    ax3.set_xlabel('Generation', fontsize=10, fontweight='bold')
    ax3.set_ylabel('Function Count', fontsize=10, fontweight='bold')
    ax3.set_title('Function Count', fontsize=11, fontweight='bold')
    ax3.set_xticks(generations)
    for gen, count in zip(generations, func_counts):
        ax3.text(gen, count, str(count), ha='center', va='bottom', fontweight='bold')
    
    # 4. 性能与反馈质量关系 (中中，中右)
    ax4 = fig.add_subplot(gs[1, 1:])
    scatter = ax4.scatter(avg_scores, performances, s=150, alpha=0.7, 
                         c=generations, cmap='viridis', edgecolors='black', linewidth=1.5)
    for gen, qual, perf in zip(generations, avg_scores, performances):
        ax4.annotate(f'G{gen}', (qual, perf), xytext=(5,5), 
                    textcoords='offset points', fontsize=8, fontweight='bold')
    ax4.set_xlabel('Feedback Quality Score', fontsize=10, fontweight='bold')
    ax4.set_ylabel('Performance Score', fontsize=10, fontweight='bold')
    ax4.set_title('Performance vs Feedback Quality', fontsize=11, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. 权重分布 (底部，占3列)
    ax5 = fig.add_subplot(gs[2, :])
    max_functions = max([gen_data['agents_data']['agent_0']['num_functions'] 
                        for gen_data in generation_data.values()])
    weights_matrix = []
    for gen in generations:
        weights = generation_data[gen]['agents_data']['agent_0']['weights']
        padded_weights = weights + [0] * (max_functions - len(weights))
        weights_matrix.append(padded_weights)
    weights_matrix = np.array(weights_matrix)
    
    im = ax5.imshow(weights_matrix, aspect='auto', cmap='YlOrRd', interpolation='nearest')
    ax5.set_xlabel('Function Index', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Generation', fontsize=11, fontweight='bold')
    ax5.set_title('Function Weights Distribution', fontsize=12, fontweight='bold')
    ax5.set_xticks(range(max_functions))
    ax5.set_xticklabels([f'F{i+1}' for i in range(max_functions)])
    ax5.set_yticks(range(len(generations)))
    ax5.set_yticklabels([f'Gen {g}' for g in generations])
    cbar = plt.colorbar(im, ax=ax5)
    cbar.set_label('Weight', fontsize=9)
    
    plt.suptitle('M3HF Training Results Dashboard', fontsize=16, fontweight='bold', y=0.995)
    plt.savefig(output_dir / 'comprehensive_dashboard.png', dpi=300, bbox_inches='tight')
    print(f"✓ 综合仪表板已保存: comprehensive_dashboard.png")
    plt.close()

def main():
    """主函数"""
    results_dir = Path(__file__).parent
    output_dir = results_dir / 'visualizations'
    output_dir.mkdir(exist_ok=True)
    
    print("="*60)
    print("M3HF 数据可视化")
    print("="*60)
    
    # 加载数据
    generation_data = load_generation_data(results_dir)
    
    if not generation_data:
        print("✗ 没有找到任何generation数据！")
        return
    
    print(f"\n找到 {len(generation_data)} 个generation的数据")
    print(f"输出目录: {output_dir}\n")
    
    # 创建各种可视化
    print("正在生成可视化图表...")
    create_performance_trend(generation_data, output_dir)
    create_feedback_quality_trend(generation_data, output_dir)
    create_function_count_evolution(generation_data, output_dir)
    create_weights_distribution(generation_data, output_dir)
    create_performance_vs_feedback_quality(generation_data, output_dir)
    create_comprehensive_dashboard(generation_data, output_dir)
    
    print("\n" + "="*60)
    print("✅ 所有可视化图表生成完成！")
    print(f"图表保存在: {output_dir}")
    print("="*60)

if __name__ == '__main__':
    main()

