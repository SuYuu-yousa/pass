#!/usr/bin/env python3
"""Plot PASS experiment results."""
import re, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def parse_log(path):
    with open(path) as f: content = f.read()
    returns = [float(r) for r in re.findall(r'Eval/ReturnAverage\s+([-\d.e+]+)', content)]
    timesteps = [float(t) for t in re.findall(r'^Timesteps\s+([\d.e+]+)', content, re.M)]
    n = min(len(returns), len(timesteps))
    return np.array(timesteps[:n]) / 1e6, np.array(returns[:n])

def smooth(y, w=15):
    if len(y) < w: return y
    return np.convolve(y, np.ones(w)/w, mode='valid')

def plot_scenario(ax, data, title):
    colors = {'ACAC': '#1f77b4', 'PASS': '#ff7f0e', 'IPPO': '#2ca02c', 'MAPPO': '#d62728'}
    for label, ts, ret in data:
        c = colors.get(label.split()[0], '#333')
        ls = '-' if 'PASS' in label else '--'
        sm = smooth(ret)
        ts_sm = ts[:len(sm)]
        ax.plot(ts_sm, sm, label=label, color=c, linestyle=ls, linewidth=2)
        ax.fill_between(ts_sm, sm-10, sm+10, alpha=0.08, color=c)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('Timesteps (M)', fontsize=11)
    ax.set_ylabel('Eval Return', fontsize=11)
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, alpha=0.3)

os.makedirs('pass/figures', exist_ok=True)

# Figure 1: All 4 scenarios
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('PASS v3 Subtask vs ACAC: Eval Return over Training', fontsize=15, fontweight='bold')

scenarios = [
    (axes[0,0], 'Map A (3-agent, fixed start)', [
        ('ACAC', *parse_log('pass/logs/original_acac_hard.log')),
        ('PASS subtask', *parse_log('pass/logs/v3_acac_hard_subtask.log')),
    ]),
    (axes[0,1], 'Map A (2-agent, fixed start)', [
        ('ACAC', *parse_log('pass/logs/original_acac_easy.log')),
        ('PASS subtask', *parse_log('pass/logs/v3_acac_easy_subtask.log')),
    ]),
    (axes[1,0], 'Map B (3-agent, random start) - HARDEST', [
        ('ACAC', *parse_log('pass/logs/original_acac_BR7.log')),
        ('PASS subtask', *parse_log('pass/logs/v3_acac_BR7_subtask.log')),
    ]),
    (axes[1,1], 'Map C (3-agent, random start)', [
        ('ACAC', *parse_log('pass/logs/original_acac_CR7.log')),
        ('PASS subtask', *parse_log('pass/logs/v3_acac_CR7_subtask.log')),
    ]),
]

for ax, title, data in scenarios:
    plot_scenario(ax, data, title)

plt.tight_layout()
plt.savefig('pass/figures/all_scenarios.png', dpi=150, bbox_inches='tight')
print('Saved pass/figures/all_scenarios.png')

# Figure 2: BR7 focus (the key result)
fig2, ax2 = plt.subplots(1, 1, figsize=(10, 6))
plot_scenario(ax2, [
    ('ACAC', *parse_log('pass/logs/original_acac_BR7.log')),
    ('PASS subtask', *parse_log('pass/logs/v3_acac_BR7_subtask.log')),
], 'Map B Random Start (ovcBR7) - 3 Agent, Task 6')
ax2.axhline(y=200, color='gray', linestyle=':', alpha=0.5, label='Target (200)')
ax2.legend(fontsize=11, loc='lower right')
plt.tight_layout()
plt.savefig('pass/figures/BR7_focus.png', dpi=150, bbox_inches='tight')
print('Saved pass/figures/BR7_focus.png')

# Figure 3: Bar chart summary
fig3, ax3 = plt.subplots(1, 1, figsize=(10, 5))
scenarios_names = ['Map A\n(easy)', 'Map A\n(hard)', 'Map BR7\n(hardest)', 'Map CR7']
acac_vals = [216.9, 226.6, 106.6, 205.1]
pass_vals = [215.2, 226.2, 191.4, 205.2]
x = np.arange(len(scenarios_names))
w = 0.35
bars1 = ax3.bar(x - w/2, acac_vals, w, label='ACAC', color='#1f77b4', alpha=0.8)
bars2 = ax3.bar(x + w/2, pass_vals, w, label='PASS subtask', color='#ff7f0e', alpha=0.8)
ax3.set_ylabel('Last 30 Eval Mean Return', fontsize=12)
ax3.set_title('PASS v3 vs ACAC: Final Performance Comparison', fontsize=13, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(scenarios_names, fontsize=11)
ax3.legend(fontsize=11)
ax3.grid(True, alpha=0.3, axis='y')
for bar in bars1: ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 2, f'{bar.get_height():.0f}', ha='center', va='bottom', fontsize=9)
for bar in bars2: ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 2, f'{bar.get_height():.0f}', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig('pass/figures/bar_comparison.png', dpi=150, bbox_inches='tight')
print('Saved pass/figures/bar_comparison.png')

print('\nAll figures saved to pass/figures/')
