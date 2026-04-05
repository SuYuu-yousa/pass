#!/usr/bin/env python3
"""Plot PASS results with ACAC benchmark baselines."""
import re, os, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def parse_our_log(path):
    with open(path) as f: content = f.read()
    returns = [float(r) for r in re.findall(r'Eval/ReturnAverage\s+([-\d.e+]+)', content)]
    timesteps = [float(t) for t in re.findall(r'^Timesteps\s+([\d.e+]+)', content, re.M)]
    n = min(len(returns), len(timesteps))
    return np.array(timesteps[:n]) / 1e6, np.array(returns[:n])

def parse_benchmark(scenario, algo):
    """Parse ACAC benchmark CSV, return mean curve over seeds."""
    base = f'acac/icml25_result/log/{scenario}/{algo}'
    if not os.path.isdir(base): return None, None
    all_ts, all_ret = [], []
    for sf in sorted(os.listdir(base)):
        with open(os.path.join(base, sf)) as f:
            next(f)
            rows = [(float(l.split(',')[0])/1e6, float(l.split(',')[1])) for l in f]
        if rows:
            ts, ret = zip(*rows)
            all_ts.append(np.array(ts))
            all_ret.append(np.array(ret))
    if not all_ret: return None, None
    min_len = min(len(r) for r in all_ret)
    ts = all_ts[0][:min_len]
    rets = np.array([r[:min_len] for r in all_ret])
    return ts, rets.mean(axis=0)

def smooth(y, w=10):
    if len(y) < w: return y
    return np.convolve(y, np.ones(w)/w, mode='valid')

os.makedirs('pass/figures', exist_ok=True)

# BR7 plot with baselines
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# BR7
curves_br7 = []
ts, ret = parse_our_log('pass/logs/v3_acac_BR7_subtask.log')
curves_br7.append(('PASS (ours)', ts, ret, '#ff7f0e', '-', 2.5))
ts, ret = parse_our_log('pass/logs/original_acac_BR7.log')
curves_br7.append(('ACAC (our run)', ts, ret, '#1f77b4', '--', 2))
for algo, color, label in [('acac', '#1f77b4', 'ACAC (benchmark)'), ('mappo', '#d62728', 'MAPPO (benchmark)'),
                            ('acac_vanilla', '#9467bd', 'ACAC-vanilla (benchmark)'), ('mac_iaicc', '#8c564b', 'MAC-IAICC (benchmark)')]:
    ts, ret = parse_benchmark('ovcBR7', algo)
    if ts is not None:
        curves_br7.append((label, ts, ret, color, ':', 1.5))

for label, ts, ret, color, ls, lw in curves_br7:
    sm = smooth(ret)
    ts_sm = ts[:len(sm)]
    ax1.plot(ts_sm, sm, label=label, color=color, linestyle=ls, linewidth=lw)
ax1.set_title('Map B Random Start (ovcBR7)', fontsize=13, fontweight='bold')
ax1.set_xlabel('Timesteps (M)', fontsize=11)
ax1.set_ylabel('Eval Return', fontsize=11)
ax1.legend(fontsize=8, loc='lower right')
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, 20)

# CR7
curves_cr7 = []
ts, ret = parse_our_log('pass/logs/v3_acac_CR7_subtask.log')
curves_cr7.append(('PASS (ours)', ts, ret, '#ff7f0e', '-', 2.5))
ts, ret = parse_our_log('pass/logs/original_acac_CR7.log')
curves_cr7.append(('ACAC (our run)', ts, ret, '#1f77b4', '--', 2))
for algo, color, label in [('acac', '#1f77b4', 'ACAC (benchmark)'), ('mappo', '#d62728', 'MAPPO (benchmark)'),
                            ('acac_vanilla', '#9467bd', 'ACAC-vanilla (benchmark)'), ('mac_iaicc', '#8c564b', 'MAC-IAICC (benchmark)')]:
    ts, ret = parse_benchmark('ovcCR7', algo)
    if ts is not None:
        curves_cr7.append((label, ts, ret, color, ':', 1.5))

for label, ts, ret, color, ls, lw in curves_cr7:
    sm = smooth(ret)
    ts_sm = ts[:len(sm)]
    ax2.plot(ts_sm, sm, label=label, color=color, linestyle=ls, linewidth=lw)
ax2.set_title('Map C Random Start (ovcCR7)', fontsize=13, fontweight='bold')
ax2.set_xlabel('Timesteps (M)', fontsize=11)
ax2.set_ylabel('Eval Return', fontsize=11)
ax2.legend(fontsize=8, loc='lower right')
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 20)

plt.suptitle('PASS v3 vs Baselines on Hard Scenarios (3-agent, task6, random start)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('pass/figures/hard_scenarios_with_baselines.png', dpi=150, bbox_inches='tight')
print('Saved pass/figures/hard_scenarios_with_baselines.png')

# Also redo the 4-panel with baselines on BR7/CR7
fig2, axes = plt.subplots(2, 2, figsize=(16, 10))
fig2.suptitle('PASS v3 Subtask: All Scenarios', fontsize=14, fontweight='bold')

# Map A easy
ax = axes[0,0]
for label, path, color, ls in [('ACAC', 'pass/logs/original_acac_easy.log', '#1f77b4', '--'),
                                 ('PASS', 'pass/logs/v3_acac_easy_subtask.log', '#ff7f0e', '-')]:
    ts, ret = parse_our_log(path)
    sm = smooth(ret); ax.plot(ts[:len(sm)], sm, label=label, color=color, linestyle=ls, linewidth=2)
ax.set_title('Map A Easy (2-agent, fixed)', fontsize=12, fontweight='bold')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3); ax.set_xlabel('Timesteps (M)'); ax.set_ylabel('Eval Return')

# Map A hard
ax = axes[0,1]
for label, path, color, ls in [('ACAC', 'pass/logs/original_acac_hard.log', '#1f77b4', '--'),
                                 ('PASS', 'pass/logs/v3_acac_hard_subtask.log', '#ff7f0e', '-')]:
    ts, ret = parse_our_log(path)
    sm = smooth(ret); ax.plot(ts[:len(sm)], sm, label=label, color=color, linestyle=ls, linewidth=2)
ax.set_title('Map A Hard (3-agent, fixed)', fontsize=12, fontweight='bold')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3); ax.set_xlabel('Timesteps (M)'); ax.set_ylabel('Eval Return')

# BR7 with baselines
ax = axes[1,0]
for label, ts, ret, color, ls, lw in curves_br7:
    sm = smooth(ret); ax.plot(ts[:len(sm)], sm, label=label, color=color, linestyle=ls, linewidth=lw)
ax.set_title('Map B Random Start (HARDEST)', fontsize=12, fontweight='bold')
ax.legend(fontsize=7, loc='lower right'); ax.grid(True, alpha=0.3); ax.set_xlabel('Timesteps (M)'); ax.set_ylabel('Eval Return')

# CR7 with baselines
ax = axes[1,1]
for label, ts, ret, color, ls, lw in curves_cr7:
    sm = smooth(ret); ax.plot(ts[:len(sm)], sm, label=label, color=color, linestyle=ls, linewidth=lw)
ax.set_title('Map C Random Start', fontsize=12, fontweight='bold')
ax.legend(fontsize=7, loc='lower right'); ax.grid(True, alpha=0.3); ax.set_xlabel('Timesteps (M)'); ax.set_ylabel('Eval Return')

plt.tight_layout()
plt.savefig('pass/figures/all_scenarios_with_baselines.png', dpi=150, bbox_inches='tight')
print('Saved pass/figures/all_scenarios_with_baselines.png')
