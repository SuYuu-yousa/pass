# PASS Experiment Data Index

## 命名规则

`{method}_{map}{grid}_{n_agent}a_{variant}_s{seed}`

- Map: A7 = Map A 7×7, BR7 = Map B 7×7 random start, CR7 = Map C 7×7 random start
- Task: 2a = 2 agent, lettuce-tomato salad (task3); 3a = 3 agent, lettuce-onion-tomato salad (task6)
- 所有实验: env_terminate_step=200, n_env=8, seed=0

---

## 主要对比实验 (ACAC hyperparams)

ACAC params: lr=3e-4, clip=0.01, share_encoder=False, popart=True, total_epi=100000.

| 结果目录 | 方法 | 地图 | Agent | 随机起点 | Episodes | Best | Last | Crashes | 状态 |
|---|---|---|---|---|---|---|---|---|---|
| `acac_A7_2a_s0` | ACAC | A 7×7 | 2 | No | 244K | 216.9 | 216.9 | 0 | Done |
| `pass_A7_2a_subtask_s0` | PASS subtask | A 7×7 | 2 | No | 209K | 217.4 | 217.1 | 0 | Done |
| `acac_A7_3a_s0` | ACAC | A 7×7 | 3 | No | 136K | 227.2 | 226.6 | 1 | Done |
| `pass_A7_3a_subtask_s0` | PASS subtask | A 7×7 | 3 | No | 116K | 227.7 | 226.2 | 0 | Done |
| `acac_BR7_3a_s0` | ACAC | B 7×7 | 3 | Yes | 105K | 159.4 | 92.9 | 43 | Done |
| `pass_BR7_3a_subtask_s0` | PASS subtask | B 7×7 | 3 | Yes | 110K | 219.6 | 167.8 | 1 | Done |
| `acac_CR7_3a_s0` | ACAC | C 7×7 | 3 | Yes | 207K | 226.1 | 223.8 | 2 | Done |
| `pass_CR7_3a_subtask_s0` | PASS subtask | C 7×7 | 3 | Yes | 178K | 224.6 | 223.8 | 1 | Done |

每个目录包含: `log.txt` + `ckpt/`（ckpt 不进 git）。

---

## IPPO Baselines (我们的实现, Map A only)

| 结果目录 | Run | Agent | Task | Steps(M) | Final Return |
|---|---|---|---|---|---|
| `ippo_A7_2a_s0/run1` | 20260324_090240 | 2 | 3 | 5.0 | 216.6 |
| `ippo_A7_2a_s0/run2` | 20260324_104501 | 2 | 3 | 5.0 | 200.1 |
| `ippo_A7_3a_s0/run1` | 20260324_074851 | 3 | 6 | 5.0 | 219.3 |
| `ippo_A7_3a_s0/run2` | 20260324_122046 | 3 | 6 | 5.0 | 216.5 |

## MAPPO Baselines (我们的实现, Map A only)

| 结果目录 | Run | Agent | Task | Steps(M) | Final Return |
|---|---|---|---|---|---|
| `mappo_A7_2a_s0/run1` | 20260324_095152 | 2 | 3 | 5.0 | 217.0 |
| `mappo_A7_2a_s0/run2` | 20260324_104459 | 2 | 3 | 5.0 | 216.7 |
| `mappo_A7_3a_s0/run1` | 20260324_122100 | 3 | 6 | 5.0 | 226.2 |

Note: 我们的 MAPPO 在 Map A 上收敛，但 ACAC 论文中的 MAPPO 实现未收敛 (20.2)。实现/超参不同。

---

## 第三方参考数据

### `_icml25_reference/` — ACAC 原作者实验数据（不可直接引用）

来源: ACAC ICML25 论文附带数据。包含 15 个场景 × 多种算法变体 (acac, mappo, iaicc, niacc 等)。
仅供参考对比趋势，不作为我们论文的 baseline 数据。

### `_legacy/` — 早期实验结果（基本不参考）

早期跑的 acac 等实验结果，超参和环境配置可能与当前不一致，仅归档保留。

---

## Key Findings

1. Map A (simple): PASS subtask ≈ ACAC ≈ MAPPO ≈ IPPO (~217-227)，无显著差异
2. **Map B random start: PASS best 219.6 >> ACAC best 159.4**，且 ACAC 崩溃 43 次
3. Map C random start: 两者接近 (~224-226)，PASS 略稳定 (1 crash vs 2)
4. v2-style hyperparams (lr=5e-4, clip=0.1) 导致崩溃，已废弃

## 所有结果文件位置

统一在 `Pass/results/` 下，按上述命名规则组织。
Baseline 代码在 `Pass/baselines/{acac,ippo,mappo}/`。
