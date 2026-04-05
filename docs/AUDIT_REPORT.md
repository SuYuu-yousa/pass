# PASS 框架代码审查报告

日期: 2026-03-23
范围: 已完成的所有 PASS 模块（Task 1-9）

## 审查方法

逐文件、逐行与 ACAC 基类交叉对比，追踪关键数据路径的 tensor shape 和语义正确性。

---

## 🔴 严重 Bug（已修复）

### BUG-1: `envs_runner.py` — `_step` inline reset 后 SMC 分配 goal 只更新当前 env 的 obs

**位置**: `PASSEnvsRunner._step()`, inline reset 后的 SMC goal 分配代码块

**问题**: `_assign_goals_from_smc()` 将 pending_goals 应用到所有 env（共享 goal 策略），
但只重建了当前 env (`idx`) 的 `last_obses` 中的 goal one-hot。其他 env 的 `last_obses`
仍然包含旧的 goal one-hot（全零或上一个 goal），导致下一次 `select_action` 时 Actor
看到的 goal 信息与 `current_goals` 不一致。

**影响**: Actor 在其他 env 上的决策基于错误的 goal 信息，直到该 env 的下一次
`_exp_to_tensor`（obs 会被正确拼接）。但 `select_action` 使用的是 `last_obses`，
不是 `_exp_to_tensor` 的输出。

**修复**: 在 inline reset 的 SMC 分配后，遍历所有 env 更新 `last_obses` 和 `obs_history`。
将只更新 `self.last_obses[idx]` 的代码改为循环更新所有 `self.last_obses[eidx]`。

**状态**: ✅ 已修复（2026-03-23 第二轮）

### BUG-2: `envs_runner.py` — `_step` 中 `_construct_obs_history` 在 goal 变化后未重建

**位置**: `PASSEnvsRunner._step()`, goal 变化后更新 `last_obses` 的代码块

**问题**: 当 `_apply_pending_goals` 导致 goal 变化时，代码正确更新了 `last_obses`，
但没有重建 `obs_history`。`obs_history` 中最后一条记录仍然是旧 goal 的 obs。
下一次 `select_action` 使用 `obs_history[:, [idx], -1]` 作为输入，这个值是旧的。

**分析**: 实际上 `_construct_obs_history` 在 goal 变化检测之前已经被调用了（使用
`env_return[6]` 即 next_obs，其中包含旧 goal 的 one-hot）。goal 变化后只更新了
`last_obses`，但 `obs_history` 中的最后一条已经是旧 goal 的 obs。

然而，`select_action` 使用的是 `obs_history[:, [idx], -1]`，不是 `last_obses`。
所以即使 `last_obses` 被更新了，Actor 看到的仍然是 `obs_history` 中的旧值。

**影响**: 在 goal 切换的那一步，Actor 看到的 obs 中 goal one-hot 是旧的。
但这只影响一个 step（下一步的 `_construct_obs_history` 会用新的 `last_obses`）。
在宏动作框架下，这个 step 可能不会触发新的动作选择（因为 agent 可能还在执行
上一个宏动作）。

**修复**: 在 goal 变化后重建 obs_history 的最后一条记录。

**状态**: ✅ 已修复

---

## 🟡 中等问题（已修复）

### ISSUE-3: `vs_monitor.py` — padding 区域的 goal_id=0 和 advantage=0 被统计

**位置**: `PASSLearner.train()` 中调用 `vs_monitor.record_batch()`

**问题**: `squ_goal_id_agent` 和 `adv_agent` 包含 padding 区域（goal_id=0, adv=0.0）。
VS Monitor 会把这些 padding 当作 goal=NONE 的段来统计，导致 shielding_rate 被稀释。

**修复**: 在 `record_batch` 中过滤掉 goal_id=0 的段（NONE 不是有效的 goal 分配）。
在 `record_batch` 的 segment 循环中添加 `if goal_id == 0: continue`。

**状态**: ✅ 已修复（2026-03-23 第二轮）

---

## 🟢 低优先级 / 设计注意事项（不修复）

### NOTE-1: `_exp_to_tensor` 中 `reward_fn(exp[0], exp[2])` 的参数语义

`exp[0]` 是 `List[numpy array]`（per-agent obs 列表），不是单个 obs。
`exp[2]` 是 `List[int]`（per-agent action 列表）。
RuleBasedStrategy 的 reward_fn 正确处理了这种格式，但 LLM 生成的 reward_fn
可能假设 obs 是单个 array。有 try/except 保护，不会 crash。

### NOTE-2: `_generate_llm` 中 Refine 阶段的 v_vals 对所有 agent 相同

因为 ACAC 使用联合 Critic，V 值是标量。REFINE_TEMPLATE 的措辞可能误导 LLM
认为是 per-agent V 值。不影响功能。

### NOTE-3: `_get_gae` 中 epi_len=1 时的 bootstrap 负索引

当 `epi_len=1` 时，`bootstrap[epi_idx][end_step_idx - 1]` 使用 Python 负索引
访问 padding 区域。这是从 ACAC 继承的行为，在 Overcooked 中 epi_len=1 极其罕见。

### NOTE-4: `pass_worker` 中变量的隐式初始化依赖

`step`, `n_delivery` 等变量只在 `reset` 命令中初始化。如果 `step` 在 `reset`
之前被调用会 crash。但 `run()` → `_reset()` → `_step()` 的调用顺序保证了
`reset` 总是先于 `step`。与 ACAC 原始 worker 行为一致。

### NOTE-5: periodic SMC trigger 可能在同一 step_count 上重复触发

如果 `_step` 被多次调用但 `joint_macro_step_count[0]` 没有变化，
`% smc_periodic_steps == 0` 条件会持续为 True。但 `should_trigger` 内部
也做了同样的检查，且 `_assign_goals_from_smc` 是幂等的（覆盖 pending_goals）。
实际影响：多一次 LLM 调用（浪费但不出错）。

---

## ✅ 已验证正确的关键路径

1. **维度链路**: env.obs_size=[30,30] → PASSMAC input=40 → GRUEncoder.fc1(44, with time_emb)
   → PASSMemory ZERO_OBS=40 → _exp_to_tensor obs=40 ✅
2. **15 字段 transition**: Memory → _sep_joint_exps → _squeeze_cen_exp → _get_gae ✅
3. **正索引替换**: _step 中 env_return[8]=terminate, [9]=mac_v, [6]=next_obs ✅
4. **goal_switch_mask 维度**: (batch, max_squ_epi_len) 与 reward/bootstrap 一致 ✅
5. **伪终止 GAE 截断**: 只截断传播项，delta 计算不变（bootstrap 含新 goal V 值）✅
6. **obs_last_action 兼容**: obs+action+goal, input_shape 全链路一致 ✅
7. **ZERO_PADDING 格式**: `[(...)]` 列表包含单个元组，与父类一致 ✅
8. **_reset 中 obs 拼接顺序**: 先 obs_to_tensor → obs_last_action → goal concat → obs_history ✅
9. **share_encoder + time_emb 约束**: 当 share_encoder=True 时，time_emb_actor 必须 >= time_emb ✅
10. **端到端训练**: 初始化 → 采样 → train() 全流程通过 ✅

---

## 🔴 严重 Bug（已修复）— 第三轮

### BUG-4: `share_encoder=True` + `time_emb=True` + `time_emb_actor=False` 维度不匹配

**位置**: `PASS_ACAC.__init__` 配置传递 → `PASSMAC._build_agent()` → `Learner._create_joint_critic()`

**问题**: ACAC 的 `GRUEncoder` 在 `__init__` 中根据 `use_time_emb` 决定 `fc1` 的输入维度。
当 `share_encoder=True` 时，actor 和 critic 共享同一个 encoder 实例。encoder 创建时
`use_time_emb=time_emb_actor`（控制 actor 是否用 time embedding）。

但 `AgentCentricGRUCritic.forward` 中，如果 `time_emb=True`（critic 的 time_emb 开关），
会在调用 shared encoder 之前将 time embedding 拼接到输入上（`x = concat(x, time_emb)`）。

当 `time_emb_actor=False` 且 `time_emb=True` 时：
- Encoder fc1 期望 `obs_dim=40`（因为 `time_emb_actor=False`，不含 time_emb_dim）
- Critic forward 传入 `obs_dim + time_emb_dim = 44`（因为 `time_emb=True`）
- → RuntimeError: mat1 and mat2 shapes cannot be multiplied (404x44 and 40x128)

**根因分析**: 这是 ACAC 代码中的一个设计缺陷。`time_emb` 和 `time_emb_actor` 被设计为
独立开关，但 `share_encoder=True` 引入了隐含约束：共享 encoder 的 fc1 维度只能有一个值。
ACAC 的 `acac_main.py` 中有防御性代码：
```python
if args.share_encoder:
    args.time_emb_actor = args.time_emb_actor or args.time_emb
```
但这个约束只在 main 脚本中执行，不在模型代码中。ACAC 的所有实际配置都使用
`share_encoder=False`，所以这个 bug 从未被触发。

PASS 的 `default.json` 使用了 `share_encoder=True` + `time_emb=True` + `time_emb_actor=False`，
触发了这个潜在 bug。

**修复**:
1. 在 `PASS_ACAC.__init__` 中加入与 ACAC main 相同的约束逻辑（`super().__init__` 之前）
2. 在 `pass_main.py` 中也加入同样的约束
3. `default.json` 更新为 `time_emb_actor=true`，`a_mlp_layer_size=[128,64]`（与 c_mlp 一致）

**状态**: ✅ 已修复（2026-03-23 第三轮）
