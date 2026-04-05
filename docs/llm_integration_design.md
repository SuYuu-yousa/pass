# PASS LLM Integration Design

## 核心问题

如何把现在"人工写死 subtask 规则"的过程，替换成 LLM 参与的、不是特判的、效果一样的流程？

## 当前流程（rule_based mock）

```
人（我）看 Map B 布局 → 分析出"上下分区，需要传递" → 写代码：
  if agent.y > 3: role = fetcher, seq = [get_X, counter, ...]
  if agent.y < 3: role = processor, seq = [counter, knife, chop, ...]
→ 代码在每个 episode 开始时执行，生成具体 subtask 序列
```

问题：这是特判。换地图要重写代码。

## 目标流程（LLM 替换）

```
训练前：StateTextualizer 生成地图描述 → 调用一次 LLM → LLM 输出分配策略 JSON
训练中：每个 episode 开始，用 LLM 的策略 + 当前 agent 位置 → 生成具体 subtask 序列
停滞时：再调一次 LLM，调整策略（M3HF 式）
```

## LLM 调用时机

| 时机 | 次数 | 目的 |
|---|---|---|
| 训练前 | 1 次 | 生成初始分配策略 |
| 训练停滞时 | 0-5 次 | 调整策略（M3HF 式） |
| 每个 episode | 0 次 | 不调 LLM，用策略规则执行 |

总计：整个训练过程 1-6 次 LLM 调用。

## LLM 输入（完整 Prompt）

```
你是一个多 agent 协作厨房的任务规划器。

## 环境信息

### 地图布局
{完整的地图 ASCII 图，标注每个格子的内容}
例如：
  Row 0: wall  plate plate knife  wall  wall  wall
  Row 1: wall  space space space  space space  wall
  Row 2: wall  space space space  space space  wall
  Row 3: wall  wall  wall  wall   wall  wall  wall  ← 中间墙
  Row 4: wall  space space space  space space  wall
  Row 5: tomato space space space space space onion
  Row 6: wall  lettuce delivery wall wall onion wall

### 资源位置
- 食材：tomato(0,5), lettuce(1,6), onion(2,6), onion(6,5)
- 切菜台：knife1(3,0), knife2(2,0)  [注：在 y=0 行，只能从 y=1 方向接近]
- 盘子：plate1(1,0), plate2(2,0)
- 出餐口：delivery(2,6)
- 中间传递台（counter）：y=3 行的墙可以放/取物品

### Agent 信息
- 3 个 agent，每局随机起点
- 每个 agent 的 obs 包含所有物品和 agent 的位置（32 维向量）

### 可用 Macro Actions
0=stay, 1=get_tomato, 2=get_lettuce, 3=get_onion,
4=get_plate_1, 5=get_plate_2, 6=go_to_knife_1, 7=go_to_knife_2,
8=deliver, 9=chop, 10=go_to_counter,
11=right, 12=down, 13=left, 14=up

### 任务
制作 lettuce-onion-tomato salad：
需要拿到 3 种食材 → 分别切碎 → 装盘 → 送到出餐口

### 关键约束
- 中间墙完全隔断上下半区，物品只能通过 go_to_counter 传递
- 食材在下半区，切菜台/盘子/出餐口在上半区
- Agent 随机出现在任意空格位置

## 你的任务

为每个 agent 制定 subtask 序列（macro action ID 列表）。
需要考虑：
1. Agent 的位置决定它的角色（离食材近 → 负责取食材，离切菜台近 → 负责加工）
2. 多个 agent 不要做重复的事
3. 序列要覆盖完整流程：取食材 → 传递 → 切菜 → 装盘 → 出餐

## 输出格式

输出一个 JSON，包含：
1. 角色分配规则（基于 agent 到各资源的距离，不是硬编码位置）
2. 每种角色的 subtask 序列模板

```json
{
  "roles": {
    "fetcher": {
      "condition": "离食材区域（y>3）最近的 agent",
      "sequence_template": [2, 10, 3, 10, 1, 10]
    },
    "processor_primary": {
      "condition": "离 knife1 最近的非 fetcher agent",
      "sequence_template": [10, 6, 9, 10, 6, 9, 4, 8]
    },
    "processor_secondary": {
      "condition": "剩余的 agent",
      "sequence_template": [10, 7, 9, 5, 8]
    }
  },
  "assignment_logic": "按距离排序分配角色，距离用曼哈顿距离计算"
}
```
```

## LLM 输出验证（下游 Agent 机制）

LLM 输出不能直接用，需要验证：

### 1. 格式验证
- JSON 可解析
- 包含 roles 和 assignment_logic 字段
- 每个 role 有 condition 和 sequence_template
- sequence_template 里的 ID 都是合法的 macro action index

### 2. 语义验证
- 所有食材都被某个角色负责获取
- 序列最终包含 plate + deliver（能完成出餐）
- 没有两个角色做完全相同的事

### 3. 执行验证
- 用几个随机 agent 位置模拟分配，检查每个 agent 都能被分到角色
- 检查分配结果不会出现"所有 agent 都是 fetcher"的情况

### 4. 失败回退
- 如果 LLM 输出验证失败，回退到 rule_based mock
- 记录失败原因，下次调用时作为额外 context 提供给 LLM

## 训练中的执行流程

```python
# 训练前：LLM 生成策略（或用 rule_based mock）
strategy = llm_planner.generate_strategy(env_state)
# strategy = {"roles": {...}, "assignment_logic": "..."}

# 每个 episode 开始：
def plan_episode(strategy, agent_positions, ingredient_positions):
    # 1. 计算每个 agent 到食材区/加工区的距离
    # 2. 按 strategy.assignment_logic 分配角色
    # 3. 用 strategy.roles[role].sequence_template 生成具体序列
    # 4. 返回 {agent_id: [subtask_ids]}
```

这个 plan_episode 函数是通用的——它不知道地图长什么样，
只根据 LLM 给的策略和当前 agent 位置做分配。

## 为什么这不是特判

| 维度 | 现在（特判） | LLM 替换后 |
|---|---|---|
| 角色定义 | 代码里写死 fetcher/processor | LLM 根据地图分析输出 |
| 分配规则 | 硬编码 y>3 | LLM 输出距离规则 |
| 序列模板 | 代码里写死 | LLM 输出 |
| 新地图 | 要改代码 | 重新调一次 LLM |

## 和 M3HF 的关系

M3HF 在代际间歇调 LLM 改 reward function。
我们在训练前调 LLM 生成 subtask 策略，停滞时再调。

| 维度 | M3HF | PASS |
|---|---|---|
| LLM 输出 | reward function | subtask 分配策略 |
| 调用时机 | 每个 generation 边界 | 训练前 + 停滞时 |
| 调用次数 | ~5-10 次 | ~1-6 次 |
| 影响方式 | 改 reward（间接） | 改 obs hint（直接） |

## 下一步

1. 实现 StateTextualizer（env_state → 完整地图文本描述）
2. 实现 LLM Prompt 模板（包含地图、资源、动作、任务的完整描述）
3. 实现输出验证器（格式 + 语义 + 执行验证）
4. 实现 strategy → plan_episode 的通用执行器
5. 消融实验：rule_based mock vs LLM 在新地图上的泛化能力
