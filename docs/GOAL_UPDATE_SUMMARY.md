# Goal 设计更新总结

## 更新时间
2025-12-16

## 问题分析

### 原始 Goal 设计的问题
1. **粒度不匹配**：Goal（如 `Focus_Chopping`）是任务级别，但与宏动作（如 `get_tomato`, `chop`）的执行级别不对齐
2. **缺少协作语义**：Overcooked 核心是多智能体协作，但只有一个笼统的 `Assist_Teammate`
3. **与 LLM 指导脱节**：Goal 应该是战术级别的指导，而非行为模式

### Overcooked 宏动作分析
从代码中提取的宏动作列表：
```
- stay
- get_tomato / get_onion / get_lettuce
- get_plate 1/2/...
- go_to_knife 1/2/...
- delivery
- chop
- go_to_counter
- right/down/left/up
```

## 新的 Goal 设计

### 设计原则
1. **任务导向**：Goal 表示当前应该完成的子任务
2. **与宏动作对齐**：一个 Goal 对应多个宏动作的组合
3. **支持协作**：明确的协作和支援类 Goal
4. **适合 LLM 指导**：Goal 名称语义清晰，便于 LLM 理解和生成

### 新的 Goal 空间（12 个 Goal）

```python
goals = {
    # === 基础状态 ===
    "Idle": 0,                      # 待命/观察
    
    # === 食材准备 ===
    "Get_Tomato": 1,                # 获取番茄
    "Get_Onion": 2,                 # 获取洋葱  
    "Chop_Ingredient": 3,           # 切食材（通用）
    
    # === 组装与送餐 ===
    "Get_Plate": 4,                 # 获取盘子
    "Assemble_Dish": 5,             # 组装菜品
    "Deliver_Dish": 6,              # 送餐
    
    # === 协作支援 ===
    "Assist_Chopping": 7,           # 支援切菜（拿食材到切菜台）
    "Assist_Assembly": 8,           # 支援组装（准备食材/盘子）
    "Coordinate_Delivery": 9,       # 协调送餐（避免冲突）
    
    # === 资源管理 ===
    "Clear_Counter": 10,            # 清理台面
    "Manage_Workspace": 11,         # 管理工作区
}
```

### Goal 与宏动作的对应关系

| Goal | 对应的宏动作序列 | 关系类型 |
|------|-----------------|---------|
| `Idle` | `stay` | 一对一 |
| `Get_Tomato` | `get_tomato` | 一对一 |
| `Get_Onion` | `get_onion` | 一对一 |
| `Chop_Ingredient` | `go_to_knife` → `chop` | 一对多 |
| `Get_Plate` | `get_plate` | 一对一 |
| `Assemble_Dish` | `get_plate` → `get_*` (多个食材) | 多对多 |
| `Deliver_Dish` | `delivery` | 一对一 |
| `Assist_Chopping` | `get_*` → `go_to_knife` (不切) | 一对多 |
| `Assist_Assembly` | `get_plate` 或 `get_*` | 多对多 |
| `Coordinate_Delivery` | 根据队友状态调整 | 动态 |
| `Clear_Counter` | `go_to_counter` + 移动 | 一对多 |
| `Manage_Workspace` | 多种宏动作组合 | 多对多 |

### 重要说明
Goal **不直接控制**宏动作，而是通过 **Goal-Conditioned Policy** 影响宏动作选择：
```python
action_logits = actor(obs, goal_embedding)  # Goal 作为条件输入
macro_action = sample(action_logits)        # RL 学习 Goal → 宏动作的映射
```

这样的好处：
- RL 可以学习**同一个 Goal 在不同情况下选择不同宏动作**
- 例如：`Chop_Ingredient` 在手里有番茄时 → `go_to_knife`，没有时 → `get_tomato`

## 优势分析

### 1. 与 Overcooked 任务流程对齐
```
准备阶段: Get_Tomato → Get_Onion → Chop_Ingredient
组装阶段: Get_Plate → Assemble_Dish
送餐阶段: Deliver_Dish
```

### 2. 支持多智能体协作
- **明确的支援类 Goal**：`Assist_Chopping`, `Assist_Assembly`
- **协调类 Goal**：`Coordinate_Delivery`（避免两个智能体同时送餐）
- **资源管理 Goal**：`Clear_Counter`, `Manage_Workspace`

### 3. 适合 LLM 战术指导
LLM 可以根据瓶颈分配 Goal：
```
LLM: "当前瓶颈是番茄不够，Agent 0 设置为 Get_Tomato"
LLM: "两个智能体都在切菜，Agent 1 改为 Assist_Assembly"
LLM: "盘子已经准备好，Agent 0 改为 Assemble_Dish"
```

### 4. 支持价值屏蔽机制
- 如果环境中没有番茄，`Get_Tomato` 的 V(s, g) 会很低
- Critic 可以学习到"没有盘子时 Assemble_Dish 无意义"
- 当 LLM 给出不合理的 Goal 时，RL 会自动抑制执行

## 实现变更

### 修改的文件
1. `pass_framework/goal_space.py` - 更新 Goal 定义（从 6 个增加到 12 个）
2. `tests/validate_goal_space.py` - 更新测试用例

### 代码改动
只需修改 `GoalSpace.__init__` 中的 `self.goals` 字典，**架构无需改动**！

### 验证结果
```
✓ Goal空间定义完整 (12个任务导向目标)
✓ 索引映射正确 (双向映射)
✓ Embedding层可训练 (梯度正常)
✓ 支持单智能体和多智能体场景
✓ 错误处理完善
✓ Goal与Overcooked宏动作对齐
```

## 与 PASS 框架的关系

### 上层（LLM）
- LLM 分析全局状态，识别瓶颈
- 输出：为每个智能体分配 Goal（如 `[Get_Tomato, Assist_Assembly]`）
- 频率：低频（每 30 秒或关键事件触发）

### 下层（RL）
- Actor 接收 Goal 作为条件输入：`π(a|s, g)`
- Critic 评估 Goal 的价值：`V(s, g)`
- 如果 Goal 不合理，Critic 会给出低价值，Actor 自动抑制

### 价值屏蔽示例
```python
# 场景：环境中没有番茄
LLM: "Agent 0 设置为 Get_Tomato"

# RL 的反应
V(s, "Get_Tomato") = -10  # Critic 学习到这个 Goal 无法完成
A(s, a) < 0               # 优势函数为负
π(a|s, "Get_Tomato") ↓    # Actor 降低执行概率

# 结果：智能体不会盲目执行，而是选择其他可行的动作
```

## 后续工作

### PHASE1 剩余任务
- [x] 任务 1.1：创建 Goal 空间模块 ✓
- [ ] 任务 2.1：修改 Actor 网络接收 Goal
- [ ] 任务 2.2：修改 Critic 网络接收 Goal
- [ ] 任务 3.1：修改 Buffer 存储 Goal
- [ ] 任务 3.2：修改训练流程

### 消融实验建议
1. **Goal 粒度对比**：6 个 vs 12 个 Goal
2. **Goal 类型对比**：任务导向 vs 角色导向
3. **Goal 切换频率**：固定间隔 vs 事件触发
4. **价值屏蔽效果**：有 vs 无价值屏蔽

## 参考文档
- `docs/GOAL_DESIGN_PROPOSAL.md` - 详细的设计方案和对比
- `docs/GOAL_SPACE_API.md` - API 文档
- `docs/PHASE1_DETAILED_PLAN.md` - 实现计划

## 总结

新的 Goal 设计：
1. ✅ 与 Overcooked 宏动作自然对齐
2. ✅ 支持多智能体协作语义
3. ✅ 适合 LLM 战术级指导
4. ✅ 支持价值屏蔽机制
5. ✅ 代码改动最小（只需修改 Goal 定义）

这个设计既保持了语义的高层次抽象（适合 LLM），又与底层宏动作有清晰的对应关系（适合 RL 学习）。
