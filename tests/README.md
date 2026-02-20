# PASS Framework Tests

This directory contains test files for the PASS framework.

## 测试文件说明

### 快速验证测试
- **quick_validation_test.py** - 快速验证Goal机制是否工作 (10-15分钟)
- **test_path_fix.py** - 测试输出路径配置是否正确

### 实验配置
- **optimal_test_scenario.py** - 最优测试场景配置，预期改进最明显

## 运行测试

```bash
# 快速验证Goal机制
python tests/quick_validation_test.py

# 验证路径配置
python tests/test_path_fix.py

# 查看最优测试场景
python tests/optimal_test_scenario.py
```

## 测试顺序建议

1. **test_path_fix.py** - 确保输出路径正确
2. **quick_validation_test.py** - 验证核心机制
3. **optimal_test_scenario.py** - 了解最佳实验设置
