"""GoalSpace: 面向 Overcooked 的语义目标类型集合。

提供目标名称与整数 ID 之间的双向映射，支持通过 JSON 配置文件扩展目标类型。
"""

import json
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class GoalSpace:
    """语义目标类型集合，管理目标名 ↔ 整数 ID 的双向映射。

    Attributes:
        DEFAULT_GOALS: 10 个默认目标类型（含 NONE=0）。
        goal_types: 当前生效的目标类型字典 {name: id}。
        n_types: 目标类型总数（含 NONE）。
    """

    DEFAULT_GOALS: Dict[str, int] = {
        "NONE":              0,   # 无目标（默认/warmup）
        "FOCUS_CHOP":        1,   # 专注切菜
        "FOCUS_PLATE":       2,   # 专注装盘
        "FOCUS_DELIVER":     3,   # 专注送餐
        "FETCH_LETTUCE":     4,   # 去拿生菜
        "FETCH_ONION":       5,   # 去拿洋葱
        "FETCH_TOMATO":      6,   # 去拿番茄
        "COORDINATE_CHOP":   7,   # 协调切菜（多人分工）
        "COORDINATE_PLATE":  8,   # 协调装盘
        "CLEAR_PATH":        9,   # 让路/避免碰撞
    }

    def __init__(self, config_path: Optional[str] = None):
        """初始化目标空间。

        Args:
            config_path: 可选的 JSON 配置文件路径，用于扩展目标类型。
                JSON 格式示例: {"FETCH_PLATE": 10, "COORDINATE_DELIVER": 11}
        """
        self.goal_types: Dict[str, int] = dict(self.DEFAULT_GOALS)

        if config_path is not None:
            self._load_config(config_path)

        # 构建反向映射 id → name
        self._id_to_name: Dict[int, str] = {v: k for k, v in self.goal_types.items()}
        self.n_types: int = len(self.goal_types)

    def _load_config(self, config_path: str) -> None:
        """从 JSON 文件加载自定义目标类型并合并。"""
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                custom_goals: Dict[str, int] = json.load(f)

            if not isinstance(custom_goals, dict):
                logger.warning(
                    "Goal config at '%s' is not a dict, skipping.", config_path
                )
                return

            for name, goal_id in custom_goals.items():
                if not isinstance(name, str) or not isinstance(goal_id, int):
                    logger.warning(
                        "Skipping invalid goal entry: %s -> %s", name, goal_id
                    )
                    continue
                if goal_id < 0:
                    logger.warning(
                        "Skipping goal '%s' with negative id %d", name, goal_id
                    )
                    continue
                self.goal_types[name] = goal_id

        except FileNotFoundError:
            logger.warning("Goal config file not found: '%s', using defaults.", config_path)
        except json.JSONDecodeError as e:
            logger.warning("Failed to parse goal config '%s': %s, using defaults.", config_path, e)
        except Exception as e:
            logger.warning("Unexpected error loading goal config '%s': %s, using defaults.", config_path, e)

    def encode(self, goal_name: str) -> int:
        """目标名 → 整数 ID。

        Args:
            goal_name: 目标名称（如 "FOCUS_CHOP"）。

        Returns:
            对应的整数 ID。

        Raises:
            KeyError: 目标名不存在。
        """
        if goal_name not in self.goal_types:
            raise KeyError(f"Unknown goal name: '{goal_name}'. Available: {list(self.goal_types.keys())}")
        return self.goal_types[goal_name]

    def decode(self, goal_id: int) -> str:
        """整数 ID → 目标名。

        Args:
            goal_id: 目标整数 ID。

        Returns:
            对应的目标名称。

        Raises:
            KeyError: 目标 ID 不存在。
        """
        if goal_id not in self._id_to_name:
            raise KeyError(f"Unknown goal id: {goal_id}. Available: {list(self._id_to_name.keys())}")
        return self._id_to_name[goal_id]

    def get_goal_names(self) -> List[str]:
        """返回所有可用目标名（不含 NONE），供 LLM prompt 使用。"""
        return [name for name in self.goal_types if name != "NONE"]
