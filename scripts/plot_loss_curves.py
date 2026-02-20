#!/usr/bin/env python3
"""
绘制 progress.csv 中的 Actor Loss 与 Critic Loss 曲线，并做简单平滑处理。

示例：
    python scripts/plot_loss_curves.py \\
        --csv /path/to/progress.csv \\
        --window 50 \\
        --output /tmp/loss_curve.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import pandas as pd


def find_actor_columns(columns: List[str]) -> List[str]:
    """自动匹配所有 Agent*/ActorLoss 列。"""
    return [c for c in columns if c.startswith("Agent") and c.endswith("/ActorLoss")]


def smooth(series: pd.Series, window: int) -> pd.Series:
    """简单滚动平均，窗口最小为 1。"""
    window = max(1, window)
    return series.rolling(window=window, min_periods=1).mean()


def main():
    parser = argparse.ArgumentParser(description="Plot smoothed actor & critic loss from progress.csv")
    parser.add_argument("--csv", type=Path, required=True, help="progress.csv 路径")
    parser.add_argument(
        "--window",
        type=int,
        default=50,
        help="平滑窗口大小（episode 数），默认为 50",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="保存图片的路径，省略则显示在窗口中",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="ACAC Loss Curves",
        help="图标题",
    )
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"找不到 CSV：{args.csv}")

    df = pd.read_csv(args.csv)
    episodes = df.get("Episodes")
    if episodes is None:
        episodes = pd.RangeIndex(start=1, stop=len(df) + 1, step=1)

    actor_cols = find_actor_columns(df.columns.tolist())
    if not actor_cols:
        raise ValueError("progress.csv 中未找到 Agent*/ActorLoss 列")

    critic_col = "Joint/CriticLoss"
    if critic_col not in df.columns:
        raise ValueError("progress.csv 中未找到 Joint/CriticLoss 列")

    plt.figure(figsize=(10, 6))
    ax1 = plt.subplot(2, 1, 1)
    for col in actor_cols:
        ax1.plot(episodes, smooth(df[col], args.window), label=col)
    ax1.set_ylabel("Actor Loss")
    ax1.set_title(args.title)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize="small")

    ax2 = plt.subplot(2, 1, 2, sharex=ax1)
    ax2.plot(episodes, smooth(df[critic_col], args.window), color="tab:red", label=critic_col)
    ax2.set_xlabel("Episodes")
    ax2.set_ylabel("Critic Loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize="small")

    plt.tight_layout()

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.output, dpi=300, bbox_inches="tight")
        print(f"✓ 已保存图像到 {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()










