"""
ValueShieldingMonitor: Per-goal advantage tracking and replan signaling.

Tracks A_mean(g) for each goal segment, computes shielding_rate,
and signals when consecutive suppressed goals exceed a threshold.
"""

import logging
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


class ValueShieldingMonitor:
    """Monitor per-goal advantage for Value Shielding diagnostics.

    For each agent, tracks consecutive goal segments where A_mean < 0
    (suppressed). When consecutive suppressed count exceeds replan_threshold,
    signals that SMC should replan.

    Args:
        n_agent: Number of agents.
        replan_threshold: Consecutive suppressed segments before replan signal.
    """

    def __init__(self, n_agent: int, replan_threshold: int = 3):
        self.n_agent = n_agent
        self.replan_threshold = replan_threshold

        # Per-agent consecutive suppressed count
        self.consecutive_suppressed: List[int] = [0] * n_agent

        # Per goal_type aggregated stats: {goal_id: [a_mean_values]}
        self.goal_type_advantages: Dict[int, List[float]] = defaultdict(list)

        # Epoch records for shielding_rate calculation
        self._epoch_segment_count = 0
        self._epoch_suppressed_count = 0

    def record_batch(self, agent_idx: int,
                     goal_ids_seq: torch.Tensor,
                     advantages_seq: torch.Tensor) -> None:
        """Record a batch of per-agent goal segments and advantages.

        Splits advantages_seq into contiguous segments by goal_id,
        computes A_mean for each segment, and updates statistics.

        Args:
            agent_idx: Which agent this data belongs to.
            goal_ids_seq: (seq_len,) or (batch, seq_len) tensor of goal IDs.
            advantages_seq: Same shape tensor of advantage values.
        """
        # Flatten to 1D if batched
        gids = goal_ids_seq.detach().cpu().view(-1).long()
        advs = advantages_seq.detach().cpu().view(-1).float()

        if gids.numel() == 0:
            return

        # Split into contiguous segments by goal_id
        segments = self._split_segments(gids, advs)

        for goal_id, a_mean in segments:
            # ISSUE-3 fix: skip padding segments where goal_id=0 (NONE)
            if goal_id == 0:
                continue
            self._epoch_segment_count += 1
            self.goal_type_advantages[goal_id].append(a_mean)

            if a_mean < 0:
                self._epoch_suppressed_count += 1
                self.consecutive_suppressed[agent_idx] += 1
            else:
                self.consecutive_suppressed[agent_idx] = 0

    def _split_segments(self, gids: torch.Tensor,
                        advs: torch.Tensor) -> List[Tuple[int, float]]:
        """Split into contiguous segments by goal_id, return (goal_id, A_mean)."""
        segments = []
        n = gids.numel()
        if n == 0:
            return segments

        seg_start = 0
        cur_gid = gids[0].item()

        for i in range(1, n):
            gid = gids[i].item()
            if gid != cur_gid:
                # End of segment
                seg_advs = advs[seg_start:i]
                a_mean = seg_advs.mean().item()
                segments.append((cur_gid, a_mean))
                seg_start = i
                cur_gid = gid

        # Last segment
        seg_advs = advs[seg_start:n]
        a_mean = seg_advs.mean().item()
        segments.append((cur_gid, a_mean))

        return segments

    def should_replan(self, agent_idx: int) -> bool:
        """Check if agent has been suppressed enough to trigger replan."""
        return self.consecutive_suppressed[agent_idx] >= self.replan_threshold

    def get_diagnostics(self) -> Dict:
        """Return diagnostics dict and reset epoch counters.

        Returns dict with:
            vs/shielding_rate: fraction of segments with A_mean < 0
            vs/per_goal_type_a_mean: {goal_id: mean_advantage}
            vs/replan_triggered: list of bools per agent
        """
        # Shielding rate
        if self._epoch_segment_count > 0:
            shielding_rate = self._epoch_suppressed_count / self._epoch_segment_count
        else:
            shielding_rate = 0.0

        # Per goal type mean advantage
        per_goal = {}
        for gid, vals in self.goal_type_advantages.items():
            if vals:
                per_goal[gid] = sum(vals) / len(vals)

        # Replan triggered
        replan = [self.should_replan(i) for i in range(self.n_agent)]

        diag = {
            "vs/shielding_rate": shielding_rate,
            "vs/per_goal_type_a_mean": per_goal,
            "vs/replan_triggered": replan,
        }

        # Reset epoch counters
        self._epoch_segment_count = 0
        self._epoch_suppressed_count = 0
        self.goal_type_advantages = defaultdict(list)

        return diag

    def reset(self) -> None:
        """Full reset of all state."""
        self.consecutive_suppressed = [0] * self.n_agent
        self.goal_type_advantages = defaultdict(list)
        self._epoch_segment_count = 0
        self._epoch_suppressed_count = 0
