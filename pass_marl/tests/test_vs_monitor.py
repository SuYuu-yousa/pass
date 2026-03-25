"""
Tests for ValueShieldingMonitor (Task 8.2).

Tests A_mean(g) segment computation, shielding_rate, and replan signaling.
"""

import pytest
import torch

from pass_marl.monitor.vs_monitor import ValueShieldingMonitor


class TestSegmentSplitting:
    """Test _split_segments correctly groups contiguous goal segments."""

    def test_single_segment(self):
        mon = ValueShieldingMonitor(n_agent=3)
        gids = torch.tensor([1, 1, 1, 1])
        advs = torch.tensor([0.5, 0.3, 0.7, 0.1])
        segs = mon._split_segments(gids, advs)
        assert len(segs) == 1
        assert segs[0][0] == 1
        assert abs(segs[0][1] - 0.4) < 1e-5

    def test_multiple_segments(self):
        mon = ValueShieldingMonitor(n_agent=3)
        gids = torch.tensor([1, 1, 2, 2, 2, 3])
        advs = torch.tensor([1.0, 3.0, -1.0, -3.0, -1.0, 2.0])
        segs = mon._split_segments(gids, advs)
        assert len(segs) == 3
        assert segs[0] == (1, 2.0)  # mean(1, 3) = 2
        assert abs(segs[1][1] - (-5.0 / 3)) < 1e-5  # mean(-1,-3,-1)
        assert segs[2] == (3, 2.0)

    def test_empty_input(self):
        mon = ValueShieldingMonitor(n_agent=3)
        segs = mon._split_segments(torch.tensor([]), torch.tensor([]))
        assert segs == []

    def test_alternating_goals(self):
        mon = ValueShieldingMonitor(n_agent=3)
        gids = torch.tensor([1, 2, 1, 2])
        advs = torch.tensor([1.0, -1.0, 2.0, -2.0])
        segs = mon._split_segments(gids, advs)
        assert len(segs) == 4
        assert segs[0] == (1, 1.0)
        assert segs[1] == (2, -1.0)
        assert segs[2] == (1, 2.0)
        assert segs[3] == (2, -2.0)


class TestAMeanComputation:
    """Test A_mean(g) is correctly computed per goal segment."""

    def test_positive_a_mean(self):
        mon = ValueShieldingMonitor(n_agent=1)
        gids = torch.tensor([1, 1, 1])
        advs = torch.tensor([1.0, 2.0, 3.0])
        mon.record_batch(0, gids, advs)
        diag = mon.get_diagnostics()
        assert 1 in diag["vs/per_goal_type_a_mean"]
        assert abs(diag["vs/per_goal_type_a_mean"][1] - 2.0) < 1e-5

    def test_negative_a_mean(self):
        mon = ValueShieldingMonitor(n_agent=1)
        gids = torch.tensor([2, 2])
        advs = torch.tensor([-1.0, -3.0])
        mon.record_batch(0, gids, advs)
        diag = mon.get_diagnostics()
        assert abs(diag["vs/per_goal_type_a_mean"][2] - (-2.0)) < 1e-5

    def test_mixed_segments(self):
        mon = ValueShieldingMonitor(n_agent=1)
        gids = torch.tensor([1, 1, 2, 2])
        advs = torch.tensor([1.0, 3.0, -1.0, -1.0])
        mon.record_batch(0, gids, advs)
        diag = mon.get_diagnostics()
        assert abs(diag["vs/per_goal_type_a_mean"][1] - 2.0) < 1e-5
        assert abs(diag["vs/per_goal_type_a_mean"][2] - (-1.0)) < 1e-5


class TestShieldingRate:
    """Test shielding_rate = fraction of segments with A_mean < 0."""

    def test_all_positive(self):
        mon = ValueShieldingMonitor(n_agent=1)
        gids = torch.tensor([1, 1, 2, 2])
        advs = torch.tensor([1.0, 1.0, 1.0, 1.0])
        mon.record_batch(0, gids, advs)
        diag = mon.get_diagnostics()
        assert diag["vs/shielding_rate"] == 0.0

    def test_all_negative(self):
        mon = ValueShieldingMonitor(n_agent=1)
        gids = torch.tensor([1, 1, 2, 2])
        advs = torch.tensor([-1.0, -1.0, -1.0, -1.0])
        mon.record_batch(0, gids, advs)
        diag = mon.get_diagnostics()
        assert diag["vs/shielding_rate"] == 1.0

    def test_half_suppressed(self):
        mon = ValueShieldingMonitor(n_agent=1)
        # Segment 1: goal=1, advs=[1,1] -> A_mean=1 (positive)
        # Segment 2: goal=2, advs=[-1,-1] -> A_mean=-1 (suppressed)
        gids = torch.tensor([1, 1, 2, 2])
        advs = torch.tensor([1.0, 1.0, -1.0, -1.0])
        mon.record_batch(0, gids, advs)
        diag = mon.get_diagnostics()
        assert abs(diag["vs/shielding_rate"] - 0.5) < 1e-5

    def test_no_data(self):
        mon = ValueShieldingMonitor(n_agent=1)
        diag = mon.get_diagnostics()
        assert diag["vs/shielding_rate"] == 0.0


class TestReplanSignal:
    """Test consecutive suppression triggers replan."""

    def test_no_replan_initially(self):
        mon = ValueShieldingMonitor(n_agent=3, replan_threshold=3)
        assert not mon.should_replan(0)
        assert not mon.should_replan(1)

    def test_replan_after_threshold(self):
        mon = ValueShieldingMonitor(n_agent=1, replan_threshold=3)
        # 3 consecutive negative segments
        for _ in range(3):
            gids = torch.tensor([1])
            advs = torch.tensor([-1.0])
            mon.record_batch(0, gids, advs)
        assert mon.should_replan(0)

    def test_replan_resets_on_positive(self):
        mon = ValueShieldingMonitor(n_agent=1, replan_threshold=3)
        # 2 negative
        for _ in range(2):
            mon.record_batch(0, torch.tensor([1]), torch.tensor([-1.0]))
        assert not mon.should_replan(0)
        # 1 positive resets counter
        mon.record_batch(0, torch.tensor([1]), torch.tensor([1.0]))
        assert not mon.should_replan(0)
        # 2 more negative — still not enough
        for _ in range(2):
            mon.record_batch(0, torch.tensor([1]), torch.tensor([-1.0]))
        assert not mon.should_replan(0)

    def test_per_agent_independence(self):
        mon = ValueShieldingMonitor(n_agent=2, replan_threshold=2)
        # Agent 0: 2 negative
        for _ in range(2):
            mon.record_batch(0, torch.tensor([1]), torch.tensor([-1.0]))
        # Agent 1: 1 negative
        mon.record_batch(1, torch.tensor([1]), torch.tensor([-1.0]))
        assert mon.should_replan(0)
        assert not mon.should_replan(1)


class TestDiagnosticsReset:
    """Test that get_diagnostics resets epoch counters."""

    def test_epoch_resets(self):
        mon = ValueShieldingMonitor(n_agent=1)
        mon.record_batch(0, torch.tensor([1, 1]), torch.tensor([1.0, 1.0]))
        diag1 = mon.get_diagnostics()
        assert diag1["vs/shielding_rate"] == 0.0
        assert 1 in diag1["vs/per_goal_type_a_mean"]

        # After reset, no data
        diag2 = mon.get_diagnostics()
        assert diag2["vs/shielding_rate"] == 0.0
        assert diag2["vs/per_goal_type_a_mean"] == {}

    def test_consecutive_suppressed_persists(self):
        """consecutive_suppressed should NOT reset on get_diagnostics."""
        mon = ValueShieldingMonitor(n_agent=1, replan_threshold=2)
        mon.record_batch(0, torch.tensor([1]), torch.tensor([-1.0]))
        mon.get_diagnostics()
        mon.record_batch(0, torch.tensor([1]), torch.tensor([-1.0]))
        # Should still count as 2 consecutive
        assert mon.should_replan(0)
