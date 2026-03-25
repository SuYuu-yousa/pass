"""
Tests for PASSLearner pseudo-termination GAE truncation.

Task 5.6: Unit tests for _get_gae truncation and goal_switch_mask generation.
Task 5.7: Property test — no goal switch equivalence with Learner_ACAC._get_gae.
"""

import importlib

import pytest
import torch

from hypothesis import given, settings, assume
from hypothesis import strategies as st

from acac.acac_marl.cores.acac.learner_acac import Learner_ACAC

_learner_mod = importlib.import_module("pass_marl.cores.pass.learner")
PASSLearner = _learner_mod.PASSLearner


# ============================================================
# Mock helpers
# ============================================================

class MockController:
    use_popart = False
    time_emb = False


class MockLearnerBase:
    """Minimal mock with attributes needed by _get_gae."""

    def __init__(self, gamma=0.99, gae_lambda=0.95):
        self.gamma = gamma
        self.GAE_lambda = gae_lambda
        self.device = "cpu"
        self.controller = MockController()


def build_discount(batch_size, max_epi_len, gamma):
    """Build the discount tensor as used in the real code."""
    return (
        torch.pow(torch.ones(batch_size, 1) * gamma, torch.arange(max_epi_len))
        .unsqueeze(-1)
    )


# ============================================================
# Task 5.6 — Unit tests
# ============================================================

class TestGAETruncationAtGoalSwitch:
    """Verify that _get_gae truncates GAE propagation at goal switch points."""

    def test_truncation_at_switch_point(self):
        """At a goal switch point, advantage = delta only (no carry from idx+1).

        Setup: 1 batch, 4 steps, goal switch at step 2.
        We manually compute expected advantages and compare.
        """
        mock = MockLearnerBase(gamma=0.99, gae_lambda=0.95)
        batch_size = 1
        max_epi_len = 4

        reward = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])  # (1,4,1)
        initial_value = torch.tensor([[[0.5]]])  # (1,1,1)
        bootstrap = torch.tensor([[[1.0], [1.5], [2.0], [2.5]]])  # (1,4,1)
        discount = build_discount(batch_size, max_epi_len, mock.gamma)
        terminate = torch.zeros(batch_size, max_epi_len, 1)
        epi_len = torch.tensor([4])

        # Goal switch at step 2 (meaning step 2 has a different goal than step 1)
        goal_switch_mask = torch.zeros(batch_size, max_epi_len, dtype=torch.bool)
        goal_switch_mask[0, 2] = True

        adv, Gt = PASSLearner._get_gae(
            mock, reward, initial_value, bootstrap, discount, terminate,
            epi_len, goal_switch_mask=goal_switch_mask
        )

        # Manually compute mac_discount
        mac_discount = discount / torch.cat(
            (mock.gamma ** -1 * torch.ones(1, 1, 1), discount[:, 0:-1, :]),
            axis=1
        )

        # Step 3 (end_step_idx = 3, last step, not terminated):
        # adv[3] = r[3] + mac_d[3]*bs[3] - bs[2]
        adv3 = reward[0, 3] + mac_discount[0, 3] * bootstrap[0, 3] - bootstrap[0, 2]

        # Step 2: goal_switch_mask[0][2] = True, but the truncation check is on idx+1.
        # In the backward loop for idx=2: idx+1=3, goal_switch_mask[0][3]=False
        # So step 2 propagates normally from step 3.
        # delta_2 = r[2] + mac_d[2]*bs[2] - bs[1]
        delta2 = reward[0, 2] + mac_discount[0, 2] * bootstrap[0, 2] - bootstrap[0, 1]
        adv2 = delta2 + mac_discount[0, 2] * mock.GAE_lambda * adv3

        # Step 1: idx=1, idx+1=2, goal_switch_mask[0][2]=True → TRUNCATE
        # delta_1 = r[1] + mac_d[1]*bs[1] - bs[0]
        delta1 = reward[0, 1] + mac_discount[0, 1] * bootstrap[0, 1] - bootstrap[0, 0]
        adv1 = delta1  # truncated, no carry from adv2

        # Step 0: idx=0, idx+1=1, goal_switch_mask[0][1]=False → normal
        # delta_0 = r[0] + mac_d[0]*bs[0] - initial_value
        delta0 = reward[0, 0] + mac_discount[0, 0] * bootstrap[0, 0] - initial_value[0]
        adv0 = delta0 + mac_discount[0, 0] * mock.GAE_lambda * adv1

        expected_adv = torch.stack([adv0.squeeze(), adv1.squeeze(),
                                    adv2.squeeze(), adv3.squeeze()])

        actual_adv = adv[0, :4, 0]
        assert torch.allclose(actual_adv, expected_adv, atol=1e-6), \
            f"Expected {expected_adv}, got {actual_adv}"

    def test_non_switch_points_propagate_normally(self):
        """At non-switch points, advantage = delta + gamma * GAE_lambda * adv[idx+1]."""
        mock = MockLearnerBase(gamma=0.99, gae_lambda=0.95)
        batch_size = 1
        max_epi_len = 3

        reward = torch.tensor([[[1.0], [2.0], [3.0]]])
        initial_value = torch.tensor([[[0.0]]])
        bootstrap = torch.tensor([[[0.5], [1.0], [1.5]]])
        discount = build_discount(batch_size, max_epi_len, mock.gamma)
        terminate = torch.zeros(batch_size, max_epi_len, 1)
        epi_len = torch.tensor([3])

        # No goal switches
        goal_switch_mask = torch.zeros(batch_size, max_epi_len, dtype=torch.bool)

        adv_pass, Gt_pass = PASSLearner._get_gae(
            mock, reward, initial_value, bootstrap, discount, terminate,
            epi_len, goal_switch_mask=goal_switch_mask
        )

        # Should match base class exactly
        adv_base, Gt_base = Learner_ACAC._get_gae(
            mock, reward, initial_value, bootstrap, discount, terminate, epi_len
        )

        assert torch.allclose(adv_pass, adv_base, atol=1e-6)
        assert torch.allclose(Gt_pass, Gt_base, atol=1e-6)

    def test_all_false_mask_matches_base(self):
        """When goal_switch_mask is all False, behavior matches original _get_gae."""
        mock = MockLearnerBase(gamma=0.99, gae_lambda=0.95)
        batch_size = 2
        max_epi_len = 5

        torch.manual_seed(42)
        reward = torch.randn(batch_size, max_epi_len, 1)
        initial_value = torch.randn(batch_size, 1, 1)
        bootstrap = torch.randn(batch_size, max_epi_len, 1)
        discount = build_discount(batch_size, max_epi_len, mock.gamma)
        terminate = torch.zeros(batch_size, max_epi_len, 1)
        epi_len = torch.tensor([5, 4])

        goal_switch_mask = torch.zeros(batch_size, max_epi_len, dtype=torch.bool)

        adv_pass, Gt_pass = PASSLearner._get_gae(
            mock, reward, initial_value, bootstrap, discount, terminate,
            epi_len, goal_switch_mask=goal_switch_mask
        )
        adv_base, Gt_base = Learner_ACAC._get_gae(
            mock, reward, initial_value, bootstrap, discount, terminate, epi_len
        )

        assert torch.allclose(adv_pass, adv_base, atol=1e-6)
        assert torch.allclose(Gt_pass, Gt_base, atol=1e-6)

    def test_none_mask_matches_base(self):
        """When goal_switch_mask is None, behavior matches original _get_gae."""
        mock = MockLearnerBase(gamma=0.99, gae_lambda=0.95)
        batch_size = 1
        max_epi_len = 4

        torch.manual_seed(123)
        reward = torch.randn(batch_size, max_epi_len, 1)
        initial_value = torch.randn(batch_size, 1, 1)
        bootstrap = torch.randn(batch_size, max_epi_len, 1)
        discount = build_discount(batch_size, max_epi_len, mock.gamma)
        terminate = torch.zeros(batch_size, max_epi_len, 1)
        epi_len = torch.tensor([4])

        adv_pass, Gt_pass = PASSLearner._get_gae(
            mock, reward, initial_value, bootstrap, discount, terminate,
            epi_len, goal_switch_mask=None
        )
        adv_base, Gt_base = Learner_ACAC._get_gae(
            mock, reward, initial_value, bootstrap, discount, terminate, epi_len
        )

        assert torch.allclose(adv_pass, adv_base, atol=1e-6)
        assert torch.allclose(Gt_pass, Gt_base, atol=1e-6)


class TestGoalSwitchMaskGeneration:
    """Verify goal_switch_mask generation logic from _squeeze_cen_exp."""

    def test_different_goal_ids_produce_true(self):
        """When adjacent steps have different goal_ids for any agent, mask is True."""
        # Simulate squeezed goal_ids: (batch=1, steps=4, agents=2)
        squ_gid = torch.tensor([[[1, 2], [1, 2], [1, 3], [2, 3]]])  # (1,4,2)

        goal_switch_mask = torch.zeros(squ_gid.shape[0], squ_gid.shape[1], dtype=torch.bool)
        if squ_gid.shape[1] > 1:
            changed = (squ_gid[:, 1:] != squ_gid[:, :-1]).any(dim=-1)
            goal_switch_mask[:, 1:] = changed

        # Step 0: always False (first step)
        assert goal_switch_mask[0, 0].item() is False
        # Step 1: [1,2] vs [1,2] → no change → False
        assert goal_switch_mask[0, 1].item() is False
        # Step 2: [1,2] vs [1,3] → agent 1 changed → True
        assert goal_switch_mask[0, 2].item() is True
        # Step 3: [1,3] vs [2,3] → agent 0 changed → True
        assert goal_switch_mask[0, 3].item() is True

    def test_first_step_always_false(self):
        """The first step is always False regardless of goal_ids."""
        squ_gid = torch.tensor([[[5, 5], [1, 1]]])  # (1,2,2)

        goal_switch_mask = torch.zeros(squ_gid.shape[0], squ_gid.shape[1], dtype=torch.bool)
        if squ_gid.shape[1] > 1:
            changed = (squ_gid[:, 1:] != squ_gid[:, :-1]).any(dim=-1)
            goal_switch_mask[:, 1:] = changed

        assert goal_switch_mask[0, 0].item() is False

    def test_same_goals_all_false(self):
        """When all goal_ids are the same across all steps, mask is all False."""
        squ_gid = torch.tensor([[[2, 3], [2, 3], [2, 3], [2, 3]]])  # (1,4,2)

        goal_switch_mask = torch.zeros(squ_gid.shape[0], squ_gid.shape[1], dtype=torch.bool)
        if squ_gid.shape[1] > 1:
            changed = (squ_gid[:, 1:] != squ_gid[:, :-1]).any(dim=-1)
            goal_switch_mask[:, 1:] = changed

        assert not goal_switch_mask.any()

    def test_multi_batch_mask(self):
        """Mask generation works correctly across multiple batches."""
        squ_gid = torch.tensor([
            [[1, 1], [1, 1], [2, 1]],  # batch 0: switch at step 2
            [[3, 3], [3, 3], [3, 3]],  # batch 1: no switches
        ])  # (2,3,2)

        goal_switch_mask = torch.zeros(squ_gid.shape[0], squ_gid.shape[1], dtype=torch.bool)
        if squ_gid.shape[1] > 1:
            changed = (squ_gid[:, 1:] != squ_gid[:, :-1]).any(dim=-1)
            goal_switch_mask[:, 1:] = changed

        # Batch 0
        assert not goal_switch_mask[0, 0]
        assert not goal_switch_mask[0, 1]
        assert goal_switch_mask[0, 2]
        # Batch 1: all False
        assert not goal_switch_mask[1].any()


class TestGAETruncationNumerical:
    """Numerical verification of truncation with hand-computed values."""

    def test_manual_4step_trajectory(self):
        """
        1-batch, 4-step trajectory with known values.
        goal_switch_mask[0][2] = True (switch at step 2).

        Use simple gamma=0.5, GAE_lambda=0.5 for easy manual computation.
        All mac_discount values are gamma (since discount ratio = gamma^t / gamma^(t-1) = gamma).
        """
        mock = MockLearnerBase(gamma=0.5, gae_lambda=0.5)
        batch_size = 1
        max_epi_len = 4

        reward = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])
        initial_value = torch.tensor([[[1.0]]])
        bootstrap = torch.tensor([[[2.0], [3.0], [4.0], [5.0]]])
        discount = build_discount(batch_size, max_epi_len, mock.gamma)
        terminate = torch.zeros(batch_size, max_epi_len, 1)
        epi_len = torch.tensor([4])

        goal_switch_mask = torch.zeros(batch_size, max_epi_len, dtype=torch.bool)
        goal_switch_mask[0, 2] = True

        adv, Gt = PASSLearner._get_gae(
            mock, reward, initial_value, bootstrap, discount, terminate,
            epi_len, goal_switch_mask=goal_switch_mask
        )

        # mac_discount[t] = discount[t] / discount[t-1] for t>0, discount[0] / (gamma^-1)
        # discount = [0.5^0, 0.5^1, 0.5^2, 0.5^3] = [1, 0.5, 0.25, 0.125]
        # mac_discount[0] = 1.0 / (1/0.5) = 1.0 / 2.0 = 0.5
        # mac_discount[1] = 0.5 / 1.0 = 0.5
        # mac_discount[2] = 0.25 / 0.5 = 0.5
        # mac_discount[3] = 0.125 / 0.25 = 0.5
        md = 0.5  # all mac_discounts are 0.5

        # Step 3 (last, not terminated):
        # adv[3] = r[3] + md*bs[3] - bs[2] = 4 + 0.5*5 - 4 = 2.5
        expected_adv3 = 4.0 + md * 5.0 - 4.0
        assert expected_adv3 == 2.5

        # Step 2: idx=2, idx+1=3, goal_switch_mask[0][3]=False → normal propagation
        # delta_2 = r[2] + md*bs[2] - bs[1] = 3 + 0.5*4 - 3 = 2.0
        # adv[2] = delta_2 + md * lam * adv[3] = 2.0 + 0.5*0.5*2.5 = 2.625
        delta2 = 3.0 + md * 4.0 - 3.0
        expected_adv2 = delta2 + md * mock.GAE_lambda * expected_adv3
        assert abs(expected_adv2 - 2.625) < 1e-6

        # Step 1: idx=1, idx+1=2, goal_switch_mask[0][2]=True → TRUNCATE
        # delta_1 = r[1] + md*bs[1] - bs[0] = 2 + 0.5*3 - 2 = 1.5
        # adv[1] = delta_1 (truncated)
        delta1 = 2.0 + md * 3.0 - 2.0
        expected_adv1 = delta1
        assert abs(expected_adv1 - 1.5) < 1e-6

        # Step 0: idx=0, idx+1=1, goal_switch_mask[0][1]=False → normal
        # delta_0 = r[0] + md*bs[0] - init_val = 1 + 0.5*2 - 1 = 1.0
        # adv[0] = delta_0 + md * lam * adv[1] = 1.0 + 0.5*0.5*1.5 = 1.375
        delta0 = 1.0 + md * 2.0 - 1.0
        expected_adv0 = delta0 + md * mock.GAE_lambda * expected_adv1
        assert abs(expected_adv0 - 1.375) < 1e-6

        expected = torch.tensor([expected_adv0, expected_adv1,
                                 expected_adv2, expected_adv3])
        actual = adv[0, :4, 0]
        assert torch.allclose(actual, expected, atol=1e-5), \
            f"Expected {expected}, got {actual}"

    def test_truncation_vs_no_truncation_differ(self):
        """With a goal switch, results differ from no-switch case."""
        mock = MockLearnerBase(gamma=0.99, gae_lambda=0.95)
        batch_size = 1
        max_epi_len = 4

        torch.manual_seed(7)
        reward = torch.randn(batch_size, max_epi_len, 1)
        initial_value = torch.randn(batch_size, 1, 1)
        bootstrap = torch.randn(batch_size, max_epi_len, 1)
        discount = build_discount(batch_size, max_epi_len, mock.gamma)
        terminate = torch.zeros(batch_size, max_epi_len, 1)
        epi_len = torch.tensor([4])

        mask_with_switch = torch.zeros(batch_size, max_epi_len, dtype=torch.bool)
        mask_with_switch[0, 2] = True

        mask_no_switch = torch.zeros(batch_size, max_epi_len, dtype=torch.bool)

        adv_switch, _ = PASSLearner._get_gae(
            mock, reward, initial_value, bootstrap, discount, terminate,
            epi_len, goal_switch_mask=mask_with_switch
        )
        adv_no_switch, _ = PASSLearner._get_gae(
            mock, reward, initial_value, bootstrap, discount, terminate,
            epi_len, goal_switch_mask=mask_no_switch
        )

        # Steps at and after the switch point should be the same (switch at 2 affects idx=1)
        # Step 3 and 2 should be the same (truncation only affects steps before the switch)
        assert torch.allclose(adv_switch[0, 3], adv_no_switch[0, 3], atol=1e-6)
        assert torch.allclose(adv_switch[0, 2], adv_no_switch[0, 2], atol=1e-6)
        # Step 1 should differ (truncated vs propagated)
        assert not torch.allclose(adv_switch[0, 1], adv_no_switch[0, 1], atol=1e-6)


# ============================================================
# Task 5.7 — Property-based test
# ============================================================

@st.composite
def gae_inputs(draw):
    """Generate valid random inputs for _get_gae testing.

    Constraints:
    - batch_size: 1-4
    - epi_len per batch: 2-10 (must be >= 2)
    - reward, bootstrap, initial_value: floats in (-5, 5)
    - terminate: all False (avoid terminal edge cases in comparison)
    - goal_switch_mask: all False (testing no-switch equivalence)
    """
    batch_size = draw(st.integers(min_value=1, max_value=4))
    epi_lens = [draw(st.integers(min_value=2, max_value=10))
                for _ in range(batch_size)]
    max_epi_len = max(epi_lens)

    gamma = draw(st.sampled_from([0.9, 0.95, 0.99, 0.999]))
    gae_lambda = draw(st.sampled_from([0.9, 0.95, 0.99, 1.0]))

    reward = torch.zeros(batch_size, max_epi_len, 1)
    bootstrap = torch.zeros(batch_size, max_epi_len, 1)
    initial_value = torch.zeros(batch_size, 1, 1)

    for b in range(batch_size):
        for t in range(epi_lens[b]):
            reward[b, t, 0] = draw(st.floats(min_value=-5.0, max_value=5.0,
                                              allow_nan=False, allow_infinity=False))
            bootstrap[b, t, 0] = draw(st.floats(min_value=-5.0, max_value=5.0,
                                                 allow_nan=False, allow_infinity=False))
        initial_value[b, 0, 0] = draw(st.floats(min_value=-5.0, max_value=5.0,
                                                  allow_nan=False, allow_infinity=False))

    terminate = torch.zeros(batch_size, max_epi_len, 1)
    discount = build_discount(batch_size, max_epi_len, gamma)
    epi_len_tensor = torch.tensor(epi_lens)
    goal_switch_mask = torch.zeros(batch_size, max_epi_len, dtype=torch.bool)

    return {
        "gamma": gamma,
        "gae_lambda": gae_lambda,
        "reward": reward,
        "initial_value": initial_value,
        "bootstrap": bootstrap,
        "discount": discount,
        "terminate": terminate,
        "epi_len": epi_len_tensor,
        "goal_switch_mask": goal_switch_mask,
    }


class TestNoGoalSwitchEquivalence:
    """
    Property 1: No goal switch equivalence.

    **Validates: Requirements 11.3**

    When goal_switch_mask is all False, PASSLearner._get_gae output must be
    EXACTLY equal to Learner_ACAC._get_gae output (given the same inputs).
    """

    @given(inputs=gae_inputs())
    @settings(max_examples=100, deadline=None)
    def test_no_switch_equivalence(self, inputs):
        """PASSLearner._get_gae == Learner_ACAC._get_gae when mask is all False."""
        mock = MockLearnerBase(gamma=inputs["gamma"], gae_lambda=inputs["gae_lambda"])

        adv_pass, Gt_pass = PASSLearner._get_gae(
            mock,
            inputs["reward"],
            inputs["initial_value"],
            inputs["bootstrap"],
            inputs["discount"],
            inputs["terminate"],
            inputs["epi_len"],
            goal_switch_mask=inputs["goal_switch_mask"],
        )

        adv_base, Gt_base = Learner_ACAC._get_gae(
            mock,
            inputs["reward"],
            inputs["initial_value"],
            inputs["bootstrap"],
            inputs["discount"],
            inputs["terminate"],
            inputs["epi_len"],
        )

        assert torch.allclose(adv_pass, adv_base, atol=1e-6), \
            f"Advantage mismatch: max diff = {(adv_pass - adv_base).abs().max()}"
        assert torch.allclose(Gt_pass, Gt_base, atol=1e-6), \
            f"Gt mismatch: max diff = {(Gt_pass - Gt_base).abs().max()}"
