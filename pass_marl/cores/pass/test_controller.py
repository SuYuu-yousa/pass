"""Tests for PASSMAC Controller."""

import importlib

import pytest

# 'pass' is a Python keyword, so we use importlib for the import
_mod = importlib.import_module("pass_marl.cores.pass.controller")
PASSMAC = _mod.PASSMAC


class _FakeEnv:
    """Minimal env stub with attributes MAC reads."""

    def __init__(self, n_agent=3, obs_size=None, n_action=None):
        self.n_agent = n_agent
        self.obs_size = obs_size or [32, 32, 32]
        self.n_action = n_action or [14, 14, 15]


def _make_passmac(n_goal_types=0, obs_last_action=False, env=None):
    """Build a PASSMAC without triggering the heavy _build_agent / _init_critic."""
    obj = object.__new__(PASSMAC)
    obj.n_goal_types = n_goal_types
    obj.env = env or _FakeEnv()
    obj.obs_last_action = obs_last_action
    return obj


class TestActorInputShape:
    """_get_actor_input_shape returns base + n_goal_types."""

    def test_zero_goal_types_matches_base(self):
        mac = _make_passmac(n_goal_types=0)
        for idx in range(mac.env.n_agent):
            assert mac._get_actor_input_shape(idx) == mac.env.obs_size[idx]

    def test_nonzero_goal_types(self):
        mac = _make_passmac(n_goal_types=10)
        for idx in range(mac.env.n_agent):
            assert mac._get_actor_input_shape(idx) == mac.env.obs_size[idx] + 10

    def test_with_last_action(self):
        mac = _make_passmac(n_goal_types=5, obs_last_action=True)
        for idx in range(mac.env.n_agent):
            expected = mac.env.obs_size[idx] + mac.env.n_action[idx] + 5
            assert mac._get_actor_input_shape(idx) == expected

    def test_heterogeneous_obs(self):
        env = _FakeEnv(n_agent=2, obs_size=[16, 24], n_action=[5, 8])
        mac = _make_passmac(n_goal_types=3, env=env)
        assert mac._get_actor_input_shape(0) == 19
        assert mac._get_actor_input_shape(1) == 27


class TestCriticInputShape:
    """_get_critic_input_shape returns [dim + n_goal_types for dim in base]."""

    def test_zero_goal_types_matches_base(self):
        mac = _make_passmac(n_goal_types=0)
        assert mac._get_critic_input_shape() == mac.env.obs_size

    def test_nonzero_goal_types(self):
        mac = _make_passmac(n_goal_types=10)
        expected = [32 + 10, 32 + 10, 32 + 10]
        assert mac._get_critic_input_shape() == expected

    def test_with_last_action(self):
        mac = _make_passmac(n_goal_types=5, obs_last_action=True)
        expected = [32 + 14 + 5, 32 + 14 + 5, 32 + 15 + 5]
        assert mac._get_critic_input_shape() == expected

    def test_heterogeneous_obs(self):
        env = _FakeEnv(n_agent=2, obs_size=[16, 24], n_action=[5, 8])
        mac = _make_passmac(n_goal_types=3, env=env)
        assert mac._get_critic_input_shape() == [19, 27]


class TestBackwardCompatibility:
    """When n_goal_types=0, PASSMAC behaves identically to MAC."""

    def test_actor_shape_same_as_mac(self):
        mac = _make_passmac(n_goal_types=0)
        for idx in range(mac.env.n_agent):
            assert mac._get_actor_input_shape(idx) == mac.env.obs_size[idx]

    def test_critic_shape_same_as_mac(self):
        mac = _make_passmac(n_goal_types=0)
        assert mac._get_critic_input_shape() == mac.env.obs_size

    def test_actor_shape_with_last_action_same_as_mac(self):
        mac = _make_passmac(n_goal_types=0, obs_last_action=True)
        for idx in range(mac.env.n_agent):
            expected = mac.env.obs_size[idx] + mac.env.n_action[idx]
            assert mac._get_actor_input_shape(idx) == expected

    def test_critic_shape_with_last_action_same_as_mac(self):
        mac = _make_passmac(n_goal_types=0, obs_last_action=True)
        expected = [o + a for o, a in zip(mac.env.obs_size, mac.env.n_action)]
        assert mac._get_critic_input_shape() == expected
