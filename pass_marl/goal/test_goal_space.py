"""Tests for GoalSpace module."""

import json
import os
import tempfile

import pytest

from pass_marl.goal.goal_space import GoalSpace


class TestGoalSpaceDefaults:
    """Test GoalSpace with default goals only."""

    def test_default_goal_count(self):
        gs = GoalSpace()
        assert gs.n_types == 10

    def test_default_goals_present(self):
        gs = GoalSpace()
        expected = [
            "NONE", "FOCUS_CHOP", "FOCUS_PLATE", "FOCUS_DELIVER",
            "FETCH_LETTUCE", "FETCH_ONION", "FETCH_TOMATO",
            "COORDINATE_CHOP", "COORDINATE_PLATE", "CLEAR_PATH",
        ]
        for name in expected:
            assert name in gs.goal_types

    def test_none_is_zero(self):
        gs = GoalSpace()
        assert gs.encode("NONE") == 0

    def test_clear_path_is_nine(self):
        gs = GoalSpace()
        assert gs.encode("CLEAR_PATH") == 9


class TestEncodeDecode:
    """Test bidirectional mapping."""

    def test_encode_all_defaults(self):
        gs = GoalSpace()
        for name, expected_id in GoalSpace.DEFAULT_GOALS.items():
            assert gs.encode(name) == expected_id

    def test_decode_all_defaults(self):
        gs = GoalSpace()
        for name, goal_id in GoalSpace.DEFAULT_GOALS.items():
            assert gs.decode(goal_id) == name

    def test_encode_unknown_raises(self):
        gs = GoalSpace()
        with pytest.raises(KeyError, match="Unknown goal name"):
            gs.encode("NONEXISTENT")

    def test_decode_unknown_raises(self):
        gs = GoalSpace()
        with pytest.raises(KeyError, match="Unknown goal id"):
            gs.decode(999)

    def test_roundtrip(self):
        gs = GoalSpace()
        for name in gs.goal_types:
            assert gs.decode(gs.encode(name)) == name


class TestGetGoalNames:
    """Test get_goal_names interface."""

    def test_excludes_none(self):
        gs = GoalSpace()
        names = gs.get_goal_names()
        assert "NONE" not in names

    def test_returns_nine_names(self):
        gs = GoalSpace()
        names = gs.get_goal_names()
        assert len(names) == 9

    def test_all_non_none_present(self):
        gs = GoalSpace()
        names = gs.get_goal_names()
        for name in GoalSpace.DEFAULT_GOALS:
            if name != "NONE":
                assert name in names


class TestJsonConfig:
    """Test JSON config file extension."""

    def test_extend_with_valid_config(self):
        custom = {"FETCH_PLATE": 10, "COORDINATE_DELIVER": 11}
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(custom, f)
            f.flush()
            path = f.name

        try:
            gs = GoalSpace(config_path=path)
            assert gs.n_types == 12
            assert gs.encode("FETCH_PLATE") == 10
            assert gs.decode(11) == "COORDINATE_DELIVER"
            # defaults still present
            assert gs.encode("FOCUS_CHOP") == 1
        finally:
            os.unlink(path)

    def test_missing_config_uses_defaults(self):
        gs = GoalSpace(config_path="/nonexistent/path.json")
        assert gs.n_types == 10

    def test_invalid_json_uses_defaults(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            f.write("not valid json{{{")
            f.flush()
            path = f.name

        try:
            gs = GoalSpace(config_path=path)
            assert gs.n_types == 10
        finally:
            os.unlink(path)

    def test_non_dict_json_uses_defaults(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump([1, 2, 3], f)
            f.flush()
            path = f.name

        try:
            gs = GoalSpace(config_path=path)
            assert gs.n_types == 10
        finally:
            os.unlink(path)

    def test_override_default_goal(self):
        """Config can override a default goal's ID."""
        custom = {"FOCUS_CHOP": 99}
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(custom, f)
            f.flush()
            path = f.name

        try:
            gs = GoalSpace(config_path=path)
            assert gs.encode("FOCUS_CHOP") == 99
        finally:
            os.unlink(path)

    def test_skips_invalid_entries(self):
        """Invalid entries (non-string keys, non-int values) are skipped."""
        custom = {"VALID_GOAL": 10, "BAD_GOAL": "not_an_int"}
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(custom, f)
            f.flush()
            path = f.name

        try:
            gs = GoalSpace(config_path=path)
            assert gs.encode("VALID_GOAL") == 10
            assert "BAD_GOAL" not in gs.goal_types
        finally:
            os.unlink(path)

    def test_extended_goals_in_get_goal_names(self):
        custom = {"FETCH_PLATE": 10}
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(custom, f)
            f.flush()
            path = f.name

        try:
            gs = GoalSpace(config_path=path)
            names = gs.get_goal_names()
            assert "FETCH_PLATE" in names
            assert "NONE" not in names
        finally:
            os.unlink(path)
