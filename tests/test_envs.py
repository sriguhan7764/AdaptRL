"""Tests for task distribution and environment wrappers.

MuJoCo-dependent tests are gated with pytest.importorskip so the full
test suite still passes in environments without MuJoCo installed.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ---------------------------------------------------------------------------
# Skip entire module if mujoco / gymnasium is unavailable
# ---------------------------------------------------------------------------

gymnasium = pytest.importorskip(
    "gymnasium",
    reason="gymnasium not installed — skipping env tests",
)
mujoco = pytest.importorskip(
    "mujoco",
    reason="mujoco not installed — skipping env tests",
)


from adaptrl.envs.halfcheetah_tasks import (
    HalfCheetahVelocityTask,
    HalfCheetahDirectionTask,
    HalfCheetahCrippleTask,
)
from adaptrl.envs.ant_tasks import AntVelocityTask, AntGoalTask
from adaptrl.envs.task_distribution import TaskDistribution


# ---------------------------------------------------------------------------
# HalfCheetah wrappers
# ---------------------------------------------------------------------------

class TestHalfCheetahVelocityTask:
    def test_reset_returns_obs(self):
        env = HalfCheetahVelocityTask(target_velocity=1.0)
        obs, info = env.reset()
        assert obs.ndim == 1
        assert obs.shape == env.observation_space.shape
        env.close()

    def test_step_returns_tuple(self):
        env = HalfCheetahVelocityTask(target_velocity=2.0)
        env.reset()
        action = env.action_space.sample()
        result = env.step(action)
        assert len(result) == 5  # obs, reward, terminated, truncated, info
        env.close()

    def test_reward_type(self):
        env = HalfCheetahVelocityTask(target_velocity=1.5)
        env.reset()
        _, reward, _, _, _ = env.step(env.action_space.sample())
        assert isinstance(reward, float)
        env.close()

    def test_task_config_type(self):
        env = HalfCheetahVelocityTask(target_velocity=1.0)
        cfg = env.task_config
        assert isinstance(cfg, dict)
        assert cfg["type"] == "velocity"
        assert cfg["target_velocity"] == 1.0
        env.close()


class TestHalfCheetahDirectionTask:
    def test_positive_direction(self):
        env = HalfCheetahDirectionTask(direction=1)
        obs, _ = env.reset()
        assert obs.shape == env.observation_space.shape
        env.close()

    def test_negative_direction(self):
        env = HalfCheetahDirectionTask(direction=-1)
        cfg = env.task_config
        assert cfg["direction"] == -1
        env.close()

    def test_invalid_direction_raises(self):
        with pytest.raises(AssertionError):
            HalfCheetahDirectionTask(direction=0)


class TestHalfCheetahCrippleTask:
    def test_cripple_joint_0(self):
        env = HalfCheetahCrippleTask(cripple_joint=0)
        obs, _ = env.reset()
        action = env.action_space.sample()
        obs2, reward, _, _, info = env.step(action)
        assert isinstance(reward, float)
        assert info["cripple_joint"] == 0
        env.close()

    def test_invalid_joint_raises(self):
        with pytest.raises(AssertionError):
            HalfCheetahCrippleTask(cripple_joint=6)

    def test_task_config_has_joint_name(self):
        env = HalfCheetahCrippleTask(cripple_joint=3)
        cfg = env.task_config
        assert "joint_name" in cfg
        assert cfg["joint_name"] == "fthigh"
        env.close()


# ---------------------------------------------------------------------------
# Ant wrappers
# ---------------------------------------------------------------------------

class TestAntVelocityTask:
    def test_reset_and_step(self):
        env = AntVelocityTask(target_velocity=1.0)
        obs, _ = env.reset()
        assert obs.shape == env.observation_space.shape
        action = env.action_space.sample()
        obs2, reward, _, _, _ = env.step(action)
        assert isinstance(reward, float)
        env.close()

    def test_task_config(self):
        env = AntVelocityTask(target_velocity=2.5)
        cfg = env.task_config
        assert cfg["type"] == "velocity"
        assert cfg["target_velocity"] == 2.5
        env.close()


class TestAntGoalTask:
    def test_fixed_goal(self):
        goal = np.array([3.0, 4.0], dtype=np.float32)
        env = AntGoalTask(goal_position=goal, randomize_goal=False)
        obs, info = env.reset()
        np.testing.assert_allclose(info["goal_position"], [3.0, 4.0])
        env.close()

    def test_randomize_goal(self):
        env = AntGoalTask(randomize_goal=True, goal_radius=5.0)
        obs1, info1 = env.reset()
        obs2, info2 = env.reset()
        # Goals may differ across resets (with high probability for random goals)
        # We just check both are within goal_radius
        for info in [info1, info2]:
            gp = np.array(info["goal_position"])
            assert np.linalg.norm(gp) <= 5.0 + 1e-5
        env.close()

    def test_step_returns_dist_in_info(self):
        env = AntGoalTask(goal_position=np.array([1.0, 0.0]))
        env.reset()
        _, _, _, _, info = env.step(env.action_space.sample())
        assert "dist_to_goal" in info
        assert isinstance(info["dist_to_goal"], float)
        env.close()


# ---------------------------------------------------------------------------
# TaskDistribution
# ---------------------------------------------------------------------------

class TestTaskDistribution:
    def test_sample_task_returns_env(self):
        task_configs = [
            {"type": "velocity", "target_velocity": 1.0},
            {"type": "velocity", "target_velocity": 2.0},
        ]
        dist = TaskDistribution("halfcheetah", task_configs, seed=0)
        env = dist.sample_task()
        assert hasattr(env, "step")
        assert hasattr(env, "reset")
        env.close()

    def test_sample_tasks_returns_list(self):
        task_configs = [{"type": "velocity", "target_velocity": 1.0}]
        dist = TaskDistribution("halfcheetah", task_configs, seed=1)
        envs = dist.sample_tasks(5)
        assert len(envs) == 5
        for env in envs:
            env.close()

    def test_get_task_description_velocity(self):
        task_configs = [{"type": "velocity", "target_velocity": 1.5}]
        dist = TaskDistribution("halfcheetah", task_configs)
        env = dist.sample_task()
        desc = dist.get_task_description(env)
        assert "velocity" in desc.lower() or "halfcheetah" in desc.lower()
        env.close()

    def test_get_task_description_direction(self):
        task_configs = [{"type": "direction", "direction": -1}]
        dist = TaskDistribution("halfcheetah", task_configs)
        env = dist.sample_task()
        desc = dist.get_task_description(env)
        assert "backward" in desc.lower() or "direction" in desc.lower()
        env.close()

    def test_invalid_env_raises(self):
        with pytest.raises(AssertionError):
            TaskDistribution("cartpole", [{"type": "velocity"}])

    def test_invalid_task_type_raises(self):
        with pytest.raises(AssertionError):
            TaskDistribution("halfcheetah", [{"type": "nonexistent"}])

    def test_num_task_types(self):
        configs = [
            {"type": "velocity", "target_velocity": 1.0},
            {"type": "velocity", "target_velocity": 2.0},
            {"type": "direction", "direction": 1},
        ]
        dist = TaskDistribution("halfcheetah", configs)
        assert dist.num_task_types == 3

    def test_ant_task_distribution(self):
        task_configs = [
            {"type": "velocity", "target_velocity": 1.0},
            {"type": "goal", "goal_radius": 5.0},
        ]
        dist = TaskDistribution("ant", task_configs, seed=0)
        env = dist.sample_task()
        obs, _ = env.reset()
        assert obs.ndim == 1
        env.close()
