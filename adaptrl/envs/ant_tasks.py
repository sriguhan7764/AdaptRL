"""Ant task wrappers for meta-learning."""
import numpy as np
import gymnasium as gym
from typing import Dict, Any, Tuple, Optional


class AntVelocityTask(gym.Wrapper):
    """
    Ant task where the reward tracks a target forward (x-axis) velocity.

    Reward = -|x_velocity - target_velocity| + survive_bonus - ctrl_cost
    """

    def __init__(
        self,
        target_velocity: float = 1.0,
        ctrl_cost_coef: float = 0.5,
        survive_reward: float = 1.0,
    ):
        env = gym.make("Ant-v4", use_contact_forces=False)
        super().__init__(env)
        self.target_velocity = target_velocity
        self.ctrl_cost_coef = ctrl_cost_coef
        self.survive_reward = survive_reward
        self._task_config = {
            "type": "velocity",
            "target_velocity": target_velocity,
            "ctrl_cost_coef": ctrl_cost_coef,
        }

    @property
    def task_config(self) -> Dict[str, Any]:
        return self._task_config

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        obs, _, terminated, truncated, info = self.env.step(action)
        x_velocity = info.get("x_velocity", 0.0)
        velocity_reward = -abs(x_velocity - self.target_velocity)
        ctrl_cost = self.ctrl_cost_coef * np.sum(np.square(action))
        reward = velocity_reward + self.survive_reward - ctrl_cost
        info["x_velocity"] = x_velocity
        info["velocity_reward"] = velocity_reward
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict]:
        return self.env.reset(**kwargs)


class AntGoalTask(gym.Wrapper):
    """
    Ant task where the agent must navigate to a goal position in the XY plane.

    Reward = -||xy_pos - goal_pos||_2 + survive_bonus - ctrl_cost

    The goal position is randomized on each episode reset if
    ``randomize_goal=True``.
    """

    def __init__(
        self,
        goal_position: Optional[np.ndarray] = None,
        goal_radius: float = 5.0,
        ctrl_cost_coef: float = 0.5,
        survive_reward: float = 1.0,
        randomize_goal: bool = True,
    ):
        env = gym.make("Ant-v4", use_contact_forces=False)
        super().__init__(env)
        self.goal_radius = goal_radius
        self.ctrl_cost_coef = ctrl_cost_coef
        self.survive_reward = survive_reward
        self.randomize_goal = randomize_goal

        if goal_position is not None:
            self._goal = np.array(goal_position, dtype=np.float32)
        else:
            self._goal = self._sample_goal()

        self._task_config = {
            "type": "goal",
            "goal_position": self._goal.tolist(),
            "goal_radius": goal_radius,
        }

    @property
    def task_config(self) -> Dict[str, Any]:
        self._task_config["goal_position"] = self._goal.tolist()
        return self._task_config

    def _sample_goal(self) -> np.ndarray:
        """Sample a random goal position within a circle of radius goal_radius."""
        angle = np.random.uniform(0, 2 * np.pi)
        r = self.goal_radius * np.sqrt(np.random.uniform(0, 1))
        return np.array([r * np.cos(angle), r * np.sin(angle)], dtype=np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        obs, _, terminated, truncated, info = self.env.step(action)
        # Ant-v4 observation: [x, y, z, quat(4), ...] — position is obs[0:2]
        xy_pos = obs[:2]
        dist_to_goal = float(np.linalg.norm(xy_pos - self._goal))
        goal_reward = -dist_to_goal
        ctrl_cost = self.ctrl_cost_coef * np.sum(np.square(action))
        reward = goal_reward + self.survive_reward - ctrl_cost
        info["dist_to_goal"] = dist_to_goal
        info["goal_position"] = self._goal.tolist()
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict]:
        if self.randomize_goal:
            self._goal = self._sample_goal()
        obs, info = self.env.reset(**kwargs)
        info["goal_position"] = self._goal.tolist()
        return obs, info
