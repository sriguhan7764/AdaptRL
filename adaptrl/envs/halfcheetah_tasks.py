"""HalfCheetah task wrappers for meta-learning."""
import numpy as np
import gymnasium as gym
from typing import Dict, Any, Tuple, Optional


class HalfCheetahVelocityTask(gym.Wrapper):
    """
    HalfCheetah task where the reward is based on tracking a target velocity.

    Reward = -|x_velocity - target_velocity| + ctrl_cost_bonus

    The original HalfCheetah-v4 reward includes a forward velocity term and a
    control cost.  We replace the velocity component with a target-velocity
    tracking signal.
    """

    def __init__(self, target_velocity: float = 1.0, ctrl_cost_coef: float = 0.1):
        env = gym.make("HalfCheetah-v4")
        super().__init__(env)
        self.target_velocity = target_velocity
        self.ctrl_cost_coef = ctrl_cost_coef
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
        # HalfCheetah-v4 exposes x_velocity in info
        x_velocity = info.get("x_velocity", obs[8])  # qvel[0] ~ index 8 in obs
        velocity_reward = -abs(x_velocity - self.target_velocity)
        ctrl_cost = self.ctrl_cost_coef * np.sum(np.square(action))
        reward = velocity_reward - ctrl_cost
        info["x_velocity"] = x_velocity
        info["velocity_reward"] = velocity_reward
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict]:
        return self.env.reset(**kwargs)


class HalfCheetahDirectionTask(gym.Wrapper):
    """
    HalfCheetah task where the agent must run in a specified direction.

    direction = +1 → run forward (positive x)
    direction = -1 → run backward (negative x)
    Reward = direction * x_velocity - ctrl_cost_coef * ||action||^2
    """

    def __init__(self, direction: int = 1, ctrl_cost_coef: float = 0.1):
        assert direction in (1, -1), "direction must be +1 or -1"
        env = gym.make("HalfCheetah-v4")
        super().__init__(env)
        self.direction = direction
        self.ctrl_cost_coef = ctrl_cost_coef
        self._task_config = {
            "type": "direction",
            "direction": direction,
            "ctrl_cost_coef": ctrl_cost_coef,
        }

    @property
    def task_config(self) -> Dict[str, Any]:
        return self._task_config

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        obs, _, terminated, truncated, info = self.env.step(action)
        x_velocity = info.get("x_velocity", obs[8])
        ctrl_cost = self.ctrl_cost_coef * np.sum(np.square(action))
        reward = self.direction * x_velocity - ctrl_cost
        info["x_velocity"] = x_velocity
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict]:
        return self.env.reset(**kwargs)


class HalfCheetahCrippleTask(gym.Wrapper):
    """
    HalfCheetah task where one joint is crippled (zero torque applied).

    Simulates a broken limb scenario.  The agent must adapt its gait to
    achieve forward motion despite the crippled joint.

    cripple_joint: index in [0..5] corresponding to the 6 actuators.
    """

    JOINT_NAMES = [
        "bthigh",
        "bshin",
        "bfoot",
        "fthigh",
        "fshin",
        "ffoot",
    ]

    def __init__(
        self,
        cripple_joint: int = 0,
        target_velocity: float = 1.0,
        ctrl_cost_coef: float = 0.1,
    ):
        assert 0 <= cripple_joint < 6, "cripple_joint must be in [0, 5]"
        env = gym.make("HalfCheetah-v4")
        super().__init__(env)
        self.cripple_joint = cripple_joint
        self.target_velocity = target_velocity
        self.ctrl_cost_coef = ctrl_cost_coef
        self._task_config = {
            "type": "cripple",
            "cripple_joint": cripple_joint,
            "joint_name": self.JOINT_NAMES[cripple_joint],
            "target_velocity": target_velocity,
        }

    @property
    def task_config(self) -> Dict[str, Any]:
        return self._task_config

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        # Zero out the crippled joint's torque
        modified_action = action.copy()
        modified_action[self.cripple_joint] = 0.0

        obs, _, terminated, truncated, info = self.env.step(modified_action)
        x_velocity = info.get("x_velocity", obs[8])
        velocity_reward = -abs(x_velocity - self.target_velocity)
        ctrl_cost = self.ctrl_cost_coef * np.sum(np.square(modified_action))
        reward = velocity_reward - ctrl_cost
        info["x_velocity"] = x_velocity
        info["cripple_joint"] = self.cripple_joint
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict]:
        return self.env.reset(**kwargs)
