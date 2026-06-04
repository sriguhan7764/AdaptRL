"""Running mean and variance for observation normalization."""
import numpy as np
import torch
import gymnasium as gym
from typing import Tuple, Optional


class RunningMeanStd:
    """Tracks running mean and standard deviation using Welford's online algorithm."""

    def __init__(self, shape: Tuple[int, ...] = (), epsilon: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        """Update running statistics with new batch of data."""
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self,
        batch_mean: np.ndarray,
        batch_var: np.ndarray,
        batch_count: int,
    ) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = m2 / tot_count

        self.mean = new_mean
        self.var = new_var
        self.count = tot_count

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.var)

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        """Normalize using running statistics, with optional clipping."""
        normed = (x - self.mean) / (self.std + 1e-8)
        return np.clip(normed, -clip, clip)

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        """Reverse the normalization."""
        return x * (self.std + 1e-8) + self.mean

    def state_dict(self) -> dict:
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": self.count}

    def load_state_dict(self, state: dict) -> None:
        self.mean = state["mean"].copy()
        self.var = state["var"].copy()
        self.count = state["count"]


class NormalizedEnv(gym.Wrapper):
    """
    Gymnasium wrapper that normalizes observations and optionally rewards
    using running statistics computed from collected trajectories.
    """

    def __init__(
        self,
        env: gym.Env,
        normalize_obs: bool = True,
        normalize_reward: bool = True,
        clip_obs: float = 10.0,
        clip_reward: float = 10.0,
        gamma: float = 0.99,
        epsilon: float = 1e-8,
    ):
        super().__init__(env)
        self.normalize_obs = normalize_obs
        self.normalize_reward = normalize_reward
        self.clip_obs = clip_obs
        self.clip_reward = clip_reward
        self.gamma = gamma
        self.epsilon = epsilon

        obs_shape = env.observation_space.shape
        self.obs_rms = RunningMeanStd(shape=obs_shape)
        self.ret_rms = RunningMeanStd(shape=())
        self._ret = 0.0  # discounted return accumulator

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated

        if self.normalize_obs:
            self.obs_rms.update(obs[np.newaxis])
            obs = self.obs_rms.normalize(obs, clip=self.clip_obs)

        if self.normalize_reward:
            self._ret = self._ret * self.gamma + reward
            self.ret_rms.update(np.array([self._ret]))
            reward = float(
                np.clip(
                    reward / (self.ret_rms.std + self.epsilon),
                    -self.clip_reward,
                    self.clip_reward,
                )
            )
            if done:
                self._ret = 0.0

        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._ret = 0.0
        if self.normalize_obs:
            self.obs_rms.update(obs[np.newaxis])
            obs = self.obs_rms.normalize(obs, clip=self.clip_obs)
        return obs, info

    def normalize_obs_tensor(self, obs: torch.Tensor) -> torch.Tensor:
        """Normalize a torch tensor observation using current running stats."""
        mean = torch.tensor(self.obs_rms.mean, dtype=obs.dtype, device=obs.device)
        std = torch.tensor(self.obs_rms.std + 1e-8, dtype=obs.dtype, device=obs.device)
        normed = (obs - mean) / std
        return torch.clamp(normed, -self.clip_obs, self.clip_obs)

    def state_dict(self) -> dict:
        return {
            "obs_rms": self.obs_rms.state_dict(),
            "ret_rms": self.ret_rms.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.obs_rms.load_state_dict(state["obs_rms"])
        self.ret_rms.load_state_dict(state["ret_rms"])
