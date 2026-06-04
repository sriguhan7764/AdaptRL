"""Circular replay buffer for off-policy and distillation data collection."""
import numpy as np
import torch
from typing import Dict, Optional, Tuple


class ReplayBuffer:
    """
    Circular (ring) replay buffer with uniform random sampling.

    Suitable for:
      - Off-policy algorithms (SAC, TD3, etc.)
      - Policy distillation data collection (obs + teacher action distributions)

    The buffer stores numpy arrays internally and moves data to the target
    device on sampling, keeping GPU memory usage predictable.
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        action_dim: int,
        device: torch.device = torch.device("cpu"),
        store_next_obs: bool = True,
    ):
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device
        self.store_next_obs = store_next_obs
        self._ptr = 0
        self._size = 0

        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        if store_next_obs:
            self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)

        # Optional: store teacher action distribution parameters for distillation
        # mean + std → 2 * action_dim floats per transition
        self.teacher_means: Optional[np.ndarray] = None
        self.teacher_stds: Optional[np.ndarray] = None

    def enable_teacher_storage(self) -> None:
        """Allocate storage for teacher action distribution parameters."""
        self.teacher_means = np.zeros((self.capacity, self.action_dim), dtype=np.float32)
        self.teacher_stds = np.ones((self.capacity, self.action_dim), dtype=np.float32)

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: float,
        next_obs: Optional[np.ndarray] = None,
        teacher_mean: Optional[np.ndarray] = None,
        teacher_std: Optional[np.ndarray] = None,
    ) -> None:
        """Add one transition. Overwrites oldest data when full."""
        i = self._ptr
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = float(reward)
        self.dones[i] = float(done)
        if self.store_next_obs and next_obs is not None:
            self.next_obs[i] = next_obs
        if teacher_mean is not None and self.teacher_means is not None:
            self.teacher_means[i] = teacher_mean
        if teacher_std is not None and self.teacher_stds is not None:
            self.teacher_stds[i] = teacher_std

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def add_batch(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        next_obs: Optional[np.ndarray] = None,
    ) -> None:
        """Add a batch of transitions efficiently."""
        n = len(obs)
        indices = np.arange(self._ptr, self._ptr + n) % self.capacity
        self.obs[indices] = obs
        self.actions[indices] = actions
        self.rewards[indices] = rewards
        self.dones[indices] = dones
        if self.store_next_obs and next_obs is not None:
            self.next_obs[indices] = next_obs
        self._ptr = (self._ptr + n) % self.capacity
        self._size = min(self._size + n, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Uniformly sample a minibatch. Raises if buffer has fewer items."""
        assert self._size >= batch_size, (
            f"Buffer only has {self._size} transitions, requested {batch_size}."
        )
        indices = np.random.randint(0, self._size, size=batch_size)
        return self._make_batch(indices)

    def sample_recent(self, batch_size: int, recency: int = 10_000) -> Dict[str, torch.Tensor]:
        """Sample from the most recent `recency` transitions."""
        effective = min(self._size, recency)
        start = (self._ptr - effective) % self.capacity
        raw = np.arange(start, start + effective) % self.capacity
        chosen = raw[np.random.randint(0, effective, size=batch_size)]
        return self._make_batch(chosen)

    def _make_batch(self, indices: np.ndarray) -> Dict[str, torch.Tensor]:
        batch: Dict[str, torch.Tensor] = {
            "obs": torch.tensor(self.obs[indices], dtype=torch.float32, device=self.device),
            "actions": torch.tensor(self.actions[indices], dtype=torch.float32, device=self.device),
            "rewards": torch.tensor(self.rewards[indices], dtype=torch.float32, device=self.device),
            "dones": torch.tensor(self.dones[indices], dtype=torch.float32, device=self.device),
        }
        if self.store_next_obs:
            batch["next_obs"] = torch.tensor(
                self.next_obs[indices], dtype=torch.float32, device=self.device
            )
        if self.teacher_means is not None:
            batch["teacher_means"] = torch.tensor(
                self.teacher_means[indices], dtype=torch.float32, device=self.device
            )
            batch["teacher_stds"] = torch.tensor(
                self.teacher_stds[indices], dtype=torch.float32, device=self.device
            )
        return batch

    def __len__(self) -> int:
        return self._size

    @property
    def is_ready(self) -> bool:
        return self._size > 0

    def state_dict(self) -> dict:
        return {
            "obs": self.obs,
            "actions": self.actions,
            "rewards": self.rewards,
            "dones": self.dones,
            "next_obs": self.next_obs if self.store_next_obs else None,
            "teacher_means": self.teacher_means,
            "teacher_stds": self.teacher_stds,
            "_ptr": self._ptr,
            "_size": self._size,
        }

    def load_state_dict(self, state: dict) -> None:
        self.obs[:] = state["obs"]
        self.actions[:] = state["actions"]
        self.rewards[:] = state["rewards"]
        self.dones[:] = state["dones"]
        if self.store_next_obs and state.get("next_obs") is not None:
            self.next_obs[:] = state["next_obs"]
        if state.get("teacher_means") is not None:
            self.teacher_means = state["teacher_means"].copy()
            self.teacher_stds = state["teacher_stds"].copy()
        self._ptr = state["_ptr"]
        self._size = state["_size"]
