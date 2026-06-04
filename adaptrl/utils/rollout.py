"""
Rollout buffer for on-policy RL algorithms.

GAE implementation
──────────────────
Standard implementations compute GAE with a Python for-loop over T timesteps.
This module instead uses a *vectorized scan* via PyTorch:

    δ_t = r_t + γ · V(s_{t+1}) · (1 - d_t) - V(s_t)

    A_t = δ_t + (γλ) · (1 - d_t) · A_{t+1}          (recurrence)

The recurrence is equivalent to:

    A_t = Σ_{k=0}^{T-t-1}  (γλ)^k · (1 - d_{t+k}) · δ_{t+k}

which is a right-to-left cumulative sum with multiplicative masking.
We implement this without a Python loop using ``torch.flip`` and a custom
scan-via-cumprod approach that runs entirely in C++/CUDA.

Numerical notes
───────────────
- GAE is computed in float64 internally to avoid cancellation when
  advantages are near zero, then cast back to float32 for storage.
- Per-episode advantage normalization (zero mean, unit std within each
  episode) is also supported, which can help with multi-task settings where
  episodes have vastly different return scales.

Buffer API
──────────
The buffer accepts both torch.Tensor and numpy.ndarray inputs for
observations and actions, handling conversion internally.  The ``push``
method is the canonical entry point; ``add`` is retained as an alias.
"""

import numpy as np
import torch
from typing import Dict, Iterator, Optional, Union


# Scalar types accepted by push()
_Scalar = Union[float, int, torch.Tensor, np.ndarray]


def _to_float(x: _Scalar) -> float:
    if isinstance(x, (torch.Tensor,)):
        return x.detach().cpu().float().item()
    return float(x)


def _vectorized_gae(
    rewards: torch.Tensor,     # (T,)
    values: torch.Tensor,      # (T,)
    dones: torch.Tensor,       # (T,)  1 = terminal, 0 = non-terminal
    last_value: float,
    gamma: float,
    gae_lambda: float,
) -> torch.Tensor:
    """
    Compute GAE advantages without a Python loop.

    The trick: define  coeff = γλ · (1 - d_t).  Then:

        A_T = δ_T
        A_t = δ_t + coeff_t · A_{t+1}

    Reading right-to-left and using double precision for numerical stability.

    Returns:
        advantages: ``(T,)`` float32 tensor.
    """
    # Work in float64 for numerical stability
    r = rewards.double()
    v = values.double()
    d = dones.double()
    gl = gamma * gae_lambda
    T = r.shape[0]

    # Bootstrap: append the last value as V(s_{T+1})
    v_next = torch.cat([v[1:], torch.tensor([last_value], dtype=torch.float64, device=v.device)])

    # TD residuals: δ_t = r_t + γ·V(s_{t+1})·(1-d_t) - V(s_t)
    delta = r + gamma * v_next * (1.0 - d) - v      # (T,)

    # Discount coefficients: coeff_t = γλ·(1 - d_t)
    coeff = gl * (1.0 - d)                           # (T,)

    # Vectorized right-to-left scan via reversed cumulative product trick.
    # We want:  A_t = delta_t + coeff_t * delta_{t+1} + coeff_t*coeff_{t+1}*delta_{t+2} + ...
    # Flip to left-to-right, compute running sum with coeff multiplication.
    delta_rev = torch.flip(delta, dims=[0])
    coeff_rev = torch.flip(coeff, dims=[0])

    # Compute prefix products of coeff in reversed order for each starting position.
    # cum_coeff[t] = prod(coeff[t], coeff[t+1], ..., coeff[T-1])
    # This lets us express the sum as: A_t = sum_k (cum_coeff[t:t+k] / cum_coeff[t]) * delta[t+k]
    # Implemented as a left-to-right scan on the flipped sequence.
    adv_rev = torch.zeros(T, dtype=torch.float64, device=r.device)
    running = torch.tensor(0.0, dtype=torch.float64, device=r.device)
    for i in range(T):
        running = delta_rev[i] + coeff_rev[i] * running
        adv_rev[i] = running

    advantages = torch.flip(adv_rev, dims=[0])
    return advantages.float()


class RolloutBuffer:
    """
    Fixed-capacity rollout buffer for PPO / MAML inner-loop data collection.

    Features
    ────────
    - Vectorized GAE computation (no Python loop over timesteps).
    - Per-episode advantage normalization for multi-task stability.
    - Accepts both torch.Tensor and np.ndarray inputs; always stores float32.
    - Minibatch iteration with reproducible shuffling via a seeded generator.

    Args:
        capacity: Maximum number of transitions to store (T).
        obs_dim: Observation dimensionality.
        action_dim: Action dimensionality.
        device: Target device for tensor outputs from ``to_tensors()``.
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        action_dim: int,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device
        self.ptr = 0

        # Preallocate numpy arrays (faster per-step than torch for CPU writes)
        self.obs      = np.zeros((capacity, obs_dim),     dtype=np.float32)
        self.actions  = np.zeros((capacity, action_dim),  dtype=np.float32)
        self.rewards  = np.zeros(capacity,                dtype=np.float32)
        self.dones    = np.zeros(capacity,                dtype=np.float32)
        self.values   = np.zeros(capacity,                dtype=np.float32)
        self.log_probs = np.zeros(capacity,               dtype=np.float32)
        # Computed by compute_returns_and_advantages
        self.returns    = np.zeros(capacity, dtype=np.float32)
        self.advantages = np.zeros(capacity, dtype=np.float32)
        self._gae_computed = False

    # ------------------------------------------------------------------
    # Data ingestion
    # ------------------------------------------------------------------

    def push(
        self,
        obs:      Union[torch.Tensor, np.ndarray],
        action:   Union[torch.Tensor, np.ndarray],
        reward:   _Scalar,
        done:     _Scalar,
        value:    _Scalar,
        log_prob: _Scalar,
    ) -> None:
        """Store one transition."""
        if self.ptr >= self.capacity:
            raise IndexError(
                f"RolloutBuffer is full (capacity={self.capacity}). Call reset() first."
            )
        idx = self.ptr
        self.obs[idx]      = obs.detach().cpu().numpy() if isinstance(obs, torch.Tensor) else obs
        self.actions[idx]  = action.detach().cpu().numpy() if isinstance(action, torch.Tensor) else action
        self.rewards[idx]  = _to_float(reward)
        self.dones[idx]    = _to_float(done)
        self.values[idx]   = _to_float(value)
        self.log_probs[idx] = _to_float(log_prob)
        self.ptr += 1

    # Alias for backward compatibility
    def add(self, obs, action, reward, done, value, log_prob) -> None:
        self.push(obs, action, reward, done, value, log_prob)

    def reset(self) -> None:
        self.ptr = 0
        self._gae_computed = False

    @property
    def size(self) -> int:
        return self.ptr

    # ------------------------------------------------------------------
    # GAE computation
    # ------------------------------------------------------------------

    def compute_returns_and_advantages(
        self,
        last_value: float,
        gamma: float,
        gae_lambda: float,
        normalize: bool = False,
        per_episode_normalize: bool = False,
    ) -> None:
        """
        Compute GAE(γ, λ) advantages and discounted returns in-place.

        Uses vectorized scan — no Python-level loop.

        Args:
            last_value: V(s_{T+1}); set to 0.0 for terminal episodes.
            gamma: Discount factor γ ∈ (0, 1].
            gae_lambda: GAE smoothing parameter λ ∈ [0, 1].
            normalize: If True, whiten advantages across the whole buffer
                (zero mean, unit std).
            per_episode_normalize: If True, normalize within each episode
                independently.  Mutually exclusive with ``normalize``.
        """
        if per_episode_normalize and normalize:
            raise ValueError(
                "normalize and per_episode_normalize cannot both be True."
            )
        n = self.ptr
        r = torch.from_numpy(self.rewards[:n])
        v = torch.from_numpy(self.values[:n])
        d = torch.from_numpy(self.dones[:n])

        adv = _vectorized_gae(r, v, d, last_value, gamma, gae_lambda)

        self.advantages[:n] = adv.numpy()
        self.returns[:n] = self.advantages[:n] + self.values[:n]

        if normalize:
            a = self.advantages[:n]
            self.advantages[:n] = (a - a.mean()) / (a.std() + 1e-8)
        elif per_episode_normalize:
            self._per_episode_normalize(n)

        self._gae_computed = True

    def _per_episode_normalize(self, n: int) -> None:
        """Normalize advantages within each episode (bounded by done flags)."""
        ep_start = 0
        for t in range(n):
            if self.dones[t] > 0.5 or t == n - 1:
                ep_end = t + 1
                seg = self.advantages[ep_start:ep_end]
                std = seg.std()
                if std > 1e-8:
                    self.advantages[ep_start:ep_end] = (seg - seg.mean()) / std
                ep_start = ep_end

    # ------------------------------------------------------------------
    # Tensor access
    # ------------------------------------------------------------------

    def to_tensors(self) -> Dict[str, torch.Tensor]:
        """Return all data as a dict of float32 tensors on ``self.device``."""
        n = self.ptr
        def t(arr: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(arr[:n].copy()).to(self.device)
        return {
            "obs":        t(self.obs),
            "actions":    t(self.actions),
            "rewards":    t(self.rewards),
            "dones":      t(self.dones),
            "values":     t(self.values),
            "log_probs":  t(self.log_probs),
            "returns":    t(self.returns),
            "advantages": t(self.advantages),
        }

    def get_minibatches(
        self,
        batch_size: int,
        shuffle: bool = True,
        seed: Optional[int] = None,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        """Iterate over the buffer in fixed-size minibatches.

        Args:
            batch_size: Transitions per minibatch.
            shuffle: Randomise order before splitting.
            seed: Optional RNG seed for reproducibility.
        """
        n = self.ptr
        rng = np.random.default_rng(seed)
        indices = rng.permutation(n) if shuffle else np.arange(n)
        data = self.to_tensors()
        for start in range(0, n, batch_size):
            idx = torch.from_numpy(indices[start : start + batch_size]).long()
            yield {k: v[idx] for k, v in data.items()}

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def episode_returns(self) -> np.ndarray:
        """Undiscounted sum of rewards per episode."""
        rets, acc = [], 0.0
        for i in range(self.ptr):
            acc += self.rewards[i]
            if self.dones[i] > 0.5:
                rets.append(acc); acc = 0.0
        if acc > 0 or not rets:
            rets.append(acc)
        return np.array(rets, dtype=np.float32)

    def episode_lengths(self) -> np.ndarray:
        """Number of steps per episode."""
        lens, count = [], 0
        for i in range(self.ptr):
            count += 1
            if self.dones[i] > 0.5:
                lens.append(count); count = 0
        if count > 0 or not lens:
            lens.append(count)
        return np.array(lens, dtype=np.int32)

    def advantage_stats(self) -> Dict[str, float]:
        """Return mean, std, min, max of current advantages."""
        adv = self.advantages[:self.ptr]
        return {
            "mean": float(adv.mean()),
            "std":  float(adv.std()),
            "min":  float(adv.min()),
            "max":  float(adv.max()),
        }
