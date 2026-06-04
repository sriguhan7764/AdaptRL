"""Vanilla PPO implementation (baseline algorithm)."""
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Optional, Tuple

from adaptrl.utils.rollout import RolloutBuffer


class PPO:
    """
    Proximal Policy Optimization (Schulman et al., 2017) — vanilla baseline.

    Used as the sample-efficiency comparison baseline for AdaptRL.
    Implements the clipped surrogate objective with GAE advantage estimation.
    """

    def __init__(
        self,
        policy: nn.Module,
        lr: float = 3e-4,
        clip_eps: float = 0.2,
        num_epochs: int = 10,
        batch_size: int = 64,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        entropy_coef: float = 0.01,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        normalize_advantages: bool = True,
        device: Optional[torch.device] = None,
    ):
        self.policy = policy
        self.clip_eps = clip_eps
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.normalize_advantages = normalize_advantages
        self.device = device or torch.device("cpu")

        self.optimizer = optim.Adam(policy.parameters(), lr=lr)

        # Logging accumulators reset on each update call
        self._last_stats: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # GAE
    # ------------------------------------------------------------------

    def _compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        next_value: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Generalized Advantage Estimates (GAE-λ).

        Args:
            rewards: shape (T,)
            values: shape (T,)
            dones: shape (T,), 1 if terminal, 0 otherwise
            next_value: Bootstrapped V(s_{T+1})

        Returns:
            advantages: shape (T,)
            returns: shape (T,)
        """
        T = len(rewards)
        advantages = torch.zeros_like(rewards)
        last_gae = 0.0

        for t in reversed(range(T)):
            next_non_terminal = 1.0 - dones[t]
            if t == T - 1:
                next_val = next_value
            else:
                next_val = values[t + 1].item()
            delta = rewards[t] + self.gamma * next_val * next_non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + values
        return advantages, returns

    # ------------------------------------------------------------------
    # PPO loss
    # ------------------------------------------------------------------

    def _ppo_loss(
        self,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        values: torch.Tensor,
        returns: torch.Tensor,
        entropy: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the clipped PPO objective.

        Returns:
            total_loss: Combined actor + critic + entropy loss.
            info: Dict with per-component losses for logging.
        """
        ratio = torch.exp(log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()

        value_loss = nn.functional.mse_loss(values, returns)
        entropy_loss = -entropy.mean()

        total_loss = actor_loss + self.vf_coef * value_loss + self.entropy_coef * entropy_loss

        clip_fraction = ((ratio - 1.0).abs() > self.clip_eps).float().mean().item()
        return total_loss, {
            "actor_loss": actor_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": -entropy_loss.item(),
            "clip_fraction": clip_fraction,
            "total_loss": total_loss.item(),
        }

    # ------------------------------------------------------------------
    # Main update
    # ------------------------------------------------------------------

    def update(self, rollout: RolloutBuffer, next_value: float = 0.0) -> Dict[str, float]:
        """
        Run ``num_epochs`` passes of PPO over the rollout buffer.

        Args:
            rollout: Filled RolloutBuffer (ptr > 0, compute_returns_... NOT needed,
                     we call GAE inside here).
            next_value: Bootstrapped V(s_{T+1}) from the critic.

        Returns:
            Dict of mean per-update statistics (actor_loss, value_loss, etc.).
        """
        data = rollout.to_tensors()
        obs = data["obs"].to(self.device)
        actions = data["actions"].to(self.device)
        rewards = data["rewards"].to(self.device)
        dones = data["dones"].to(self.device)
        old_values = data["values"].to(self.device)
        old_log_probs = data["log_probs"].to(self.device)

        # Compute GAE advantages and returns
        advantages, returns = self._compute_gae(rewards, old_values, dones, next_value)

        if self.normalize_advantages:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Re-evaluate all actions under current policy (old_log_probs come from rollout)
        agg_stats: Dict[str, float] = {k: 0.0 for k in
                                        ["actor_loss", "value_loss", "entropy",
                                         "clip_fraction", "total_loss"]}
        num_updates = 0

        for _ in range(self.num_epochs):
            # Shuffle and iterate over minibatches
            n = len(obs)
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                mb_obs = obs[idx]
                mb_actions = actions[idx]
                mb_old_log_probs = old_log_probs[idx]
                mb_advantages = advantages[idx]
                mb_returns = returns[idx]

                # Evaluate current policy on stored (obs, action) pairs
                new_log_probs, new_values, entropy = self.policy.evaluate_actions(
                    mb_obs, mb_actions
                )

                loss, stats = self._ppo_loss(
                    new_log_probs,
                    mb_old_log_probs,
                    mb_advantages,
                    new_values,
                    mb_returns,
                    entropy,
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                for k, v in stats.items():
                    agg_stats[k] += v
                num_updates += 1

        mean_stats = {k: v / max(num_updates, 1) for k, v in agg_stats.items()}
        self._last_stats = mean_stats
        return mean_stats

    @property
    def last_update_stats(self) -> Dict[str, float]:
        """Return statistics from the most recent update call."""
        return self._last_stats
