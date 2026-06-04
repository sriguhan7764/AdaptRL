"""Smaller student policy for policy distillation."""
import torch
import torch.nn as nn
from torch.distributions import Normal
from typing import Tuple

from adaptrl.models.actor_critic import ActorCritic, build_mlp


class StudentPolicy(nn.Module):
    """
    Compact ActorCritic used as the distillation student.

    Intentionally shallower and narrower than the teacher MetaPolicy to
    achieve inference-time compression (fewer parameters, lower latency).

    Interface:
        forward(obs) → (Normal dist, value tensor)
        get_action(obs, deterministic) → (action, log_prob, value)
        get_action_distribution(obs) → Normal
        evaluate_actions(obs, actions) → (log_probs, values, entropy)
    """

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Actor
        self.actor_trunk = build_mlp(obs_dim, hidden_dim, hidden_dim, num_layers - 1)
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        # Critic
        self.critic_trunk = build_mlp(obs_dim, hidden_dim, hidden_dim, num_layers - 1)
        self.critic_head = nn.Linear(hidden_dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for name, p in self.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(p, gain=1.0)
            elif "bias" in name:
                nn.init.zeros_(p)
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)

    def _actor_features(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs
        for layer in self.actor_trunk:
            x = layer(x)
        return x

    def _critic_features(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs
        for layer in self.critic_trunk:
            x = layer(x)
        return x

    def forward(self, obs: torch.Tensor) -> Tuple[Normal, torch.Tensor]:
        """
        Returns:
            dist: Normal action distribution.
            value: Critic estimate, shape (batch, 1).
        """
        actor_feat = self._actor_features(obs)
        mean = self.actor_mean(actor_feat)
        log_std = torch.clamp(self.log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = log_std.exp().expand_as(mean)
        dist = Normal(mean, std)

        critic_feat = self._critic_features(obs)
        value = self.critic_head(critic_feat)

        return dist, value

    def get_action_distribution(self, obs: torch.Tensor) -> Normal:
        """
        Return the action distribution for KL divergence computation.
        This is the primary interface used by PolicyDistillation.
        """
        dist, _ = self.forward(obs)
        return dist

    def get_action(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            action: shape (batch, action_dim)
            log_prob: shape (batch,)
            value: shape (batch,)
        """
        dist, value = self.forward(obs)
        action = dist.mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, value.squeeze(-1)

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            log_probs: shape (batch,)
            values: shape (batch,)
            entropy: shape (batch,)
        """
        dist, value = self.forward(obs)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_probs, value.squeeze(-1), entropy

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Return critic value only, shape (batch,)."""
        critic_feat = self._critic_features(obs)
        return self.critic_head(critic_feat).squeeze(-1)

    def num_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
