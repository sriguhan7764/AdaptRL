"""Actor-Critic network for continuous control tasks."""
import torch
import torch.nn as nn
from torch.distributions import Normal
from typing import Tuple, Optional, List


def build_mlp(
    input_dim: int,
    output_dim: int,
    hidden_dim: int,
    num_layers: int,
    activation: nn.Module = None,
    output_activation: nn.Module = None,
) -> nn.Sequential:
    """Build a multi-layer perceptron."""
    if activation is None:
        activation = nn.Tanh()

    layers: List[nn.Module] = []
    in_dim = input_dim
    for _ in range(num_layers):
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(activation)
        in_dim = hidden_dim
    layers.append(nn.Linear(in_dim, output_dim))
    if output_activation is not None:
        layers.append(output_activation)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """
    Separate-trunk Actor-Critic for continuous action spaces.

    The actor outputs a Gaussian distribution (mean + log_std).
    The critic outputs a scalar state value.

    Both share the same MLP depth/width but have independent weights,
    which is standard in modern PPO/MAML implementations (e.g., rlpyt, CleanRL).
    """

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        continuous: bool = True,
    ):
        super().__init__()
        assert continuous, "ActorCritic currently supports only continuous action spaces."
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.continuous = continuous

        # Actor trunk + mean head
        self.actor_trunk = build_mlp(obs_dim, hidden_dim, hidden_dim, num_layers - 1)
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        # Per-action log standard deviation (state-independent, as in TRPO/PPO)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        # Critic trunk + value head
        self.critic_trunk = build_mlp(obs_dim, hidden_dim, hidden_dim, num_layers - 1)
        self.critic_head = nn.Linear(hidden_dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Orthogonal initialization as recommended for policy gradient methods."""
        for name, p in self.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(p, gain=1.0)
            elif "bias" in name:
                nn.init.zeros_(p)
        # Smaller gain for output layers
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)

    def _actor_features(self, obs: torch.Tensor) -> torch.Tensor:
        """Run observation through actor trunk with Tanh activation."""
        x = obs
        for layer in self.actor_trunk:
            x = layer(x)
        return x

    def _critic_features(self, obs: torch.Tensor) -> torch.Tensor:
        """Run observation through critic trunk with Tanh activation."""
        x = obs
        for layer in self.critic_trunk:
            x = layer(x)
        return x

    def forward(self, obs: torch.Tensor) -> Tuple[Normal, torch.Tensor]:
        """
        Forward pass.

        Returns:
            dist: torch.distributions.Normal action distribution.
            value: Scalar critic value estimate, shape (batch, 1).
        """
        actor_feat = self._actor_features(obs)
        mean = self.actor_mean(actor_feat)
        log_std = torch.clamp(self.log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = log_std.exp().expand_as(mean)
        dist = Normal(mean, std)

        critic_feat = self._critic_features(obs)
        value = self.critic_head(critic_feat)

        return dist, value

    def get_action(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample or select an action.

        Returns:
            action: Sampled (or mean) action, shape (batch, action_dim).
            log_prob: Log probability of action, shape (batch,).
            value: Critic value estimate, shape (batch,).
        """
        dist, value = self.forward(obs)
        if deterministic:
            action = dist.mean
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, value.squeeze(-1)

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate stored actions under the current policy (used in PPO update).

        Returns:
            log_probs: Log probabilities for `actions`, shape (batch,).
            values: Critic estimates, shape (batch,).
            entropy: Distribution entropy, shape (batch,).
        """
        dist, value = self.forward(obs)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_probs, value.squeeze(-1), entropy

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Return critic value estimate only, shape (batch,)."""
        critic_feat = self._critic_features(obs)
        return self.critic_head(critic_feat).squeeze(-1)

    def get_distribution(self, obs: torch.Tensor) -> Normal:
        """Return the action distribution for the given observations."""
        dist, _ = self.forward(obs)
        return dist
