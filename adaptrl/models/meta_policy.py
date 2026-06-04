"""Meta-policy extending ActorCritic for MAML-based meta-learning."""
import copy
import torch
import torch.nn as nn
from torch.distributions import Normal
from typing import Tuple, Dict, Optional, List

from adaptrl.models.actor_critic import ActorCritic


class MetaPolicy(ActorCritic):
    """
    Meta-policy that extends ActorCritic with MAML-specific functionality:

    1. ``clone()`` — returns a deep copy of the policy (for inner-loop adaptation).
    2. ``update_params(loss, lr, first_order)`` — manual gradient step that
       returns a *new* MetaPolicy with updated parameters, leaving the original
       intact.  Compatible with the ``higher`` library's functional form.
    3. All ActorCritic interface methods (forward, get_action, evaluate_actions)
       are inherited unchanged so MAML/PPO callers need no special-casing.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
    ):
        super().__init__(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            continuous=True,
        )

    # ------------------------------------------------------------------
    # MAML helpers
    # ------------------------------------------------------------------

    def clone(self) -> "MetaPolicy":
        """
        Deep-copy the policy.

        Used in first-order MAML to maintain separate inner-loop parameters
        without tracking higher-order gradients.
        """
        cloned = copy.deepcopy(self)
        return cloned

    def update_params(
        self,
        loss: torch.Tensor,
        lr: float,
        first_order: bool = False,
    ) -> "MetaPolicy":
        """
        Perform a single manual gradient-descent step and return a new
        MetaPolicy whose parameters are ``θ - lr * ∇_θ loss``.

        This is used when NOT using the ``higher`` library (e.g., first-order
        MAML / Reptile).  The original policy is *not* modified.

        Args:
            loss: Scalar loss computed on the support set.
            lr: Inner-loop learning rate.
            first_order: If True, stop gradients through the adaptation step
                         (equivalent to first-order MAML).

        Returns:
            A new MetaPolicy with adapted parameters.
        """
        # Compute gradients w.r.t. this policy's parameters
        grads = torch.autograd.grad(
            loss,
            self.parameters(),
            create_graph=not first_order,
            allow_unused=True,
        )

        # Build a new policy and manually set its parameters
        adapted = self.clone()
        with torch.no_grad():
            for param, grad in zip(adapted.parameters(), grads):
                if grad is not None:
                    param.data = param.data - lr * grad.detach()

        # If not first-order, we need gradients to flow back through the
        # adapted params in the outer loop.  We do this by storing the
        # param tensors that carry grad_fn when first_order=False.
        if not first_order:
            adapted_params: List[torch.Tensor] = []
            for param, grad in zip(self.parameters(), grads):
                if grad is not None:
                    adapted_params.append(param - lr * grad)
                else:
                    adapted_params.append(param)
            # Monkey-patch the adapted model's parameters so they carry grad_fn
            for (name, _), new_p in zip(adapted.named_parameters(), adapted_params):
                # Navigate nested attribute path
                parts = name.split(".")
                obj = adapted
                for part in parts[:-1]:
                    obj = getattr(obj, part)
                setattr(obj, parts[-1], nn.Parameter(new_p))

        return adapted

    # ------------------------------------------------------------------
    # Serialization helpers for checkpointing
    # ------------------------------------------------------------------

    def state_dict_with_meta(self) -> Dict:
        """Return state dict plus architecture hyper-params for reconstruction."""
        return {
            "state_dict": self.state_dict(),
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
        }

    @classmethod
    def from_state_dict_with_meta(cls, data: Dict) -> "MetaPolicy":
        """Reconstruct a MetaPolicy from ``state_dict_with_meta`` output."""
        policy = cls(
            obs_dim=data["obs_dim"],
            action_dim=data["action_dim"],
            hidden_dim=data["hidden_dim"],
            num_layers=data["num_layers"],
        )
        policy.load_state_dict(data["state_dict"])
        return policy
