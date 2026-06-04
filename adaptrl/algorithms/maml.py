"""MAML meta-learning algorithm using the `higher` library for second-order gradients."""
import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Dict, Tuple, Optional, Any

try:
    import higher
    _HIGHER_AVAILABLE = True
except ImportError:  # pragma: no cover
    _HIGHER_AVAILABLE = False

from adaptrl.utils.rollout import RolloutBuffer


def _policy_gradient_loss(
    fpolicy: nn.Module,
    rollout_data: Dict[str, torch.Tensor],
    entropy_coef: float = 0.01,
) -> torch.Tensor:
    """
    Compute the policy-gradient (REINFORCE) loss on a rollout.

    Used as the inner-loop objective so that MAML adapts via policy gradient.
    The loss is: -E[log π(a|s) * A(s,a)] - entropy_coef * H[π]

    Args:
        fpolicy: Current (possibly higher-tracked) policy.
        rollout_data: Dict from RolloutBuffer.to_tensors() with 'obs',
                      'actions', 'advantages' keys.
        entropy_coef: Entropy regularisation coefficient.

    Returns:
        Scalar loss tensor.
    """
    obs = rollout_data["obs"]
    actions = rollout_data["actions"]
    advantages = rollout_data["advantages"]

    log_probs, _, entropy = fpolicy.evaluate_actions(obs, actions)
    pg_loss = -(log_probs * advantages.detach()).mean()
    ent_loss = -entropy.mean()
    return pg_loss + entropy_coef * ent_loss


class MAML:
    """
    Model-Agnostic Meta-Learning (Finn et al., 2017) for meta-RL.

    Implements the outer-loop meta-update using the ``higher`` library for
    proper second-order gradient support through the inner adaptation steps.

    Each meta-update iteration:
      1. For each task in the batch:
         a. Clone the meta-policy via ``higher.innerloop_ctx``.
         b. Run ``num_inner_steps`` inner updates on the *support* rollout.
         c. Evaluate the adapted policy on the *query* rollout.
         d. Accumulate the query loss for the outer update.
      2. Average query losses, back-propagate through inner steps (unless
         first_order), and step the meta-optimizer.

    Args:
        policy: A MetaPolicy (or ActorCritic) instance.
        meta_lr: Outer-loop learning rate (Adam).
        inner_lr: Inner-loop step size (SGD).
        num_inner_steps: Number of gradient steps in the inner loop.
        first_order: If True, use first-order MAML (FOMAML) — does not
                     differentiate through the inner update.
        entropy_coef: Entropy bonus for inner-loop policy gradient loss.
        max_grad_norm: Gradient clipping for the meta-optimizer.
    """

    def __init__(
        self,
        policy: nn.Module,
        meta_lr: float = 1e-3,
        inner_lr: float = 0.1,
        num_inner_steps: int = 5,
        first_order: bool = False,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
    ):
        if not _HIGHER_AVAILABLE:
            raise ImportError(
                "The `higher` library is required for MAML. "
                "Install with: pip install higher"
            )
        self.policy = policy
        self.inner_lr = inner_lr
        self.num_inner_steps = num_inner_steps
        self.first_order = first_order
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm

        self.meta_optimizer = optim.Adam(policy.parameters(), lr=meta_lr)

        self._last_meta_loss: float = 0.0
        self._last_inner_losses: List[float] = []

    # ------------------------------------------------------------------
    # Inner loop (adaptation)
    # ------------------------------------------------------------------

    def inner_update(
        self,
        fpolicy: nn.Module,
        diffopt: Any,
        support_data: Dict[str, torch.Tensor],
        num_steps: Optional[int] = None,
    ) -> List[float]:
        """
        Perform inner-loop adaptation using a differentiable optimizer.

        Args:
            fpolicy: Functional policy from ``higher.innerloop_ctx``.
            diffopt: Differentiable inner optimizer from ``higher``.
            support_data: RolloutBuffer.to_tensors() for the support set.
            num_steps: Number of gradient steps; defaults to self.num_inner_steps.

        Returns:
            List of inner loss values per step.
        """
        num_steps = num_steps or self.num_inner_steps
        inner_losses = []
        for _ in range(num_steps):
            loss = _policy_gradient_loss(fpolicy, support_data, self.entropy_coef)
            diffopt.step(loss)
            inner_losses.append(loss.item())
        return inner_losses

    def adapt(
        self,
        support_rollout: RolloutBuffer,
        num_steps: Optional[int] = None,
        copy_initial_weights: bool = True,
    ) -> nn.Module:
        """
        Test-time adaptation: return an adapted copy of the meta-policy.

        This does NOT track higher-order gradients (test time only).

        Args:
            support_rollout: Collected trajectory on the new task.
            num_steps: Inner-loop steps; defaults to self.num_inner_steps.
            copy_initial_weights: Whether to copy initial weights (standard).

        Returns:
            Adapted policy (new nn.Module, original is unchanged).
        """
        num_steps = num_steps or self.num_inner_steps
        inner_opt = optim.SGD(self.policy.parameters(), lr=self.inner_lr)
        support_data = support_rollout.to_tensors()

        with higher.innerloop_ctx(
            self.policy,
            inner_opt,
            copy_initial_weights=copy_initial_weights,
            track_higher_grads=False,  # No second-order needed at test time
        ) as (fpolicy, diffopt):
            self.inner_update(fpolicy, diffopt, support_data, num_steps)
            # higher returns a functional model — we need a regular nn.Module
            # We do this by loading the adapted params into a clone
            adapted = type(self.policy).__new__(type(self.policy))
            adapted.__dict__.update(self.policy.__dict__)
            # Actually, use the policy's clone method if available
            if hasattr(self.policy, "clone"):
                adapted = self.policy.clone()
            else:
                import copy
                adapted = copy.deepcopy(self.policy)
            # Copy higher-tracked params into the clone
            with torch.no_grad():
                for p_adapted, p_higher in zip(adapted.parameters(), fpolicy.parameters()):
                    p_adapted.data.copy_(p_higher.data)

        return adapted

    # ------------------------------------------------------------------
    # Outer loop (meta-update)
    # ------------------------------------------------------------------

    def meta_update(
        self,
        task_batch: List[Dict[str, RolloutBuffer]],
    ) -> Dict[str, float]:
        """
        Perform one outer-loop meta-update over a batch of tasks.

        Each task in ``task_batch`` is a dict with keys:
          - ``"support"``: RolloutBuffer from K inner-adaptation steps.
          - ``"query"``: RolloutBuffer used for the outer-loop loss.

        The function:
          1. Zeros the meta-optimizer.
          2. For each task, runs the inner loop inside ``higher.innerloop_ctx``
             so that the inner-loop updates are differentiable.
          3. Evaluates the *adapted* policy on the query rollout and accumulates
             the outer loss.
          4. Divides by the number of tasks (unbiased gradient estimate).
          5. Clips gradients and steps the meta-optimizer.

        Returns:
            Dict with 'meta_loss', 'mean_inner_loss', 'num_tasks'.
        """
        self.meta_optimizer.zero_grad()

        inner_opt = optim.SGD(self.policy.parameters(), lr=self.inner_lr)

        total_meta_loss = torch.tensor(0.0, device=next(self.policy.parameters()).device)
        all_inner_losses: List[float] = []

        for task in task_batch:
            support_data = task["support"].to_tensors()
            query_data = task["query"].to_tensors()

            with higher.innerloop_ctx(
                self.policy,
                inner_opt,
                copy_initial_weights=False,
                track_higher_grads=not self.first_order,
            ) as (fpolicy, diffopt):
                # Inner adaptation on support set
                inner_losses = self.inner_update(fpolicy, diffopt, support_data)
                all_inner_losses.extend(inner_losses)

                # Outer loss on query set (gradients flow back through inner steps
                # when track_higher_grads=True)
                query_loss = _policy_gradient_loss(fpolicy, query_data, self.entropy_coef)
                total_meta_loss = total_meta_loss + query_loss

        # Average over tasks and back-propagate
        meta_loss = total_meta_loss / len(task_batch)
        meta_loss.backward()

        nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        self.meta_optimizer.step()

        self._last_meta_loss = meta_loss.item()
        self._last_inner_losses = all_inner_losses

        return {
            "meta_loss": meta_loss.item(),
            "mean_inner_loss": float(sum(all_inner_losses) / max(len(all_inner_losses), 1)),
            "num_tasks": len(task_batch),
        }

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def state_dict(self) -> Dict:
        return {
            "policy": self.policy.state_dict(),
            "meta_optimizer": self.meta_optimizer.state_dict(),
        }

    def load_state_dict(self, state: Dict) -> None:
        self.policy.load_state_dict(state["policy"])
        self.meta_optimizer.load_state_dict(state["meta_optimizer"])
