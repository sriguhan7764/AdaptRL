"""MetaPPO: MAML meta-learning with PPO as the inner-loop optimization objective."""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
from typing import List, Dict, Optional, Any, Tuple

try:
    import higher
    _HIGHER_AVAILABLE = True
except ImportError:  # pragma: no cover
    _HIGHER_AVAILABLE = False

from adaptrl.utils.rollout import RolloutBuffer
from adaptrl.algorithms.ppo import PPO


def _ppo_surrogate_loss(
    fpolicy: nn.Module,
    rollout_data: Dict[str, torch.Tensor],
    clip_eps: float = 0.2,
    entropy_coef: float = 0.01,
    vf_coef: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute the clipped PPO surrogate loss.

    Designed to be used inside ``higher.innerloop_ctx`` so that gradients
    flow back through the inner update into the meta-policy parameters.

    Args:
        fpolicy: Current (possibly higher-tracked) policy.
        rollout_data: Dict from RolloutBuffer.to_tensors().
        clip_eps: PPO clipping epsilon.
        entropy_coef: Entropy bonus coefficient.
        vf_coef: Value function loss coefficient.

    Returns:
        (loss, info_dict)
    """
    obs = rollout_data["obs"]
    actions = rollout_data["actions"]
    old_log_probs = rollout_data["log_probs"]
    advantages = rollout_data["advantages"]
    returns = rollout_data["returns"]

    new_log_probs, new_values, entropy = fpolicy.evaluate_actions(obs, actions)

    ratio = torch.exp(new_log_probs - old_log_probs.detach())
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    actor_loss = -torch.min(surr1, surr2).mean()
    value_loss = nn.functional.mse_loss(new_values, returns)
    entropy_loss = -entropy.mean()

    loss = actor_loss + vf_coef * value_loss + entropy_coef * entropy_loss
    return loss, {
        "actor_loss": actor_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": -entropy_loss.item(),
    }


class MetaPPO:
    """
    Meta-Proximal Policy Optimization.

    Combines MAML-style bi-level optimization with PPO's clipped surrogate
    objective in the inner loop.  This is the primary AdaptRL algorithm:

      Inner loop: PPO updates on task-specific support rollouts.
      Outer loop: MAML meta-gradient through inner updates on query rollouts.

    Args:
        meta_policy: MetaPolicy to meta-train.
        meta_lr: Outer-loop Adam learning rate.
        inner_lr: Inner-loop SGD step size.
        num_inner_steps: Number of inner PPO steps per task.
        ppo_config: Dict with PPO hyper-parameters forwarded to inner loop.
            Keys: clip_eps, entropy_coef, vf_coef, gamma, gae_lambda.
        first_order: If True, use FOMAML (stop gradients at inner steps).
        max_grad_norm: Gradient clipping for meta-optimizer.
    """

    def __init__(
        self,
        meta_policy: nn.Module,
        meta_lr: float = 1e-3,
        inner_lr: float = 0.1,
        num_inner_steps: int = 5,
        ppo_config: Optional[Dict[str, Any]] = None,
        first_order: bool = False,
        max_grad_norm: float = 0.5,
    ):
        if not _HIGHER_AVAILABLE:
            raise ImportError("The `higher` library is required. Install: pip install higher")

        self.meta_policy = meta_policy
        self.inner_lr = inner_lr
        self.num_inner_steps = num_inner_steps
        self.first_order = first_order
        self.max_grad_norm = max_grad_norm

        cfg = ppo_config or {}
        self.clip_eps = cfg.get("clip_eps", 0.2)
        self.entropy_coef = cfg.get("entropy_coef", 0.01)
        self.vf_coef = cfg.get("vf_coef", 0.5)
        self.gamma = cfg.get("gamma", 0.99)
        self.gae_lambda = cfg.get("gae_lambda", 0.95)

        self.meta_optimizer = optim.Adam(meta_policy.parameters(), lr=meta_lr)
        self._step = 0

    # ------------------------------------------------------------------
    # Rollout collection
    # ------------------------------------------------------------------

    def _collect_rollout(
        self,
        env: gym.Env,
        policy: nn.Module,
        num_steps: int,
        device: torch.device = torch.device("cpu"),
    ) -> RolloutBuffer:
        """
        Collect ``num_steps`` transitions from ``env`` using ``policy``.

        Computes GAE advantages before returning so the buffer is ready for
        PPO loss computation.

        Returns:
            Filled RolloutBuffer with computed advantages and returns.
        """
        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(np.prod(env.action_space.shape))
        buffer = RolloutBuffer(num_steps, obs_dim, action_dim, device=device)

        obs, _ = env.reset()
        policy.eval()
        with torch.no_grad():
            for _ in range(num_steps):
                obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                action, log_prob, value = policy.get_action(obs_t, deterministic=False)

                action_np = action.squeeze(0).cpu().numpy()
                next_obs, reward, terminated, truncated, _ = env.step(action_np)
                done = float(terminated or truncated)

                buffer.add(
                    obs=obs,
                    action=action_np,
                    reward=float(reward),
                    done=done,
                    value=value.item(),
                    log_prob=log_prob.item(),
                )

                if terminated or truncated:
                    obs, _ = env.reset()
                else:
                    obs = next_obs

            # Bootstrap value for GAE
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            last_value = policy.get_value(obs_t).item()

        buffer.compute_returns_and_advantages(last_value, self.gamma, self.gae_lambda)
        policy.train()
        return buffer

    # ------------------------------------------------------------------
    # Inner loop
    # ------------------------------------------------------------------

    def _inner_ppo_update(
        self,
        fpolicy: nn.Module,
        diffopt: Any,
        rollout: RolloutBuffer,
        num_steps: int,
    ) -> Dict[str, float]:
        """
        Run ``num_steps`` inner PPO updates using the differentiable optimizer.

        Args:
            fpolicy: higher-tracked functional policy.
            diffopt: higher differentiable optimizer.
            rollout: RolloutBuffer with computed advantages.
            num_steps: Number of inner gradient steps.

        Returns:
            Dict of mean inner-step statistics.
        """
        data = rollout.to_tensors()
        # Normalize advantages for inner loop stability
        adv = data["advantages"]
        data["advantages"] = (adv - adv.mean()) / (adv.std() + 1e-8)

        stats_agg: Dict[str, float] = {"actor_loss": 0, "value_loss": 0, "entropy": 0}
        for _ in range(num_steps):
            loss, info = _ppo_surrogate_loss(
                fpolicy, data, self.clip_eps, self.entropy_coef, self.vf_coef
            )
            diffopt.step(loss)
            for k in stats_agg:
                stats_agg[k] += info.get(k, 0)

        return {k: v / num_steps for k, v in stats_agg.items()}

    # ------------------------------------------------------------------
    # Meta-train step
    # ------------------------------------------------------------------

    def meta_train_step(
        self,
        task_batch: List[Dict[str, Any]],
    ) -> Dict[str, float]:
        """
        Perform one outer meta-update.

        Each element of ``task_batch`` must be a dict:
          - ``"support_rollout"``: RolloutBuffer collected on the task (for inner loop).
          - ``"query_rollout"``: RolloutBuffer on the same task (for outer loss).

        Returns:
            Dict with 'meta_loss', 'mean_inner_actor_loss', 'num_tasks'.
        """
        self.meta_optimizer.zero_grad()
        inner_opt = optim.SGD(self.meta_policy.parameters(), lr=self.inner_lr)

        total_meta_loss = torch.tensor(
            0.0, device=next(self.meta_policy.parameters()).device
        )
        all_inner_stats: List[Dict[str, float]] = []

        for task in task_batch:
            support_rollout: RolloutBuffer = task["support_rollout"]
            query_rollout: RolloutBuffer = task["query_rollout"]

            # Normalize query advantages
            query_data = query_rollout.to_tensors()
            q_adv = query_data["advantages"]
            query_data["advantages"] = (q_adv - q_adv.mean()) / (q_adv.std() + 1e-8)

            with higher.innerloop_ctx(
                self.meta_policy,
                inner_opt,
                copy_initial_weights=False,
                track_higher_grads=not self.first_order,
            ) as (fpolicy, diffopt):
                inner_stats = self._inner_ppo_update(
                    fpolicy, diffopt, support_rollout, self.num_inner_steps
                )
                all_inner_stats.append(inner_stats)

                # Outer loss: evaluate adapted policy on query set
                outer_loss, _ = _ppo_surrogate_loss(
                    fpolicy, query_data, self.clip_eps, self.entropy_coef, self.vf_coef
                )
                total_meta_loss = total_meta_loss + outer_loss

        meta_loss = total_meta_loss / len(task_batch)
        meta_loss.backward()
        nn.utils.clip_grad_norm_(self.meta_policy.parameters(), self.max_grad_norm)
        self.meta_optimizer.step()
        self._step += 1

        # Aggregate inner stats
        mean_inner: Dict[str, float] = {}
        for k in all_inner_stats[0]:
            mean_inner[f"inner_{k}"] = float(
                sum(s[k] for s in all_inner_stats) / len(all_inner_stats)
            )

        return {"meta_loss": meta_loss.item(), "num_tasks": len(task_batch), **mean_inner}

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def state_dict(self) -> Dict:
        return {
            "meta_policy": self.meta_policy.state_dict(),
            "meta_optimizer": self.meta_optimizer.state_dict(),
            "step": self._step,
        }

    def load_state_dict(self, state: Dict) -> None:
        self.meta_policy.load_state_dict(state["meta_policy"])
        self.meta_optimizer.load_state_dict(state["meta_optimizer"])
        self._step = state.get("step", 0)
