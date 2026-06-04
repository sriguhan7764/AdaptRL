"""Meta-RL evaluation utilities: adaptation curves and sample efficiency."""
import copy
import logging
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
from typing import Dict, List, Optional, Tuple

try:
    import higher
    _HIGHER_AVAILABLE = True
except ImportError:
    _HIGHER_AVAILABLE = False

from adaptrl.envs.task_distribution import TaskDistribution
from adaptrl.utils.rollout import RolloutBuffer

logger = logging.getLogger(__name__)


def _collect_rollout_eval(
    env,
    policy: nn.Module,
    num_steps: int,
    gamma: float,
    gae_lambda: float,
    device: torch.device,
) -> Tuple[RolloutBuffer, float]:
    """Collect rollout and compute GAE; returns (buffer, mean_episode_return)."""
    obs_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    buffer = RolloutBuffer(num_steps, obs_dim, action_dim, device=device)

    obs, _ = env.reset()
    ep_returns = []
    ep_ret = 0.0
    policy.eval()

    with torch.no_grad():
        for _ in range(num_steps):
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            action, log_prob, value = policy.get_action(obs_t, deterministic=False)
            action_np = action.squeeze(0).cpu().numpy()
            next_obs, reward, terminated, truncated, _ = env.step(action_np)
            done = float(terminated or truncated)
            ep_ret += reward
            buffer.add(obs, action_np, float(reward), done, value.item(), log_prob.item())
            if terminated or truncated:
                ep_returns.append(ep_ret)
                ep_ret = 0.0
                obs, _ = env.reset()
            else:
                obs = next_obs
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        last_value = policy.get_value(obs_t).item()

    buffer.compute_returns_and_advantages(last_value, gamma, gae_lambda)
    mean_ret = float(np.mean(ep_returns)) if ep_returns else ep_ret
    return buffer, mean_ret


def _adapt_one_step(
    policy: nn.Module,
    buffer: RolloutBuffer,
    inner_lr: float,
    clip_eps: float,
    entropy_coef: float,
    vf_coef: float,
    device: torch.device,
) -> nn.Module:
    """
    Perform one inner PPO gradient step (test-time adaptation).

    Returns an adapted copy of the policy via ``higher.innerloop_ctx``.
    If higher is unavailable, falls back to a manual gradient step.
    """
    data = buffer.to_tensors()
    adv = data["advantages"]
    data["advantages"] = (adv - adv.mean()) / (adv.std() + 1e-8)

    if _HIGHER_AVAILABLE:
        inner_opt = optim.SGD(policy.parameters(), lr=inner_lr)
        with higher.innerloop_ctx(
            policy, inner_opt, copy_initial_weights=True, track_higher_grads=False
        ) as (fpolicy, diffopt):
            obs, actions = data["obs"], data["actions"]
            old_log_probs, advantages = data["log_probs"], data["advantages"]
            returns = data["returns"]
            new_log_probs, new_values, entropy = fpolicy.evaluate_actions(obs, actions)
            ratio = torch.exp(new_log_probs - old_log_probs)
            surr = torch.min(
                ratio * advantages,
                torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages,
            )
            loss = (
                -surr.mean()
                + vf_coef * nn.functional.mse_loss(new_values, returns)
                - entropy_coef * entropy.mean()
            )
            diffopt.step(loss)
            # Clone and copy adapted params
            adapted = copy.deepcopy(policy)
            with torch.no_grad():
                for p_out, p_in in zip(adapted.parameters(), fpolicy.parameters()):
                    p_out.data.copy_(p_in.data)
        return adapted
    else:
        # Fallback: manual first-order gradient step
        adapted = copy.deepcopy(policy)
        adapted.train()
        opt = optim.SGD(adapted.parameters(), lr=inner_lr)
        obs, actions = data["obs"], data["actions"]
        old_log_probs, advantages, returns = (
            data["log_probs"], data["advantages"], data["returns"]
        )
        new_log_probs, new_values, entropy = adapted.evaluate_actions(obs, actions)
        ratio = torch.exp(new_log_probs - old_log_probs.detach())
        surr = torch.min(
            ratio * advantages,
            torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages,
        )
        loss = (
            -surr.mean()
            + vf_coef * nn.functional.mse_loss(new_values, returns)
            - entropy_coef * entropy.mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        return adapted


class MetaRLEvaluator:
    """
    Evaluates meta-learning algorithms via few-shot adaptation curves.

    Computes:
      - Adaptation curve: episode return vs. gradient steps taken.
      - Sample efficiency: total env steps required to reach a return threshold.
      - Final performance: mean ± std return after full adaptation.

    Args:
        inner_lr: Inner-loop step size used at test time.
        rollout_steps: Steps per rollout for support/query collection.
        gamma: Discount factor for GAE.
        gae_lambda: GAE lambda.
        clip_eps: PPO clip epsilon for inner updates.
        entropy_coef: Entropy coefficient for inner updates.
        vf_coef: Value function coefficient for inner updates.
        device: Torch device.
    """

    def __init__(
        self,
        inner_lr: float = 0.1,
        rollout_steps: int = 200,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        vf_coef: float = 0.5,
        device: Optional[torch.device] = None,
    ):
        self.inner_lr = inner_lr
        self.rollout_steps = rollout_steps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.vf_coef = vf_coef
        self.device = device or torch.device("cpu")

    def evaluate_adaptation(
        self,
        meta_policy: nn.Module,
        task_distribution: TaskDistribution,
        num_tasks: int = 10,
        num_adapt_steps: int = 5,
        num_episodes: int = 1,
    ) -> Dict[str, List[float]]:
        """
        Compute adaptation curves for ``num_tasks`` sampled tasks.

        For each task:
          - step 0: performance of the raw meta-policy (0 gradient steps)
          - step k: performance after k inner gradient steps on support data

        Returns:
            Dict:
              - 'steps': [0, 1, ..., num_adapt_steps]
              - 'mean_return': mean return across tasks at each step
              - 'std_return': std across tasks at each step
              - 'all_returns': shape (num_tasks, num_adapt_steps+1)
        """
        task_envs = task_distribution.sample_tasks(num_tasks)
        all_returns = []

        for env in task_envs:
            task_returns = []
            current_policy = copy.deepcopy(meta_policy)

            for step in range(num_adapt_steps + 1):
                # Evaluate current policy
                _, mean_ret = _collect_rollout_eval(
                    env, current_policy, self.rollout_steps,
                    self.gamma, self.gae_lambda, self.device
                )
                task_returns.append(mean_ret)

                if step < num_adapt_steps:
                    # Collect support data and adapt
                    support_buf, _ = _collect_rollout_eval(
                        env, current_policy, self.rollout_steps,
                        self.gamma, self.gae_lambda, self.device
                    )
                    current_policy = _adapt_one_step(
                        current_policy, support_buf,
                        self.inner_lr, self.clip_eps,
                        self.entropy_coef, self.vf_coef, self.device
                    )

            all_returns.append(task_returns)
            env.close()

        all_returns = np.array(all_returns)  # (num_tasks, num_adapt_steps+1)
        return {
            "steps": list(range(num_adapt_steps + 1)),
            "mean_return": all_returns.mean(axis=0).tolist(),
            "std_return": all_returns.std(axis=0).tolist(),
            "all_returns": all_returns.tolist(),
        }

    def compute_sample_efficiency(
        self,
        meta_results: List[Dict[str, float]],
        baseline_results: List[Dict[str, float]],
        threshold_return: float,
    ) -> Dict[str, float]:
        """
        Compute sample reduction percentage relative to PPO baseline.

        Both ``meta_results`` and ``baseline_results`` are lists of dicts
        with keys ``"timestep"`` and ``"eval_return_mean"``.

        Returns:
            Dict:
              - 'meta_samples_to_threshold': env steps for meta to reach threshold
              - 'baseline_samples_to_threshold': env steps for baseline
              - 'sample_reduction_pct': % reduction (positive = better)
              - 'threshold_return': the return threshold used
        """

        def _steps_to_threshold(results: List[Dict], threshold: float) -> Optional[float]:
            for entry in results:
                if entry.get("eval_return_mean", -np.inf) >= threshold:
                    return float(entry["timestep"])
            return None

        meta_steps = _steps_to_threshold(meta_results, threshold_return)
        baseline_steps = _steps_to_threshold(baseline_results, threshold_return)

        if meta_steps is None or baseline_steps is None:
            return {
                "meta_samples_to_threshold": meta_steps,
                "baseline_samples_to_threshold": baseline_steps,
                "sample_reduction_pct": None,
                "threshold_return": threshold_return,
                "note": "One or both methods did not reach the threshold.",
            }

        reduction_pct = 100.0 * (baseline_steps - meta_steps) / baseline_steps
        return {
            "meta_samples_to_threshold": meta_steps,
            "baseline_samples_to_threshold": baseline_steps,
            "sample_reduction_pct": reduction_pct,
            "threshold_return": threshold_return,
        }

    def evaluate_final_performance(
        self,
        policy: nn.Module,
        env,
        num_episodes: int = 20,
        deterministic: bool = True,
    ) -> Dict[str, float]:
        """
        Evaluate final policy performance over ``num_episodes`` episodes.

        Returns:
            Dict with 'mean_return', 'std_return', 'min_return', 'max_return'.
        """
        policy.eval()
        returns = []

        for _ in range(num_episodes):
            obs, _ = env.reset()
            ep_ret = 0.0
            done = False
            while not done:
                obs_t = torch.tensor(
                    obs, dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                with torch.no_grad():
                    action, _, _ = policy.get_action(obs_t, deterministic=deterministic)
                obs, reward, terminated, truncated, _ = env.step(
                    action.squeeze(0).cpu().numpy()
                )
                ep_ret += reward
                done = terminated or truncated
            returns.append(ep_ret)

        returns_arr = np.array(returns)
        return {
            "mean_return": float(returns_arr.mean()),
            "std_return": float(returns_arr.std()),
            "min_return": float(returns_arr.min()),
            "max_return": float(returns_arr.max()),
            "num_episodes": num_episodes,
        }
