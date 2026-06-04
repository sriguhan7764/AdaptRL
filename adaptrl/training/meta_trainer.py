"""Meta-trainer orchestrating the full MAML / MetaPPO training loop."""
import os
import time
import logging
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional, Any

try:
    from tqdm import tqdm
    _TQDM = True
except ImportError:
    _TQDM = False

try:
    import wandb
    _WANDB = True
except ImportError:
    _WANDB = False

from adaptrl.envs.task_distribution import TaskDistribution
from adaptrl.algorithms.meta_ppo import MetaPPO

logger = logging.getLogger(__name__)


class MetaTrainer:
    """
    Orchestrates meta-training of the MetaPPO algorithm.

    Training loop:
      For each meta-iteration:
        1. Sample ``meta_batch_size`` tasks from the task distribution.
        2. For each task, collect a support rollout (inner-loop data)
           and a query rollout (outer-loop data).
        3. Call ``algorithm.meta_train_step(task_batch)`` for the outer update.
        4. Periodically evaluate few-shot adaptation performance.
        5. Save checkpoints.

    Args:
        algorithm: MetaPPO (or MAML) algorithm instance.
        task_distribution: TaskDistribution for sampling environments.
        config: Training hyper-parameters dict.  Expected keys:
            - num_meta_iterations (int)
            - meta_batch_size (int)
            - rollout_steps (int)
            - eval_interval (int)
            - save_interval (int)
            - num_eval_tasks (int)
            - num_adapt_steps (int)
            - output_dir (str)
            - use_wandb (bool)
            - device (str)
        seed: Random seed.
    """

    def __init__(
        self,
        algorithm: MetaPPO,
        task_distribution: TaskDistribution,
        config: Dict[str, Any],
        seed: int = 42,
    ):
        self.algorithm = algorithm
        self.task_dist = task_distribution
        self.config = config
        self.seed = seed

        self.num_meta_iterations = config.get("num_meta_iterations", 1000)
        self.meta_batch_size = config.get("meta_batch_size", 20)
        self.rollout_steps = config.get("rollout_steps", 200)
        self.eval_interval = config.get("eval_interval", 50)
        self.save_interval = config.get("save_interval", 100)
        self.num_eval_tasks = config.get("num_eval_tasks", 10)
        self.num_adapt_steps = config.get("num_adapt_steps", 5)
        self.output_dir = Path(config.get("output_dir", "outputs/meta"))
        self.use_wandb = config.get("use_wandb", False) and _WANDB
        self.device = torch.device(config.get("device", "cpu"))

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._iteration = 0
        self._best_eval_return = -float("inf")
        self._train_history: List[Dict] = []

        torch.manual_seed(seed)
        np.random.seed(seed)

    # ------------------------------------------------------------------
    # Data collection for one task
    # ------------------------------------------------------------------

    def _collect_task_data(self, env) -> Dict[str, Any]:
        """
        Collect both support and query rollouts for a single task environment.

        Returns:
            Dict with 'support_rollout' and 'query_rollout'.
        """
        support_rollout = self.algorithm._collect_rollout(
            env, self.algorithm.meta_policy, self.rollout_steps, self.device
        )
        query_rollout = self.algorithm._collect_rollout(
            env, self.algorithm.meta_policy, self.rollout_steps, self.device
        )
        return {"support_rollout": support_rollout, "query_rollout": query_rollout}

    # ------------------------------------------------------------------
    # One meta-training iteration
    # ------------------------------------------------------------------

    def _meta_train_iteration(self) -> Dict[str, float]:
        """
        Sample tasks, collect rollouts, and perform one meta-update.

        Returns:
            Training statistics dict.
        """
        task_envs = self.task_dist.sample_tasks(self.meta_batch_size)

        task_batch = []
        ep_returns = []
        for env in task_envs:
            task_data = self._collect_task_data(env)
            task_batch.append(task_data)
            # Track pre-adaptation episode returns for monitoring
            ep_returns.extend(task_data["support_rollout"].episode_returns().tolist())
            env.close()

        stats = self.algorithm.meta_train_step(task_batch)
        stats["pre_adapt_return"] = float(np.mean(ep_returns)) if ep_returns else 0.0
        return stats

    # ------------------------------------------------------------------
    # Few-shot evaluation
    # ------------------------------------------------------------------

    def _evaluate_meta(
        self,
        num_eval_tasks: Optional[int] = None,
        num_adapt_steps: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Evaluate the meta-policy via few-shot adaptation on held-out tasks.

        For each eval task:
          1. Collect a support rollout with the meta-policy.
          2. Adapt the meta-policy to this task (test-time inner loop).
          3. Evaluate the adapted policy on a query rollout.

        Returns:
            Dict with 'eval_return_mean', 'eval_return_std',
            'pre_adapt_return_mean'.
        """
        num_eval_tasks = num_eval_tasks or self.num_eval_tasks
        num_adapt_steps = num_adapt_steps or self.num_adapt_steps

        task_envs = self.task_dist.sample_tasks(num_eval_tasks)
        pre_adapt_returns = []
        post_adapt_returns = []

        for env in task_envs:
            # Pre-adaptation performance
            support_rollout = self.algorithm._collect_rollout(
                env, self.algorithm.meta_policy, self.rollout_steps, self.device
            )
            pre_adapt_returns.extend(support_rollout.episode_returns().tolist())

            # Adapt
            from adaptrl.algorithms.maml import MAML
            # Use higher-based adaptation through MetaPPO's inner loop
            adapted_policy = self._adapt_policy(support_rollout, num_adapt_steps)

            # Post-adaptation performance
            query_rollout = self.algorithm._collect_rollout(
                env, adapted_policy, self.rollout_steps, self.device
            )
            post_adapt_returns.extend(query_rollout.episode_returns().tolist())
            env.close()

        return {
            "eval_return_mean": float(np.mean(post_adapt_returns)),
            "eval_return_std": float(np.std(post_adapt_returns)),
            "pre_adapt_return_mean": float(np.mean(pre_adapt_returns)),
        }

    def _adapt_policy(self, support_rollout, num_adapt_steps: int):
        """Perform test-time adaptation using the algorithm's inner loop."""
        import copy
        import higher
        import torch.optim as optim
        from adaptrl.algorithms.meta_ppo import _ppo_surrogate_loss

        meta_policy = self.algorithm.meta_policy
        inner_opt = optim.SGD(meta_policy.parameters(), lr=self.algorithm.inner_lr)
        data = support_rollout.to_tensors()
        adv = data["advantages"]
        data["advantages"] = (adv - adv.mean()) / (adv.std() + 1e-8)

        with higher.innerloop_ctx(
            meta_policy,
            inner_opt,
            copy_initial_weights=True,
            track_higher_grads=False,
        ) as (fpolicy, diffopt):
            for _ in range(num_adapt_steps):
                loss, _ = _ppo_surrogate_loss(fpolicy, data)
                diffopt.step(loss)

            # Extract adapted parameters into a regular clone
            if hasattr(meta_policy, "clone"):
                adapted = meta_policy.clone()
            else:
                adapted = copy.deepcopy(meta_policy)
            with torch.no_grad():
                for p_out, p_in in zip(adapted.parameters(), fpolicy.parameters()):
                    p_out.data.copy_(p_in.data)

        return adapted

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self) -> List[Dict]:
        """
        Run the full meta-training loop.

        Returns:
            Training history (list of per-iteration stat dicts).
        """
        logger.info(
            f"Starting MetaPPO training for {self.num_meta_iterations} iterations, "
            f"meta_batch_size={self.meta_batch_size}, device={self.device}"
        )

        iterator = (
            tqdm(range(self.num_meta_iterations), desc="Meta-Train")
            if _TQDM
            else range(self.num_meta_iterations)
        )

        for iteration in iterator:
            self._iteration = iteration
            t0 = time.time()

            train_stats = self._meta_train_iteration()
            train_stats["iteration"] = iteration
            train_stats["time_s"] = time.time() - t0
            self._train_history.append(train_stats)

            if _TQDM:
                iterator.set_postfix(
                    {
                        "meta_loss": f"{train_stats.get('meta_loss', 0):.4f}",
                        "pre_ret": f"{train_stats.get('pre_adapt_return', 0):.2f}",
                    }
                )
            else:
                if iteration % 10 == 0:
                    logger.info(
                        f"[{iteration}/{self.num_meta_iterations}] "
                        f"meta_loss={train_stats.get('meta_loss', 0):.4f}, "
                        f"pre_ret={train_stats.get('pre_adapt_return', 0):.2f}"
                    )

            # Periodic evaluation
            if iteration % self.eval_interval == 0 and iteration > 0:
                eval_stats = self._evaluate_meta()
                eval_stats["iteration"] = iteration
                mean_ret = eval_stats["eval_return_mean"]
                logger.info(
                    f"[Eval @ {iteration}] mean_return={mean_ret:.2f} ± "
                    f"{eval_stats['eval_return_std']:.2f}"
                )
                if self.use_wandb:
                    wandb.log({**train_stats, **eval_stats})
                if mean_ret > self._best_eval_return:
                    self._best_eval_return = mean_ret
                    self._save_checkpoint("best_checkpoint.pt")
            elif self.use_wandb:
                wandb.log(train_stats)

            # Periodic checkpoint
            if iteration % self.save_interval == 0 and iteration > 0:
                self._save_checkpoint(f"checkpoint_{iteration:06d}.pt")

        # Final checkpoint
        self._save_checkpoint("final_checkpoint.pt")
        logger.info(f"Training complete. Best eval return: {self._best_eval_return:.2f}")
        return self._train_history

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _save_checkpoint(self, filename: str) -> None:
        """Save algorithm state and training metadata to disk."""
        path = self.output_dir / filename
        checkpoint = {
            "iteration": self._iteration,
            "algorithm_state": self.algorithm.state_dict(),
            "best_eval_return": self._best_eval_return,
            "config": self.config,
        }
        torch.save(checkpoint, path)
        logger.debug(f"Saved checkpoint: {path}")

    def load_checkpoint(self, path: str) -> None:
        """Load a checkpoint from disk."""
        checkpoint = torch.load(path, map_location=self.device)
        self.algorithm.load_state_dict(checkpoint["algorithm_state"])
        self._iteration = checkpoint.get("iteration", 0)
        self._best_eval_return = checkpoint.get("best_eval_return", -float("inf"))
        logger.info(f"Loaded checkpoint from {path} (iteration={self._iteration})")
