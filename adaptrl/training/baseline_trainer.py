"""Baseline PPO trainer for sample-efficiency comparison."""
import logging
import time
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

import gymnasium as gym

from adaptrl.algorithms.ppo import PPO
from adaptrl.utils.rollout import RolloutBuffer

logger = logging.getLogger(__name__)


class BaselineTrainer:
    """
    Vanilla PPO trainer used as the sample-efficiency comparison baseline.

    Trains a single policy on a fixed task environment using standard PPO.
    Tracks a sample-efficiency curve (return vs. total environment steps) so
    that AdaptRL's sample reduction can be quantified.

    Args:
        algorithm: Configured PPO instance.
        env_fn: Callable that returns a fresh gym.Env (for vectorized envs in future).
        config: Training hyper-parameters dict.  Expected keys:
            - total_timesteps (int)
            - rollout_steps (int)
            - eval_interval (int, in timesteps)
            - eval_episodes (int)
            - save_interval (int, in timesteps)
            - output_dir (str)
            - use_wandb (bool)
            - device (str)
        seed: Random seed.
    """

    def __init__(
        self,
        algorithm: PPO,
        env_fn,
        config: Dict[str, Any],
        seed: int = 42,
    ):
        self.algorithm = algorithm
        self.env_fn = env_fn
        self.config = config
        self.seed = seed

        self.total_timesteps = config.get("total_timesteps", 2_000_000)
        self.rollout_steps = config.get("rollout_steps", 2048)
        self.eval_interval = config.get("eval_interval", 10_000)
        self.eval_episodes = config.get("eval_episodes", 10)
        self.save_interval = config.get("save_interval", 50_000)
        self.output_dir = Path(config.get("output_dir", "outputs/ppo_baseline"))
        self.use_wandb = config.get("use_wandb", False) and _WANDB
        self.device = torch.device(config.get("device", "cpu"))

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._timestep = 0
        self._best_return = -float("inf")
        self._train_history: List[Dict] = []

        # Sample-efficiency tracking: (timestep, return) pairs at eval points
        self.sample_efficiency_curve: List[Dict[str, float]] = []

        torch.manual_seed(seed)
        np.random.seed(seed)

    # ------------------------------------------------------------------
    # One rollout collection
    # ------------------------------------------------------------------

    def _collect_rollout(
        self,
        env: gym.Env,
    ) -> RolloutBuffer:
        """
        Collect ``self.rollout_steps`` transitions from the environment.

        Returns a RolloutBuffer WITHOUT pre-computed GAE — PPO.update() handles that.
        """
        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(np.prod(env.action_space.shape))
        buffer = RolloutBuffer(self.rollout_steps, obs_dim, action_dim, device=self.device)

        obs, _ = env.reset()
        ep_returns = []
        ep_ret = 0.0

        self.algorithm.policy.eval()
        with torch.no_grad():
            for _ in range(self.rollout_steps):
                obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                action, log_prob, value = self.algorithm.policy.get_action(obs_t, deterministic=False)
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

            # Bootstrap last value for GAE
            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            last_value = self.algorithm.policy.get_value(obs_t).item()

        self.algorithm.policy.train()
        return buffer, last_value, ep_returns

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _evaluate(self, env: gym.Env) -> Dict[str, float]:
        """Run ``self.eval_episodes`` deterministic episodes and report returns."""
        self.algorithm.policy.eval()
        returns = []
        for _ in range(self.eval_episodes):
            obs, _ = env.reset()
            ep_ret = 0.0
            done = False
            while not done:
                obs_t = torch.tensor(
                    obs, dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                with torch.no_grad():
                    action, _, _ = self.algorithm.policy.get_action(obs_t, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(
                    action.squeeze(0).cpu().numpy()
                )
                ep_ret += reward
                done = terminated or truncated
            returns.append(ep_ret)
        self.algorithm.policy.train()
        return {
            "eval_return_mean": float(np.mean(returns)),
            "eval_return_std": float(np.std(returns)),
            "eval_return_max": float(np.max(returns)),
        }

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self) -> List[Dict]:
        """
        Run the full PPO training loop until ``total_timesteps`` is reached.

        Returns:
            Training history list.
        """
        logger.info(
            f"Starting PPO baseline training for {self.total_timesteps:,} timesteps."
        )

        env = self.env_fn()
        last_eval_step = 0
        last_save_step = 0

        pbar = (
            tqdm(total=self.total_timesteps, desc="PPO Baseline")
            if _TQDM
            else None
        )

        while self._timestep < self.total_timesteps:
            t0 = time.time()
            buffer, last_value, ep_returns = self._collect_rollout(env)
            steps_collected = buffer.size
            self._timestep += steps_collected

            update_stats = self.algorithm.update(buffer, next_value=last_value)
            update_stats["timestep"] = self._timestep
            update_stats["time_s"] = time.time() - t0
            if ep_returns:
                update_stats["train_return_mean"] = float(np.mean(ep_returns))
                update_stats["train_return_std"] = float(np.std(ep_returns))
            self._train_history.append(update_stats)

            if pbar:
                pbar.update(steps_collected)
                pbar.set_postfix(
                    {
                        "ret": f"{update_stats.get('train_return_mean', 0):.1f}",
                        "loss": f"{update_stats.get('total_loss', 0):.4f}",
                    }
                )

            # Evaluation
            if self._timestep - last_eval_step >= self.eval_interval:
                eval_stats = self._evaluate(env)
                eval_stats["timestep"] = self._timestep
                self.sample_efficiency_curve.append(eval_stats)
                mean_ret = eval_stats["eval_return_mean"]
                logger.info(
                    f"[{self._timestep:,} steps] eval_return={mean_ret:.2f} ± "
                    f"{eval_stats['eval_return_std']:.2f}"
                )
                if self.use_wandb:
                    wandb.log({**update_stats, **eval_stats})
                if mean_ret > self._best_return:
                    self._best_return = mean_ret
                    self._save_checkpoint("best_checkpoint.pt")
                last_eval_step = self._timestep
            elif self.use_wandb:
                wandb.log(update_stats)

            # Checkpoint
            if self._timestep - last_save_step >= self.save_interval:
                self._save_checkpoint(f"checkpoint_{self._timestep:09d}.pt")
                last_save_step = self._timestep

        if pbar:
            pbar.close()
        self._save_checkpoint("final_checkpoint.pt")
        env.close()
        logger.info(
            f"Training complete. Best eval return: {self._best_return:.2f}"
        )
        return self._train_history

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _save_checkpoint(self, filename: str) -> None:
        path = self.output_dir / filename
        checkpoint = {
            "timestep": self._timestep,
            "policy_state": self.algorithm.policy.state_dict(),
            "optimizer_state": self.algorithm.optimizer.state_dict(),
            "best_return": self._best_return,
            "sample_efficiency_curve": self.sample_efficiency_curve,
            "config": self.config,
        }
        torch.save(checkpoint, path)
        logger.debug(f"Saved checkpoint: {path}")

    def load_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.algorithm.policy.load_state_dict(checkpoint["policy_state"])
        self.algorithm.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self._timestep = checkpoint.get("timestep", 0)
        self._best_return = checkpoint.get("best_return", -float("inf"))
        self.sample_efficiency_curve = checkpoint.get("sample_efficiency_curve", [])
        logger.info(f"Loaded checkpoint from {path} (step={self._timestep})")
