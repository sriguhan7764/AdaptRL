"""Policy distillation: compress a large teacher policy into a smaller student."""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal, kl_divergence
import gymnasium as gym
from typing import Dict, List, Optional, Tuple

from adaptrl.utils.replay_buffer import ReplayBuffer


class PolicyDistillation:
    """
    Knowledge distillation from a large teacher MetaPolicy to a smaller StudentPolicy.

    Distillation loss is a convex combination of:
      1. KL divergence between teacher and student action distributions.
         KL(π_teacher || π_student) — encourages student to mimic teacher.
      2. Behavioural cloning loss on teacher actions (negative log-likelihood
         under the student).

    For continuous actions, temperature scaling is applied to the teacher's
    standard deviation: std_teacher_scaled = std_teacher / temperature.
    A smaller temperature makes the teacher's distribution *sharper*
    (higher confidence), which forces the student to be more precise.

    Args:
        teacher_policy: Large, pre-trained MetaPolicy (frozen during distillation).
        student_policy: Smaller StudentPolicy to train.
        temperature: Temperature for softening teacher distribution.
        alpha: Weight of KL term vs. BC term.  Loss = alpha * KL + (1-alpha) * BC.
        lr: Student Adam learning rate.
        device: Torch device.
    """

    def __init__(
        self,
        teacher_policy: nn.Module,
        student_policy: nn.Module,
        temperature: float = 3.0,
        alpha: float = 0.5,
        lr: float = 1e-3,
        device: Optional[torch.device] = None,
    ):
        self.teacher = teacher_policy
        self.student = student_policy
        self.temperature = temperature
        self.alpha = alpha
        self.device = device or torch.device("cpu")

        # Freeze teacher
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher.eval()

        self.optimizer = optim.Adam(self.student.parameters(), lr=lr)
        self._step = 0

    # ------------------------------------------------------------------
    # Data collection
    # ------------------------------------------------------------------

    def _collect_teacher_data(
        self,
        env: gym.Env,
        num_steps: int,
        replay_buffer: ReplayBuffer,
    ) -> None:
        """
        Roll out the teacher policy in the environment and store
        (obs, action, reward, done, teacher_mean, teacher_std) in the buffer.
        """
        obs, _ = env.reset()
        for _ in range(num_steps):
            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                teacher_dist = self.teacher.get_distribution(obs_t)
                teacher_mean = teacher_dist.mean.squeeze(0).cpu().numpy()
                teacher_std = teacher_dist.stddev.squeeze(0).cpu().numpy()
                action = teacher_dist.mean.squeeze(0).cpu().numpy()  # deterministic

            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = float(terminated or truncated)

            replay_buffer.add(
                obs=obs,
                action=action,
                reward=float(reward),
                done=done,
                next_obs=next_obs,
                teacher_mean=teacher_mean,
                teacher_std=teacher_std,
            )

            obs = next_obs if not (terminated or truncated) else env.reset()[0]

    # ------------------------------------------------------------------
    # Distillation loss
    # ------------------------------------------------------------------

    def _distillation_loss(
        self,
        obs: torch.Tensor,
        teacher_means: torch.Tensor,
        teacher_stds: torch.Tensor,
        env_rewards: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the distillation loss.

        Temperature scaling makes the teacher sharper:
            std_scaled = std_teacher / temperature

        Loss = alpha * KL(teacher_scaled || student)
             + (1 - alpha) * NLL_student(teacher_mean)

        Args:
            obs: Batch of observations, shape (B, obs_dim).
            teacher_means: Teacher distribution means, shape (B, action_dim).
            teacher_stds: Teacher distribution stds, shape (B, action_dim).
            env_rewards: Optional environment rewards for reward-weighted loss.

        Returns:
            (total_loss, info_dict)
        """
        # Temperature-scaled teacher distribution
        teacher_std_scaled = teacher_stds / self.temperature
        teacher_dist = Normal(teacher_means, teacher_std_scaled.clamp(min=1e-6))

        # Student distribution
        student_dist = self.student.get_action_distribution(obs)

        # KL divergence: KL(teacher || student)
        kl = kl_divergence(teacher_dist, student_dist).sum(dim=-1)  # (B,)

        # Behavioural cloning: -log π_student(teacher_mean)
        bc_loss = -student_dist.log_prob(teacher_means).sum(dim=-1)  # (B,)

        if env_rewards is not None:
            # Reward-weighted KL to up-weight transitions from high-return regions
            weights = torch.clamp(env_rewards - env_rewards.min() + 1e-3, min=1e-3)
            weights = weights / weights.sum()
            kl = (kl * weights * len(obs)).mean()
            bc_loss = (bc_loss * weights * len(obs)).mean()
        else:
            kl = kl.mean()
            bc_loss = bc_loss.mean()

        total_loss = self.alpha * kl + (1 - self.alpha) * bc_loss
        return total_loss, {"kl_loss": kl.item(), "bc_loss": bc_loss.item(),
                            "total_loss": total_loss.item()}

    # ------------------------------------------------------------------
    # Main distillation loop
    # ------------------------------------------------------------------

    def distill(
        self,
        env: gym.Env,
        num_steps: int = 10_000,
        rollout_steps: int = 2_000,
        batch_size: int = 256,
        buffer_capacity: int = 100_000,
        log_interval: int = 500,
    ) -> List[Dict[str, float]]:
        """
        Full distillation training loop.

        1. Collect teacher rollouts into a replay buffer.
        2. Sample minibatches and update the student via distillation loss.
        3. Periodically re-collect fresh teacher data.

        Returns:
            List of per-step training statistics.
        """
        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(np.prod(env.action_space.shape))
        buffer = ReplayBuffer(
            capacity=buffer_capacity,
            obs_dim=obs_dim,
            action_dim=action_dim,
            device=self.device,
        )
        buffer.enable_teacher_storage()

        # Initial data collection
        self._collect_teacher_data(env, min(rollout_steps, num_steps // 2), buffer)

        history: List[Dict[str, float]] = []
        self.student.train()

        for step in range(num_steps):
            if len(buffer) < batch_size:
                continue

            batch = buffer.sample(batch_size)
            obs = batch["obs"]
            teacher_means = batch["teacher_means"]
            teacher_stds = batch["teacher_stds"]
            rewards = batch.get("rewards")

            loss, info = self._distillation_loss(obs, teacher_means, teacher_stds, rewards)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.student.parameters(), 0.5)
            self.optimizer.step()

            self._step += 1
            info["step"] = self._step

            if step % log_interval == 0:
                history.append(info)

            # Refresh teacher data periodically
            if step % rollout_steps == 0 and step > 0:
                self._collect_teacher_data(env, rollout_steps, buffer)

        return history

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate_compression(
        self,
        env: gym.Env,
        num_episodes: int = 10,
    ) -> Dict[str, float]:
        """
        Compare teacher and student performance on the environment.

        Returns:
            Dict with 'teacher_mean_return', 'student_mean_return',
            'teacher_std_return', 'student_std_return', 'compression_ratio'.
        """

        def run_policy(policy: nn.Module) -> List[float]:
            returns = []
            policy.eval()
            for _ in range(num_episodes):
                obs, _ = env.reset()
                ep_ret = 0.0
                done = False
                while not done:
                    obs_t = torch.tensor(
                        obs, dtype=torch.float32, device=self.device
                    ).unsqueeze(0)
                    with torch.no_grad():
                        action, _, _ = policy.get_action(obs_t, deterministic=True)
                    action_np = action.squeeze(0).cpu().numpy()
                    obs, reward, terminated, truncated, _ = env.step(action_np)
                    ep_ret += reward
                    done = terminated or truncated
                returns.append(ep_ret)
            return returns

        teacher_returns = run_policy(self.teacher)
        student_returns = run_policy(self.student)

        # Parameter count ratio
        teacher_params = sum(p.numel() for p in self.teacher.parameters())
        student_params = sum(p.numel() for p in self.student.parameters())
        compression_ratio = teacher_params / max(student_params, 1)

        return {
            "teacher_mean_return": float(np.mean(teacher_returns)),
            "teacher_std_return": float(np.std(teacher_returns)),
            "student_mean_return": float(np.mean(student_returns)),
            "student_std_return": float(np.std(student_returns)),
            "compression_ratio": compression_ratio,
            "teacher_params": teacher_params,
            "student_params": student_params,
        }
