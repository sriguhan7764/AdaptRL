#!/usr/bin/env python3
"""
Train a vanilla PPO baseline on a single locomotion task.

Usage:
    python scripts/train_ppo_baseline.py \
        --env-task halfcheetah:velocity:1.0 \
        --config configs/ppo_baseline.yaml \
        --output-dir outputs/ppo_halfcheetah_vel1 \
        --total-timesteps 2000000

The --env-task argument format is:  <env>:<task_type>:<param>
  e.g., halfcheetah:velocity:2.0   → HalfCheetahVelocityTask(target_velocity=2.0)
        halfcheetah:direction:1     → HalfCheetahDirectionTask(direction=1)
        ant:velocity:1.5            → AntVelocityTask(target_velocity=1.5)
        ant:goal:5.0                → AntGoalTask(goal_radius=5.0)
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptrl.models.actor_critic import ActorCritic
from adaptrl.algorithms.ppo import PPO
from adaptrl.training.baseline_trainer import BaselineTrainer
from adaptrl.envs.halfcheetah_tasks import (
    HalfCheetahVelocityTask,
    HalfCheetahDirectionTask,
    HalfCheetahCrippleTask,
)
from adaptrl.envs.ant_tasks import AntVelocityTask, AntGoalTask

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("train_ppo_baseline")


def parse_args():
    parser = argparse.ArgumentParser(description="Train PPO baseline")
    parser.add_argument(
        "--env-task",
        type=str,
        default="halfcheetah:velocity:1.0",
        help="Environment + task spec: <env>:<type>:<param>",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/ppo_baseline.yaml",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="Override total_timesteps from config",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/ppo_baseline",
    )
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    return parser.parse_args()


def parse_env_task(spec: str):
    """
    Parse --env-task string into (env_fn, env_id).

    Format: <env>:<task_type>:<param>
    """
    parts = spec.split(":")
    env_name = parts[0].lower()
    task_type = parts[1].lower() if len(parts) > 1 else "velocity"
    param = float(parts[2]) if len(parts) > 2 else 1.0

    if env_name == "halfcheetah":
        if task_type == "velocity":
            env_fn = lambda: HalfCheetahVelocityTask(target_velocity=param)
        elif task_type == "direction":
            env_fn = lambda: HalfCheetahDirectionTask(direction=int(param))
        elif task_type == "cripple":
            env_fn = lambda: HalfCheetahCrippleTask(cripple_joint=int(param))
        else:
            raise ValueError(f"Unknown halfcheetah task type: {task_type}")
    elif env_name == "ant":
        if task_type == "velocity":
            env_fn = lambda: AntVelocityTask(target_velocity=param)
        elif task_type == "goal":
            env_fn = lambda: AntGoalTask(goal_radius=param)
        else:
            raise ValueError(f"Unknown ant task type: {task_type}")
    else:
        raise ValueError(f"Unknown env: {env_name}")

    return env_fn


def main():
    args = parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.total_timesteps is not None:
        config["total_timesteps"] = args.total_timesteps
    if args.device is not None:
        config["device"] = args.device
    if args.wandb:
        config["use_wandb"] = True
    config["output_dir"] = args.output_dir
    config["seed"] = args.seed

    device = torch.device(config.get("device", "cpu"))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    env_fn = parse_env_task(args.env_task)
    env = env_fn()
    obs_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    env.close()
    logger.info(f"env_task={args.env_task}, obs_dim={obs_dim}, action_dim={action_dim}")

    policy = ActorCritic(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dim=config.get("hidden_dim", 256),
        num_layers=config.get("num_layers", 2),
    ).to(device)
    logger.info(f"Policy parameters: {sum(p.numel() for p in policy.parameters()):,}")

    ppo = PPO(
        policy=policy,
        lr=config.get("lr", 3e-4),
        clip_eps=config.get("clip_eps", 0.2),
        num_epochs=config.get("num_epochs", 10),
        batch_size=config.get("batch_size", 64),
        gamma=config.get("gamma", 0.99),
        gae_lambda=config.get("gae_lambda", 0.95),
        entropy_coef=config.get("entropy_coef", 0.01),
        vf_coef=config.get("vf_coef", 0.5),
        max_grad_norm=config.get("max_grad_norm", 0.5),
        normalize_advantages=config.get("normalize_advantages", True),
        device=device,
    )

    if config.get("use_wandb"):
        try:
            import wandb
            wandb.init(
                project="AdaptRL",
                name=f"ppo_{args.env_task.replace(':', '_')}_seed{args.seed}",
                config=config,
            )
        except Exception as e:
            logger.warning(f"W&B init failed: {e}")

    trainer = BaselineTrainer(
        algorithm=ppo,
        env_fn=env_fn,
        config=config,
        seed=args.seed,
    )
    history = trainer.train()

    # Save history and sample efficiency curve
    out_dir = Path(args.output_dir)
    with open(out_dir / "train_history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(out_dir / "sample_efficiency.json", "w") as f:
        json.dump(trainer.sample_efficiency_curve, f, indent=2)
    logger.info(f"Results saved to {out_dir}")


if __name__ == "__main__":
    main()
