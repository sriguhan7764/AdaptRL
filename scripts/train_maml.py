#!/usr/bin/env python3
"""
Train AdaptRL MetaPPO (MAML + PPO inner loop) on locomotion tasks.

Usage:
    python scripts/train_maml.py --env halfcheetah --config configs/maml.yaml \
        --seed 42 --output-dir outputs/maml_halfcheetah --num-tasks 20

The script:
  1. Loads the YAML config (overridden by CLI flags).
  2. Builds the MetaPolicy and MetaPPO algorithm.
  3. Constructs the TaskDistribution from environments.yaml.
  4. Runs MetaTrainer.train() for the configured number of meta-iterations.
  5. Saves final checkpoint and training history.
"""
import argparse
import logging
import os
import sys
from pathlib import Path

import yaml
import torch
import numpy as np

# Ensure the project root is on PYTHONPATH when run directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptrl.models.meta_policy import MetaPolicy
from adaptrl.algorithms.meta_ppo import MetaPPO
from adaptrl.envs.task_distribution import TaskDistribution
from adaptrl.training.meta_trainer import MetaTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("train_maml")


def parse_args():
    parser = argparse.ArgumentParser(description="Train AdaptRL MetaPPO")
    parser.add_argument(
        "--env",
        type=str,
        choices=["halfcheetah", "ant"],
        default="halfcheetah",
        help="Base environment (default: halfcheetah)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/maml.yaml",
        help="Path to MAML YAML config",
    )
    parser.add_argument(
        "--env-config",
        type=str,
        default="configs/environments.yaml",
        help="Path to environment/task config YAML",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/maml",
        help="Directory for checkpoints and logs",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging",
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=None,
        help="Override meta_batch_size from config",
    )
    parser.add_argument(
        "--meta-iterations",
        type=int,
        default=None,
        help="Override num_meta_iterations from config",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda"],
        help="Override device from config",
    )
    parser.add_argument(
        "--first-order",
        action="store_true",
        help="Use first-order MAML approximation",
    )
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_task_distribution(env_id: str, env_config: dict, seed: int) -> TaskDistribution:
    tasks = env_config[env_id]["tasks"]
    return TaskDistribution(env_id=env_id, task_configs=tasks, seed=seed)


def main():
    args = parse_args()

    # Load configs
    config = load_config(args.config)
    env_config = load_config(args.env_config)

    # CLI overrides
    if args.num_tasks is not None:
        config["meta_batch_size"] = args.num_tasks
    if args.meta_iterations is not None:
        config["num_meta_iterations"] = args.meta_iterations
    if args.device is not None:
        config["device"] = args.device
    if args.wandb:
        config["use_wandb"] = True
    if args.first_order:
        config["first_order"] = True
    config["output_dir"] = args.output_dir
    config["seed"] = args.seed

    device = torch.device(config.get("device", "cpu"))
    logger.info(f"Config: {config}")
    logger.info(f"Device: {device}")

    # Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Build task distribution to infer obs/action dims
    task_dist = build_task_distribution(args.env, env_config, args.seed)
    sample_env = task_dist.sample_task()
    obs_dim = int(np.prod(sample_env.observation_space.shape))
    action_dim = int(np.prod(sample_env.action_space.shape))
    sample_env.close()
    logger.info(f"obs_dim={obs_dim}, action_dim={action_dim}")

    # Build meta-policy
    meta_policy = MetaPolicy(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dim=config.get("hidden_dim", 256),
        num_layers=config.get("num_layers", 2),
    ).to(device)
    logger.info(
        f"MetaPolicy parameters: "
        f"{sum(p.numel() for p in meta_policy.parameters()):,}"
    )

    # Build algorithm
    ppo_config = {
        "clip_eps": config.get("clip_eps", 0.2),
        "entropy_coef": config.get("entropy_coef", 0.01),
        "vf_coef": config.get("vf_coef", 0.5),
        "gamma": config.get("gamma", 0.99),
        "gae_lambda": config.get("gae_lambda", 0.95),
    }
    algorithm = MetaPPO(
        meta_policy=meta_policy,
        meta_lr=config.get("meta_lr", 1e-3),
        inner_lr=config.get("inner_lr", 0.1),
        num_inner_steps=config.get("num_inner_steps", 5),
        ppo_config=ppo_config,
        first_order=config.get("first_order", False),
        max_grad_norm=config.get("max_grad_norm", 0.5),
    )

    # Optional W&B
    if config.get("use_wandb"):
        try:
            import wandb
            wandb.init(
                project="AdaptRL",
                name=f"maml_{args.env}_seed{args.seed}",
                config=config,
            )
        except Exception as e:
            logger.warning(f"W&B init failed: {e}")

    # Train
    trainer = MetaTrainer(
        algorithm=algorithm,
        task_distribution=task_dist,
        config=config,
        seed=args.seed,
    )
    history = trainer.train()

    # Save training history
    import json
    history_path = Path(args.output_dir) / "train_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"Training history saved to {history_path}")


if __name__ == "__main__":
    main()
