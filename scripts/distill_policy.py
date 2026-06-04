#!/usr/bin/env python3
"""
Distill a large MetaPolicy teacher into a smaller StudentPolicy.

Usage:
    python scripts/distill_policy.py \
        --teacher-checkpoint outputs/maml_halfcheetah/best_checkpoint.pt \
        --env halfcheetah \
        --config configs/distillation.yaml \
        --output-dir outputs/student_halfcheetah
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

from adaptrl.models.meta_policy import MetaPolicy
from adaptrl.models.student_policy import StudentPolicy
from adaptrl.algorithms.policy_distillation import PolicyDistillation
from adaptrl.envs.task_distribution import TaskDistribution

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("distill_policy")


def parse_args():
    parser = argparse.ArgumentParser(description="Distill teacher → student policy")
    parser.add_argument(
        "--teacher-checkpoint",
        type=str,
        required=True,
        help="Path to teacher MetaPolicy checkpoint (.pt)",
    )
    parser.add_argument(
        "--env",
        type=str,
        choices=["halfcheetah", "ant"],
        default="halfcheetah",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/distillation.yaml",
    )
    parser.add_argument(
        "--env-config",
        type=str,
        default="configs/environments.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/student",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    parser.add_argument("--wandb", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    with open(args.env_config) as f:
        env_config = yaml.safe_load(f)

    if args.device:
        config["device"] = args.device
    if args.wandb:
        config["use_wandb"] = True
    config["output_dir"] = args.output_dir
    config["seed"] = args.seed

    device = torch.device(config.get("device", "cpu"))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build a sample env to get dims
    task_configs = env_config[args.env]["tasks"]
    task_dist = TaskDistribution(env_id=args.env, task_configs=task_configs, seed=args.seed)
    sample_env = task_dist.sample_task()
    obs_dim = int(np.prod(sample_env.observation_space.shape))
    action_dim = int(np.prod(sample_env.action_space.shape))
    sample_env.close()

    # Load teacher
    logger.info(f"Loading teacher from {args.teacher_checkpoint}")
    checkpoint = torch.load(args.teacher_checkpoint, map_location=device)
    # Support both full checkpoint dict and plain state_dict
    if "algorithm_state" in checkpoint:
        teacher_state = checkpoint["algorithm_state"]["meta_policy"]
    elif "meta_policy" in checkpoint:
        teacher_state = checkpoint["meta_policy"]
    else:
        teacher_state = checkpoint

    teacher = MetaPolicy(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dim=256,
        num_layers=2,
    ).to(device)
    teacher.load_state_dict(teacher_state)
    teacher.eval()
    teacher_params = sum(p.numel() for p in teacher.parameters())
    logger.info(f"Teacher parameters: {teacher_params:,}")

    # Build student
    student_hidden = config.get("student_hidden_dim", 64)
    student_layers = config.get("student_num_layers", 2)
    student = StudentPolicy(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dim=student_hidden,
        num_layers=student_layers,
    ).to(device)
    student_params = student.num_parameters()
    logger.info(
        f"Student parameters: {student_params:,} "
        f"(compression ratio: {teacher_params / student_params:.1f}x)"
    )

    # Distillation
    distiller = PolicyDistillation(
        teacher_policy=teacher,
        student_policy=student,
        temperature=config.get("temperature", 3.0),
        alpha=config.get("alpha", 0.5),
        lr=config.get("distill_lr", 1e-3),
        device=device,
    )

    if config.get("use_wandb"):
        try:
            import wandb
            wandb.init(
                project="AdaptRL",
                name=f"distill_{args.env}_seed{args.seed}",
                config=config,
            )
        except Exception as e:
            logger.warning(f"W&B init failed: {e}")

    distill_env = task_dist.sample_task()
    logger.info("Starting distillation...")
    history = distiller.distill(
        env=distill_env,
        num_steps=config.get("num_distill_steps", 10_000),
        rollout_steps=config.get("rollout_steps", 2_000),
        batch_size=config.get("batch_size", 256),
        buffer_capacity=config.get("buffer_capacity", 100_000),
        log_interval=config.get("log_interval", 500),
    )
    distill_env.close()

    # Save student checkpoint
    student_ckpt = {
        "student_state": student.state_dict(),
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "hidden_dim": student_hidden,
        "num_layers": student_layers,
        "config": config,
    }
    torch.save(student_ckpt, out_dir / "student_checkpoint.pt")

    with open(out_dir / "distillation_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Evaluate compression
    eval_env = task_dist.sample_task()
    eval_results = distiller.evaluate_compression(
        env=eval_env,
        num_episodes=config.get("eval_episodes", 20),
    )
    eval_env.close()

    logger.info("=== Compression Evaluation ===")
    for k, v in eval_results.items():
        logger.info(f"  {k}: {v}")

    with open(out_dir / "compression_eval.json", "w") as f:
        json.dump(eval_results, f, indent=2)

    logger.info(f"Student policy saved to {out_dir}")


if __name__ == "__main__":
    main()
