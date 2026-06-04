#!/usr/bin/env python3
"""
Evaluate a trained AdaptRL or PPO baseline checkpoint.

Usage (meta-RL):
    python scripts/evaluate.py \
        --checkpoint outputs/maml_halfcheetah/best_checkpoint.pt \
        --algorithm maml \
        --env halfcheetah \
        --num-adapt-steps 5 \
        --num-eval-episodes 20

Usage (PPO baseline):
    python scripts/evaluate.py \
        --checkpoint outputs/ppo_baseline/best_checkpoint.pt \
        --algorithm ppo \
        --env-task halfcheetah:velocity:1.0 \
        --num-eval-episodes 20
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
from adaptrl.models.actor_critic import ActorCritic
from adaptrl.envs.task_distribution import TaskDistribution
from adaptrl.evaluation.evaluator import MetaRLEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("evaluate")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate AdaptRL / PPO checkpoint")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint .pt file",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        choices=["maml", "ppo"],
        default="maml",
        help="Algorithm type to evaluate",
    )
    parser.add_argument(
        "--env",
        type=str,
        choices=["halfcheetah", "ant"],
        default="halfcheetah",
        help="Environment (used for task distribution when algorithm=maml)",
    )
    parser.add_argument(
        "--env-task",
        type=str,
        default=None,
        help="Specific task for PPO eval, format: <env>:<type>:<param>",
    )
    parser.add_argument(
        "--env-config",
        type=str,
        default="configs/environments.yaml",
    )
    parser.add_argument(
        "--num-adapt-steps",
        type=int,
        default=5,
        help="Inner-loop adaptation steps (MAML only)",
    )
    parser.add_argument(
        "--num-eval-tasks",
        type=int,
        default=10,
        help="Number of tasks to evaluate (MAML only)",
    )
    parser.add_argument(
        "--num-eval-episodes",
        type=int,
        default=20,
        help="Episodes per task for final performance evaluation",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save evaluation results JSON",
    )
    return parser.parse_args()


def load_maml_checkpoint(path: str, device: torch.device):
    """Load a MetaPolicy from a MetaTrainer checkpoint."""
    ckpt = torch.load(path, map_location=device)
    alg_state = ckpt.get("algorithm_state", ckpt)
    meta_policy_state = alg_state.get("meta_policy", alg_state)
    # We need to know the architecture — infer from state_dict
    keys = list(meta_policy_state.keys())
    # Infer action_dim from actor_mean.weight shape
    actor_mean_key = [k for k in keys if "actor_mean.weight" in k]
    critic_head_key = [k for k in keys if "critic_head.weight" in k]
    if actor_mean_key:
        action_dim = meta_policy_state[actor_mean_key[0]].shape[0]
    else:
        action_dim = meta_policy_state["actor_mean.weight"].shape[0]
    # Infer obs_dim from first linear layer weight
    first_weight_key = sorted([k for k in keys if ".weight" in k])[0]
    obs_dim = meta_policy_state[first_weight_key].shape[1]
    # Infer hidden_dim from actor_mean input
    hidden_dim = meta_policy_state[actor_mean_key[0]].shape[1] if actor_mean_key else 256

    policy = MetaPolicy(obs_dim=obs_dim, action_dim=action_dim, hidden_dim=hidden_dim)
    policy.load_state_dict(meta_policy_state)
    policy.to(device)
    return policy, obs_dim, action_dim


def load_ppo_checkpoint(path: str, device: torch.device):
    """Load an ActorCritic from a BaselineTrainer checkpoint."""
    ckpt = torch.load(path, map_location=device)
    policy_state = ckpt.get("policy_state", ckpt)
    # Infer dims
    actor_mean_key = [k for k in policy_state if "actor_mean.weight" in k][0]
    action_dim = policy_state[actor_mean_key].shape[0]
    hidden_dim = policy_state[actor_mean_key].shape[1]
    first_weight = sorted([k for k in policy_state if ".weight" in k])[0]
    obs_dim = policy_state[first_weight].shape[1]
    policy = ActorCritic(obs_dim=obs_dim, action_dim=action_dim, hidden_dim=hidden_dim)
    policy.load_state_dict(policy_state)
    policy.to(device)
    return policy, obs_dim, action_dim


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    with open(args.env_config) as f:
        env_config = yaml.safe_load(f)

    evaluator = MetaRLEvaluator(
        inner_lr=0.1,
        rollout_steps=200,
        gamma=0.99,
        gae_lambda=0.95,
        device=device,
    )
    results = {}

    if args.algorithm == "maml":
        policy, obs_dim, action_dim = load_maml_checkpoint(args.checkpoint, device)
        logger.info(f"Loaded MetaPolicy: obs_dim={obs_dim}, action_dim={action_dim}")

        task_configs = env_config[args.env]["tasks"]
        task_dist = TaskDistribution(
            env_id=args.env, task_configs=task_configs, seed=args.seed
        )

        logger.info("Evaluating adaptation curve...")
        adapt_results = evaluator.evaluate_adaptation(
            meta_policy=policy,
            task_distribution=task_dist,
            num_tasks=args.num_eval_tasks,
            num_adapt_steps=args.num_adapt_steps,
        )
        results["adaptation_curve"] = adapt_results

        logger.info("=== Adaptation Curve ===")
        for step, mean, std in zip(
            adapt_results["steps"],
            adapt_results["mean_return"],
            adapt_results["std_return"],
        ):
            logger.info(f"  step {step}: {mean:.2f} ± {std:.2f}")

        # Final performance (after full adaptation)
        eval_env = task_dist.sample_task()
        from adaptrl.evaluation.evaluator import _collect_rollout_eval, _adapt_one_step
        import copy
        adapted = copy.deepcopy(policy)
        for _ in range(args.num_adapt_steps):
            buf, _ = _collect_rollout_eval(
                eval_env, adapted, 200, 0.99, 0.95, device
            )
            adapted = _adapt_one_step(adapted, buf, 0.1, 0.2, 0.01, 0.5, device)
        final_perf = evaluator.evaluate_final_performance(
            adapted, eval_env, args.num_eval_episodes
        )
        eval_env.close()
        results["final_performance"] = final_perf
        logger.info(f"Final performance: {final_perf}")

    elif args.algorithm == "ppo":
        policy, obs_dim, action_dim = load_ppo_checkpoint(args.checkpoint, device)
        logger.info(f"Loaded ActorCritic: obs_dim={obs_dim}, action_dim={action_dim}")

        if args.env_task is None:
            # Use first task in task distribution
            task_configs = env_config[args.env]["tasks"]
            task_dist = TaskDistribution(
                env_id=args.env, task_configs=task_configs, seed=args.seed
            )
            eval_env = task_dist.sample_task()
        else:
            # Parse specific task
            from scripts.train_ppo_baseline import parse_env_task  # type: ignore
            env_fn = parse_env_task(args.env_task)
            eval_env = env_fn()

        final_perf = evaluator.evaluate_final_performance(
            policy, eval_env, args.num_eval_episodes
        )
        eval_env.close()
        results["final_performance"] = final_perf
        logger.info(f"PPO final performance: {final_perf}")

    # Save results
    output_path = args.output or (str(Path(args.checkpoint).parent / "eval_results.json"))
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Evaluation results saved to {output_path}")


if __name__ == "__main__":
    main()
