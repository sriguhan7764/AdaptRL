#!/usr/bin/env python3
"""
Generate paper-quality figures for AdaptRL results.

Produces:
  1. Adaptation curves: return vs. gradient steps (MAML vs PPO)
  2. Sample efficiency comparison: return vs. timesteps
  3. Final performance bar chart with error bars

Usage:
    python scripts/plot_results.py \
        --maml-dir outputs/maml_halfcheetah \
        --ppo-dir outputs/ppo_halfcheetah_vel1 \
        --output-dir figures \
        --env halfcheetah
"""
import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("plot_results")


def parse_args():
    parser = argparse.ArgumentParser(description="Plot AdaptRL evaluation figures")
    parser.add_argument(
        "--maml-dir",
        type=str,
        default=None,
        help="Directory with MAML outputs (train_history.json, eval_results.json)",
    )
    parser.add_argument(
        "--ppo-dir",
        type=str,
        default=None,
        help="Directory with PPO baseline outputs",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="figures",
        help="Output directory for figures",
    )
    parser.add_argument(
        "--env",
        type=str,
        default="halfcheetah",
        choices=["halfcheetah", "ant"],
    )
    parser.add_argument(
        "--threshold-return",
        type=float,
        default=None,
        help="Return threshold for sample efficiency comparison",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Figure DPI for saved images",
    )
    return parser.parse_args()


def _load_json(path: str) -> Optional[Dict]:
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        logger.warning(f"File not found: {path}")
        return None


def plot_adaptation_curve(
    eval_results: Dict,
    output_path: str,
    env_name: str,
    dpi: int = 150,
) -> None:
    """Plot return vs. inner-loop gradient steps."""
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "serif",
        "font.size": 13,
        "axes.labelsize": 14,
        "axes.titlesize": 15,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    })

    adapt_curve = eval_results.get("adaptation_curve", {})
    steps = adapt_curve.get("steps", [])
    means = adapt_curve.get("mean_return", [])
    stds = adapt_curve.get("std_return", [])

    if not steps:
        logger.warning("No adaptation curve data found.")
        return

    steps_arr = np.array(steps)
    means_arr = np.array(means)
    stds_arr = np.array(stds)

    fig, ax = plt.subplots(figsize=(7, 5))
    color = "#2196F3"
    ax.plot(steps_arr, means_arr, marker="o", color=color, linewidth=2.0, label="AdaptRL (MetaPPO)")
    ax.fill_between(
        steps_arr,
        means_arr - stds_arr,
        means_arr + stds_arr,
        alpha=0.25,
        color=color,
    )
    ax.set_xlabel("Inner-loop gradient steps")
    ax.set_ylabel("Episode Return")
    ax.set_title(f"Few-shot Adaptation Curve — {env_name.capitalize()}")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_xticks(steps_arr)
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved adaptation curve: {output_path}")


def plot_sample_efficiency(
    maml_history: Optional[List[Dict]],
    ppo_history: Optional[List[Dict]],
    output_path: str,
    env_name: str,
    threshold_return: Optional[float] = None,
    dpi: int = 150,
) -> None:
    """Plot episode return vs. total environment timesteps for both methods."""
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "serif",
        "font.size": 13,
        "axes.labelsize": 14,
        "axes.titlesize": 15,
        "legend.fontsize": 12,
    })

    fig, ax = plt.subplots(figsize=(8, 5))

    def _smooth(values, window=5):
        if len(values) < window:
            return values
        return np.convolve(values, np.ones(window) / window, mode="valid")

    if maml_history is not None:
        steps = [d.get("timestep", d.get("iteration", i) * 200 * 20)
                 for i, d in enumerate(maml_history)]
        returns = [d.get("pre_adapt_return", d.get("train_return_mean", 0))
                   for d in maml_history]
        steps_arr = np.array(steps[: len(_smooth(returns))])
        returns_smooth = _smooth(returns)
        ax.plot(
            steps_arr, returns_smooth,
            color="#2196F3", linewidth=2.0, label="AdaptRL (MetaPPO)",
        )

    if ppo_history is not None:
        # Use sample_efficiency.json if available, else train_history
        steps = [d.get("timestep", i) for i, d in enumerate(ppo_history)]
        returns = [d.get("eval_return_mean", d.get("train_return_mean", 0))
                   for d in ppo_history]
        steps_arr = np.array(steps[: len(_smooth(returns))])
        returns_smooth = _smooth(returns)
        ax.plot(
            steps_arr, returns_smooth,
            color="#F44336", linewidth=2.0, linestyle="--", label="PPO Baseline",
        )

    if threshold_return is not None:
        ax.axhline(
            threshold_return,
            color="gray",
            linestyle=":",
            linewidth=1.5,
            label=f"Threshold ({threshold_return:.0f})",
        )

    ax.set_xlabel("Environment timesteps")
    ax.set_ylabel("Episode Return")
    ax.set_title(f"Sample Efficiency — {env_name.capitalize()}")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved sample efficiency figure: {output_path}")


def plot_final_performance_bar(
    results: Dict[str, Dict],
    output_path: str,
    env_name: str,
    dpi: int = 150,
) -> None:
    """
    Bar chart comparing final performance across methods.

    Args:
        results: Dict mapping method name → eval result dict with
                 'mean_return' and 'std_return' keys.
    """
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "serif",
        "font.size": 13,
        "axes.labelsize": 14,
        "axes.titlesize": 15,
    })

    methods = list(results.keys())
    means = [results[m].get("mean_return", 0) for m in methods]
    stds = [results[m].get("std_return", 0) for m in methods]
    colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800"][: len(methods)]

    fig, ax = plt.subplots(figsize=(6, 5))
    x = np.arange(len(methods))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, alpha=0.85, width=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15, ha="right")
    ax.set_ylabel("Final Episode Return")
    ax.set_title(f"Final Performance — {env_name.capitalize()}")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved final performance bar chart: {output_path}")


def main():
    args = parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    maml_eval = None
    maml_history = None
    ppo_history = None
    ppo_se = None

    if args.maml_dir:
        maml_eval = _load_json(f"{args.maml_dir}/eval_results.json")
        maml_history = _load_json(f"{args.maml_dir}/train_history.json")

    if args.ppo_dir:
        ppo_history = _load_json(f"{args.ppo_dir}/sample_efficiency.json")
        if ppo_history is None:
            ppo_history = _load_json(f"{args.ppo_dir}/train_history.json")

    # 1. Adaptation curve
    if maml_eval and "adaptation_curve" in maml_eval:
        plot_adaptation_curve(
            maml_eval,
            str(out_dir / "adaptation_curve.pdf"),
            args.env,
            dpi=args.dpi,
        )

    # 2. Sample efficiency
    if maml_history or ppo_history:
        plot_sample_efficiency(
            maml_history,
            ppo_history,
            str(out_dir / "sample_efficiency.pdf"),
            args.env,
            threshold_return=args.threshold_return,
            dpi=args.dpi,
        )

    # 3. Final performance bar chart
    bar_data = {}
    if maml_eval and "final_performance" in maml_eval:
        bar_data["AdaptRL"] = maml_eval["final_performance"]

    # Load PPO final perf if available
    if args.ppo_dir:
        ppo_eval = _load_json(f"{args.ppo_dir}/eval_results.json")
        if ppo_eval and "final_performance" in ppo_eval:
            bar_data["PPO"] = ppo_eval["final_performance"]

    if bar_data:
        plot_final_performance_bar(
            bar_data,
            str(out_dir / "final_performance.pdf"),
            args.env,
            dpi=args.dpi,
        )

    logger.info(f"All figures saved to {out_dir}")


if __name__ == "__main__":
    main()
