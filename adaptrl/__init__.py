"""
AdaptRL — MAML-based meta-RL with policy distillation for rapid locomotion adaptation.

Key modules:
    adaptrl.algorithms  — PPO, MAML, MetaPPO, PolicyDistillation
    adaptrl.models      — ActorCritic, MetaPolicy, StudentPolicy
    adaptrl.envs        — HalfCheetah/Ant task wrappers, TaskDistribution
    adaptrl.training    — MetaTrainer, BaselineTrainer
    adaptrl.evaluation  — MetaRLEvaluator
    adaptrl.utils       — RolloutBuffer, ReplayBuffer, RunningMeanStd
"""

__version__ = "0.1.0"
__author__ = "AdaptRL Team"
