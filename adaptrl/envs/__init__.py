"""AdaptRL environment wrappers and task distributions."""
from adaptrl.envs.task_distribution import TaskDistribution
from adaptrl.envs.halfcheetah_tasks import (
    HalfCheetahVelocityTask,
    HalfCheetahDirectionTask,
    HalfCheetahCrippleTask,
)
from adaptrl.envs.ant_tasks import AntVelocityTask, AntGoalTask

__all__ = [
    "TaskDistribution",
    "HalfCheetahVelocityTask",
    "HalfCheetahDirectionTask",
    "HalfCheetahCrippleTask",
    "AntVelocityTask",
    "AntGoalTask",
]
