"""Task distribution for sampling task-conditioned environments."""
import random
import numpy as np
import gymnasium as gym
from typing import List, Dict, Any, Optional

from adaptrl.envs.halfcheetah_tasks import (
    HalfCheetahVelocityTask,
    HalfCheetahDirectionTask,
    HalfCheetahCrippleTask,
)
from adaptrl.envs.ant_tasks import AntVelocityTask, AntGoalTask


# Registry maps (env_id, task_type) → constructor with default kwarg templates
_TASK_REGISTRY = {
    ("halfcheetah", "velocity"): lambda cfg: HalfCheetahVelocityTask(
        target_velocity=cfg.get("target_velocity", 1.0),
        ctrl_cost_coef=cfg.get("ctrl_cost_coef", 0.1),
    ),
    ("halfcheetah", "direction"): lambda cfg: HalfCheetahDirectionTask(
        direction=cfg.get("direction", random.choice([1, -1])),
        ctrl_cost_coef=cfg.get("ctrl_cost_coef", 0.1),
    ),
    ("halfcheetah", "cripple"): lambda cfg: HalfCheetahCrippleTask(
        cripple_joint=cfg.get("cripple_joint", random.randint(0, 5)),
        target_velocity=cfg.get("target_velocity", 1.0),
    ),
    ("ant", "velocity"): lambda cfg: AntVelocityTask(
        target_velocity=cfg.get("target_velocity", 1.0),
        ctrl_cost_coef=cfg.get("ctrl_cost_coef", 0.5),
    ),
    ("ant", "goal"): lambda cfg: AntGoalTask(
        goal_radius=cfg.get("goal_radius", 5.0),
        randomize_goal=cfg.get("randomize_goal", True),
    ),
}


class TaskDistribution:
    """
    Samples task-specific environments from a configured distribution.

    Each task is an environment instance with modified reward semantics
    (e.g., different target velocity, direction, or goal).  The task
    distribution is specified via a list of task config dicts that
    describe what kinds of tasks to draw from.

    Args:
        env_id: Base environment identifier, either ``"halfcheetah"`` or
                ``"ant"``.
        task_configs: List of dicts.  Each dict must contain ``"type"``
                      (e.g., ``"velocity"``) and any task-specific
                      parameters.  If a parameter is absent, a random
                      value is sampled inside the constructor lambda.
                      Examples::

                        [{"type": "velocity", "target_velocity": 1.0},
                         {"type": "velocity", "target_velocity": 2.0},
                         {"type": "direction"}]
    """

    def __init__(
        self,
        env_id: str,
        task_configs: List[Dict[str, Any]],
        seed: Optional[int] = None,
    ):
        assert env_id in ("halfcheetah", "ant"), (
            f"Unknown env_id '{env_id}'. Must be 'halfcheetah' or 'ant'."
        )
        self.env_id = env_id
        self.task_configs = task_configs
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # Validate that all task types are registered
        for cfg in task_configs:
            key = (env_id, cfg["type"])
            assert key in _TASK_REGISTRY, (
                f"Unknown task type '{cfg['type']}' for env '{env_id}'."
            )

    def sample_tasks(self, num_tasks: int) -> List[gym.Env]:
        """
        Sample ``num_tasks`` task environments (with replacement).

        Returns:
            List of gym.Env instances, each wrapping the base environment
            with task-specific reward shaping.
        """
        configs = random.choices(self.task_configs, k=num_tasks)
        return [self._make_env(cfg) for cfg in configs]

    def sample_task(self) -> gym.Env:
        """Sample a single task environment."""
        cfg = random.choice(self.task_configs)
        return self._make_env(cfg)

    def _make_env(self, cfg: Dict[str, Any]) -> gym.Env:
        """Instantiate a task-conditioned environment from a config dict."""
        key = (self.env_id, cfg["type"])
        constructor = _TASK_REGISTRY[key]
        return constructor(cfg)

    def get_task_description(self, task: gym.Env) -> str:
        """
        Return a human-readable string describing the task.

        Works for any task wrapper that exposes a ``task_config`` property.
        """
        if hasattr(task, "task_config"):
            cfg = task.task_config
            env_name = self.env_id.capitalize()
            task_type = cfg.get("type", "unknown")
            if task_type == "velocity":
                return (
                    f"{env_name} Velocity Task — "
                    f"target={cfg.get('target_velocity', '?'):.2f} m/s"
                )
            elif task_type == "direction":
                direction_str = "forward" if cfg.get("direction", 1) > 0 else "backward"
                return f"{env_name} Direction Task — run {direction_str}"
            elif task_type == "cripple":
                joint = cfg.get("joint_name", cfg.get("cripple_joint", "?"))
                return f"{env_name} Cripple Task — joint '{joint}' disabled"
            elif task_type == "goal":
                pos = cfg.get("goal_position", [0, 0])
                return f"{env_name} Goal Task — goal @ ({pos[0]:.2f}, {pos[1]:.2f})"
            else:
                return f"{env_name} Task — {cfg}"
        return f"Unknown task: {type(task).__name__}"

    @property
    def num_task_types(self) -> int:
        """Number of distinct task configurations in this distribution."""
        return len(self.task_configs)
