# Modified by the Tac4Loco contributors from Unitree RL Mjlab.
from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl.runner import PressureRunner

from .env_cfgs import (
  unitree_g1_mixed_env_cfg,
)
from .rl_cfg import unitree_g1_ppo_runner_cfg

_STAGES = ("stage1", "stage2", "stage3")
for _stage in _STAGES:
  _sid = _stage.capitalize()
  for _mode, _suffix in (("quantized", ""), ("continuous", "-Continuous")):
    register_mjlab_task(
      task_id=f"Unitree-G1-Mixed-{_sid}{_suffix}",
      env_cfg=unitree_g1_mixed_env_cfg(stage=_stage, pressure_mode=_mode),
      play_env_cfg=unitree_g1_mixed_env_cfg(stage=_stage, play=True, pressure_mode=_mode),
      rl_cfg=unitree_g1_ppo_runner_cfg(),
      runner_cls=PressureRunner,
    )
