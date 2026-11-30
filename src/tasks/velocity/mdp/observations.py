# Modified by the Tac4Loco contributors from Unitree RL Mjlab.
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor, RayCastSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_DEFAULT_FOOT_CLEARANCE_SENSORS = ("left_foot_clearance", "right_foot_clearance")
_WALK_THRESHOLD = 0.1
_STOP_WINDOW_S = 0.4
_AMP_NAME = "_command_amp"
_STOP_ELAPSED_NAME = "_stop_elapsed"
_AMP_LAST_LEN_NAME = "_amp_last_episode_length"
_PHASE_NAME = "_gait_cycle_phase"
_PHASE_LAST_LEN_NAME = "_gait_phase_last_episode_length"


def command_speed(command: torch.Tensor) -> torch.Tensor:
  return torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])


def command_amp(elapsed: torch.Tensor, stop_window: float = _STOP_WINDOW_S) -> torch.Tensor:
  window = max(float(stop_window), 1e-6)
  u = (elapsed / window).clamp(0.0, 1.0)
  return 0.5 * (1.0 + torch.cos(torch.pi * u))


def _walk_command_mask(
  env: "ManagerBasedRlEnv",
  command_name: str | None,
  threshold: float,
) -> torch.Tensor:
  if command_name is None:
    return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  command = env.command_manager.get_command(command_name)
  if command is None:
    return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  return command_speed(command) > float(threshold)


def _amp_buffers(env: "ManagerBasedRlEnv") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  amp = getattr(env, _AMP_NAME, None)
  elapsed = getattr(env, _STOP_ELAPSED_NAME, None)
  last_len = getattr(env, _AMP_LAST_LEN_NAME, None)
  if amp is None or amp.shape != env.episode_length_buf.shape:
    amp = torch.zeros(env.num_envs, device=env.device)
    elapsed = torch.full(
      (env.num_envs,), float(_STOP_WINDOW_S), device=env.device
    )
    last_len = torch.full_like(env.episode_length_buf, -1)
    setattr(env, _AMP_NAME, amp)
    setattr(env, _STOP_ELAPSED_NAME, elapsed)
    setattr(env, _AMP_LAST_LEN_NAME, last_len)
  assert elapsed is not None and last_len is not None
  return amp, elapsed, last_len


def command_amp_from_env(
  env: "ManagerBasedRlEnv",
  command_name: str | None = "twist",
  threshold: float = _WALK_THRESHOLD,
  stop_window: float = _STOP_WINDOW_S,
) -> torch.Tensor:
  amp, elapsed, last_len = _amp_buffers(env)
  same_step = env.episode_length_buf == last_len
  if bool(same_step.all()):
    return amp

  walk = _walk_command_mask(env, command_name, threshold)
  episode_start = (env.episode_length_buf == 0) & (last_len != 0)
  if bool(episode_start.any()):
    amp[episode_start] = walk[episode_start].to(amp.dtype)
    elapsed[episode_start] = torch.where(
      walk[episode_start],
      torch.zeros_like(elapsed[episode_start]),
      torch.full_like(elapsed[episode_start], float(stop_window)),
    )

  advance = (~episode_start) & (~same_step)
  if bool(advance.any()):
    w = walk[advance]
    e = elapsed[advance]
    stand_amp = command_amp(e, stop_window)
    amp[advance] = torch.where(w, torch.ones_like(e), stand_amp)
    elapsed[advance] = torch.where(w, torch.zeros_like(e), e + env.step_dt)

  last_len.copy_(env.episode_length_buf)
  return amp


def stance_duty(amp: torch.Tensor, walk_threshold: float = 0.56) -> torch.Tensor:
  return 1.0 - (1.0 - float(walk_threshold)) * amp


def foot_clearance(
  env: ManagerBasedRlEnv,
  sensor_names: Sequence[str] = _DEFAULT_FOOT_CLEARANCE_SENSORS,
  miss_value: float | None = None,
) -> torch.Tensor:
  outs: list[torch.Tensor] = []
  for name in sensor_names:
    sensor: RayCastSensor = env.scene[name]
    dist = sensor.data.distances[:, 0]
    fill = sensor.cfg.max_distance if miss_value is None else miss_value
    outs.append(torch.where(dist < 0, torch.full_like(dist, fill), dist))
  return torch.stack(outs, dim=-1)


def foot_height(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.site_pos_w[:, asset_cfg.site_ids, 2]


def foot_air_time(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  current_air_time = sensor_data.current_air_time
  assert current_air_time is not None
  return current_air_time


def foot_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.found is not None
  return (sensor_data.found > 0).float()


def foot_contact_forces(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.force is not None
  forces_flat = sensor_data.force.flatten(start_dim=1)
  return torch.sign(forces_flat) * torch.log1p(torch.abs(forces_flat))


def gait_cycle_phase(
  env: ManagerBasedRlEnv,
  period: float,
  command_name: str | None = "twist",
) -> torch.Tensor:
  if period <= 0.0:
    raise ValueError(f"Gait period must be positive, got {period}.")

  phase = getattr(env, _PHASE_NAME, None)
  last_len = getattr(env, _PHASE_LAST_LEN_NAME, None)
  if phase is None or phase.shape != env.episode_length_buf.shape:
    phase = torch.zeros(env.num_envs, device=env.device)
    last_len = torch.full_like(env.episode_length_buf, -1)
    setattr(env, _PHASE_NAME, phase)
    setattr(env, _PHASE_LAST_LEN_NAME, last_len)
  assert last_len is not None

  same_step = env.episode_length_buf == last_len
  if bool(same_step.all()):
    return phase

  episode_start = (env.episode_length_buf == 0) & (last_len != 0)
  start_ids = episode_start.nonzero(as_tuple=False).flatten()
  if len(start_ids) > 0:
    phase[start_ids] = torch.randint(
      0, 2, (len(start_ids),), device=env.device
    ).to(phase.dtype) * 0.5

  advance = (~episode_start) & (~same_step)
  if bool(advance.any()):
    amp = command_amp_from_env(env, command_name)
    delta = torch.where(
      amp[advance] > 1e-4,
      torch.full_like(amp[advance], env.step_dt / float(period)),
      torch.zeros_like(amp[advance]),
    )
    phase[advance] = torch.remainder(phase[advance] + delta, 1.0)
  last_len.copy_(env.episode_length_buf)
  return phase


def phase(env: ManagerBasedRlEnv, period: float, command_name: str) -> torch.Tensor:
  global_phase = gait_cycle_phase(env, period, command_name)
  amp = command_amp_from_env(env, command_name)
  phase_obs = torch.zeros(env.num_envs, 2, device=env.device)
  phase_obs[:, 0] = amp * torch.sin(global_phase * torch.pi * 2.0)
  phase_obs[:, 1] = amp * torch.cos(global_phase * torch.pi * 2.0)
  return phase_obs
