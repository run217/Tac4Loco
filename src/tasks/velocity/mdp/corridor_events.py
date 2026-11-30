from __future__ import annotations

import math

import torch

from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.events import reset_root_state_uniform
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul, sample_uniform
from src.terrains.perceptive_cfg import (
  ELEVATED_KINDS,
  ENTRANCE_SPAWN_KINDS,
  TRENCH_KINDS,
  column_terrain_names,
)

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

FLAT_PELVIS_SPAWN_RAY_DIST = 0.7166
_DEFAULT_PELVIS_RAY = "pelvis_spawn_ray"


def _refresh_kinematics_and_rays(env: ManagerBasedRlEnv) -> None:
  env.scene.write_data_to_sim()
  env.sim.forward()
  env.sim.sense()
  env.scene.update(dt=0.0)


def _pelvis_ray_distance(
  env: ManagerBasedRlEnv, sensor_name: str = _DEFAULT_PELVIS_RAY
) -> torch.Tensor:
  return env.scene[sensor_name].data.distances[:, 0]


def _column_kind_masks(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
  terrain = env.scene.terrain
  gen = terrain.cfg.terrain_generator
  assert gen is not None
  props = {name: st.proportion for name, st in gen.sub_terrains.items()}
  names = column_terrain_names(props, gen.num_cols)
  is_entrance_col = torch.tensor(
    [n in ENTRANCE_SPAWN_KINDS for n in names],
    dtype=torch.bool,
    device=env.device,
  )
  is_elevated_col = torch.tensor(
    [n in ELEVATED_KINDS for n in names],
    dtype=torch.bool,
    device=env.device,
  )
  cols = terrain.terrain_types[env_ids]
  return is_entrance_col[cols], is_elevated_col[cols], names


def _elevated_terrain_env_ids(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor
) -> torch.Tensor:
  terrain = env.scene.terrain
  gen = terrain.cfg.terrain_generator
  if gen is None:
    return env_ids[:0]
  _, elevated_mask, _ = _column_kind_masks(env, env_ids)
  return env_ids[elevated_mask]


def _lift_elevated_with_pelvis_ray(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  asset_cfg: SceneEntityCfg,
  *,
  sensor_name: str,
  target_dist: float,
  miss_lift_step: float,
  max_iters: int,
) -> None:
  if len(env_ids) == 0:
    return
  try:
    _ = env.scene[sensor_name]
  except KeyError:
    print(f"[WARN] spawn lift skipped: missing sensor '{sensor_name}'")
    return
  asset: Entity = env.scene[asset_cfg.name]
  z0 = asset.data.root_link_pose_w[env_ids, 2].clone()
  z_cap = z0 + float(miss_lift_step) * float(max_iters)
  id_to_slot = {int(i): k for k, i in enumerate(env_ids.tolist())}
  remaining = env_ids

  for _ in range(max_iters):
    _refresh_kinematics_and_rays(env)
    dist = _pelvis_ray_distance(env, sensor_name)[remaining]
    need = (dist < 0) | (dist < float(target_dist) - 1e-4)
    if not bool(need.any()):
      break
    lift_ids = remaining[need]
    d = dist[need]
    delta = torch.where(
      d < 0,
      d.new_full((), float(miss_lift_step)),
      torch.clamp(float(target_dist) - d, min=0.0, max=float(miss_lift_step)),
    )
    pose = asset.data.root_link_pose_w[lift_ids].clone()
    slots = torch.tensor(
      [id_to_slot[int(i)] for i in lift_ids.tolist()],
      device=env.device,
      dtype=torch.long,
    )
    pose[:, 2] = torch.minimum(pose[:, 2] + delta, z_cap[slots])
    asset.write_root_link_pose_to_sim(pose, env_ids=lift_ids)
    remaining = lift_ids

  _refresh_kinematics_and_rays(env)


def lift_free_terrain_spawn_z(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  pelvis_ray_sensor: str = _DEFAULT_PELVIS_RAY,
  target_pelvis_ray_dist: float = FLAT_PELVIS_SPAWN_RAY_DIST,
  miss_lift_step: float = 0.10,
  max_iters: int = 50,
) -> None:
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  elev_ids = _elevated_terrain_env_ids(env, env_ids)
  _lift_elevated_with_pelvis_ray(
    env,
    elev_ids,
    asset_cfg,
    sensor_name=pelvis_ray_sensor,
    target_dist=target_pelvis_ray_dist,
    miss_lift_step=miss_lift_step,
    max_iters=max_iters,
  )


def _elevated_spawn_offset_table(
  env: ManagerBasedRlEnv, names: list[str]
) -> torch.Tensor:
  gen = env.scene.terrain.cfg.terrain_generator
  assert gen is not None
  table = torch.zeros((len(names), 3, 3), device=env.device, dtype=torch.float32)
  for c, name in enumerate(names):
    if name not in ELEVATED_KINDS:
      continue
    sub = gen.sub_terrains.get(name)
    if sub is None or not hasattr(sub, "elevated_spawn_offsets"):
      continue
    sub.size = gen.size
    extras = list(sub.elevated_spawn_offsets())[:2]
    for k, off in enumerate(extras):
      table[c, k + 1] = torch.tensor(off, device=env.device, dtype=torch.float32)
  return table


def _reset_elevated_root_state(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  pose_range: dict[str, tuple[float, float]],
  velocity_range: dict[str, tuple[float, float]] | None,
  asset_cfg: SceneEntityCfg,
  names: list[str],
) -> None:
  if len(env_ids) == 0:
    return
  asset: Entity = env.scene[asset_cfg.name]
  default_root_state = asset.data.default_root_state
  assert default_root_state is not None
  root_states = default_root_state[env_ids].clone()

  terrain = env.scene.terrain
  cols = terrain.terrain_types[env_ids]
  offsets = _elevated_spawn_offset_table(env, names)
  choice = torch.randint(0, 3, (len(env_ids),), device=env.device)
  spawn_off = offsets[cols, choice]

  range_list = [
    pose_range.get(key, (0.0, 0.0))
    for key in ["x", "y", "z", "roll", "pitch", "yaw"]
  ]
  ranges = torch.tensor(range_list, device=env.device)
  pose_samples = sample_uniform(
    ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=env.device
  )

  try:
    command_term = env.command_manager.get_term("twist")
  except KeyError:
    command_term = None
  begin_fn = getattr(command_term, "begin_elevated_episode", None)
  if callable(begin_fn):
    begin_fn(env_ids)
  configure_fn = getattr(command_term, "configure_elevated_spawn_command", None)
  if callable(configure_fn):
    assisted_yaw = configure_fn(env_ids, choice)
    use_yaw = torch.isfinite(assisted_yaw)
    pose_samples[use_yaw, 5] = assisted_yaw[use_yaw]
  else:
    assisted_mask_fn = getattr(command_term, "assisted_mask", None)
    if callable(assisted_mask_fn):
      assisted = assisted_mask_fn(env_ids)
      pose_samples[assisted, 5] = math.pi / 2

  positions = root_states[:, 0:3] + env.scene.env_origins[env_ids] + spawn_off
  positions[:, 0:3] = positions[:, 0:3] + pose_samples[:, 0:3]
  orientations_delta = quat_from_euler_xyz(
    pose_samples[:, 3], pose_samples[:, 4], pose_samples[:, 5]
  )
  orientations = quat_mul(root_states[:, 3:7], orientations_delta)

  if velocity_range is None:
    velocity_range = {}
  vel_range_list = [
    velocity_range.get(key, (0.0, 0.0))
    for key in ["x", "y", "z", "roll", "pitch", "yaw"]
  ]
  vel_ranges = torch.tensor(vel_range_list, device=env.device)
  vel_samples = sample_uniform(
    vel_ranges[:, 0], vel_ranges[:, 1], (len(env_ids), 6), device=env.device
  )
  velocities = root_states[:, 7:13] + vel_samples

  asset.write_root_link_pose_to_sim(
    torch.cat([positions, orientations], dim=-1), env_ids=env_ids
  )
  asset.write_root_link_velocity_to_sim(velocities, env_ids=env_ids)


def _trench_end_spawn_offset_table(
  env: ManagerBasedRlEnv, names: list[str]
) -> torch.Tensor:
  gen = env.scene.terrain.cfg.terrain_generator
  assert gen is not None
  table = torch.zeros((len(names), 2, 3), device=env.device, dtype=torch.float32)
  for c, name in enumerate(names):
    if name not in TRENCH_KINDS:
      continue
    sub = gen.sub_terrains.get(name)
    if sub is None or not hasattr(sub, "end_spawn_offsets"):
      continue
    sub.size = gen.size
    start_off, end_off = sub.end_spawn_offsets()
    table[c, 0] = torch.tensor(start_off, device=env.device, dtype=torch.float32)
    table[c, 1] = torch.tensor(end_off, device=env.device, dtype=torch.float32)
  return table


def _reset_trench_root_state(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  velocity_range: dict[str, tuple[float, float]] | None,
  asset_cfg: SceneEntityCfg,
  names: list[str],
) -> None:
  if len(env_ids) == 0:
    return
  asset: Entity = env.scene[asset_cfg.name]
  default_root_state = asset.data.default_root_state
  assert default_root_state is not None
  root_states = default_root_state[env_ids].clone()

  terrain = env.scene.terrain
  cols = terrain.terrain_types[env_ids]
  offsets = _trench_end_spawn_offset_table(env, names)

  n = len(env_ids)
  end_sign = torch.where(
    torch.rand(n, device=env.device) < 0.5,
    torch.ones(n, device=env.device),
    -torch.ones(n, device=env.device),
  )
  face_sign = torch.where(
    torch.rand(n, device=env.device) < 0.5,
    torch.ones(n, device=env.device),
    -torch.ones(n, device=env.device),
  )
  end_idx = (end_sign < 0).long()
  spawn_off = offsets[cols, end_idx]

  try:
    command_term = env.command_manager.get_term("twist")
  except KeyError:
    command_term = None
  configure_fn = getattr(command_term, "configure_trench_spawn_command", None)
  if callable(configure_fn):
    yaw = configure_fn(env_ids, end_sign, face_sign)
  else:
    yaw = face_sign * (math.pi / 2)

  positions = root_states[:, 0:3] + env.scene.env_origins[env_ids] + spawn_off
  zeros = torch.zeros_like(yaw)
  orientations = quat_from_euler_xyz(zeros, zeros, yaw)

  if velocity_range is None:
    velocity_range = {}
  vel_range_list = [
    velocity_range.get(key, (0.0, 0.0))
    for key in ["x", "y", "z", "roll", "pitch", "yaw"]
  ]
  vel_ranges = torch.tensor(vel_range_list, device=env.device)
  vel_samples = sample_uniform(
    vel_ranges[:, 0], vel_ranges[:, 1], (n, 6), device=env.device
  )
  velocities = root_states[:, 7:13] + vel_samples

  asset.write_root_link_pose_to_sim(
    torch.cat([positions, orientations], dim=-1), env_ids=env_ids
  )
  asset.write_root_link_velocity_to_sim(velocities, env_ids=env_ids)


def reset_root_state_perceptive(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  pose_range: dict[str, tuple[float, float]],
  velocity_range: dict[str, tuple[float, float]] | None = None,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)

  terrain = env.scene.terrain
  gen = terrain.cfg.terrain_generator
  if gen is None:
    reset_root_state_uniform(
      env, env_ids, pose_range, velocity_range=velocity_range, asset_cfg=asset_cfg
    )
    return

  entrance_mask, elevated_mask, names = _column_kind_masks(env, env_ids)
  free_mask = ~entrance_mask
  elevated_ids = env_ids[free_mask & elevated_mask]
  other_free_ids = env_ids[free_mask & ~elevated_mask]
  trench_ids = env_ids[entrance_mask]

  if len(other_free_ids) > 0:
    reset_root_state_uniform(
      env,
      other_free_ids,
      pose_range,
      velocity_range=velocity_range,
      asset_cfg=asset_cfg,
    )

  if len(elevated_ids) > 0:
    _reset_elevated_root_state(
      env,
      elevated_ids,
      pose_range,
      velocity_range,
      asset_cfg,
      names,
    )

  if len(trench_ids) > 0:
    _reset_trench_root_state(
      env,
      trench_ids,
      velocity_range,
      asset_cfg,
      names,
    )
