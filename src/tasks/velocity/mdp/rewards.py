# Modified by the Tac4Loco contributors from Unitree RL Mjlab.
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.lab_api.string import (
  resolve_matching_names_values,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def track_linear_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_lin_vel_b
  xy_error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
  return torch.exp(-xy_error / std**2)


def track_angular_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_ang_vel_b
  z_error = torch.square(command[:, 2] - actual[:, 2])
  xy_error = torch.sum(torch.square(actual[:, :2]), dim=1)
  ang_vel_error = z_error + (0.05 * xy_error)
  return torch.exp(-ang_vel_error / std**2)


def body_orientation_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  if asset_cfg.body_ids:
    body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]
    body_quat_w = body_quat_w.squeeze(1)
    gravity_w = asset.data.gravity_vec_w
    projected_gravity_b = quat_apply_inverse(body_quat_w, gravity_w)
    xy_squared = torch.sum(torch.square(projected_gravity_b[:, :2]), dim=1)
  else:
    xy_squared = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
  return xy_squared


def self_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    force_mag = torch.norm(data.force_history, dim=-1)
    hit = (force_mag > force_threshold).any(dim=1)
    return hit.sum(dim=-1).float()
  assert data.found is not None
  return data.found.squeeze(-1)


def body_angular_velocity_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  ang_vel = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :]
  ang_vel = ang_vel.squeeze(1)
  ang_vel_xy = ang_vel[:, :2]
  return torch.sum(torch.square(ang_vel_xy), dim=1)


def angular_momentum_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  angmom_sensor: BuiltinSensor = env.scene[sensor_name]
  angmom = angmom_sensor.data
  angmom_magnitude_sq = torch.sum(torch.square(angmom), dim=-1)
  angmom_magnitude = torch.sqrt(angmom_magnitude_sq)
  env.extras["log"]["Metrics/angular_momentum_mean"] = torch.mean(angmom_magnitude)
  return angmom_magnitude_sq


def feet_swing_trajectory(
  env: ManagerBasedRlEnv,
  swing_height: float,
  period: float,
  offset: list[float] | tuple[float, ...] = (0.0, 0.5),
  stance_threshold: float = 0.56,
  command_name: str = "twist",
  sensor_names: tuple[str, ...] = ("left_foot_clearance", "right_foot_clearance"),
) -> torch.Tensor:
  from src.tasks.velocity.mdp.observations import (
    command_amp_from_env,
    foot_clearance,
    gait_cycle_phase,
    stance_duty,
  )

  global_phase = gait_cycle_phase(env, period, command_name).unsqueeze(1)
  offsets = torch.as_tensor(offset, device=env.device, dtype=global_phase.dtype).view(
    1, -1
  )
  leg_phase = (global_phase + offsets) % 1.0
  amp = command_amp_from_env(env, command_name)
  tau = stance_duty(amp, stance_threshold).unsqueeze(1)
  in_swing = (leg_phase >= tau).float()
  progress = ((leg_phase - tau) / (1.0 - tau).clamp_min(1e-3)).clamp(0.0, 1.0)
  target = amp.unsqueeze(1) * float(swing_height) * torch.sin(torch.pi * progress)
  clearance = foot_clearance(env, sensor_names, miss_value=0.0)
  n = min(clearance.shape[1], target.shape[1])
  err = torch.abs(clearance[:, :n] - target[:, :n]) * in_swing[:, :n]
  log = env.extras.setdefault("log", {})
  swing_count = in_swing[:, :n].sum().clamp_min(1.0)
  log["Metrics/swing_clearance_err"] = err.sum() / swing_count
  return err.sum(dim=1)


def support_normal_alignment(
  env: ManagerBasedRlEnv,
  left_pressure_sensor: str = "left_foot_pressure_contact",
  right_pressure_sensor: str = "right_foot_pressure_contact",
  contact_sensor_name: str = "feet_ground_contact",
  command_name: str = "twist",
  command_threshold: float = 0.1,
  period: float = 0.6,
  offset: list[float] | tuple[float, ...] = (0.0, 0.5),
  stance_threshold: float = 0.56,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  from mjlab.utils.lab_api.math import quat_apply
  from src.tasks.velocity.mdp.observations import (
    command_amp_from_env,
    gait_cycle_phase,
    stance_duty,
  )

  del command_threshold
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[contact_sensor_name]
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()

  global_phase = gait_cycle_phase(env, period, command_name).unsqueeze(1)
  offsets = torch.as_tensor(offset, device=env.device, dtype=global_phase.dtype).view(
    1, -1
  )
  leg_phase = (global_phase + offsets) % 1.0
  amp = command_amp_from_env(env, command_name)
  tau = stance_duty(amp, stance_threshold).unsqueeze(1)
  is_swing = (leg_phase >= tau).float()
  is_support = (1.0 - is_swing) * in_contact

  site_quat = asset.data.site_quat_w[:, asset_cfg.site_ids]
  b, n, _ = site_quat.shape
  up = torch.zeros(b, n, 3, device=env.device, dtype=site_quat.dtype)
  up[..., 2] = 1.0
  foot_normals = quat_apply(site_quat.reshape(b * n, 4), up.reshape(b * n, 3)).view(
    b, n, 3
  )
  foot_normals = foot_normals / foot_normals.norm(dim=-1, keepdim=True).clamp_min(1e-6)

  def _support_normal(sensor_name: str) -> torch.Tensor:
    sensor = env.scene[sensor_name]
    force = sensor.data.force
    normal = sensor.data.normal
    if force is None or normal is None:
      out = torch.zeros(env.num_envs, 3, device=env.device)
      out[:, 2] = 1.0
      return out
    fn = force[..., 0].clamp_min(0.0)
    nrm = torch.where(normal[..., 2:3] < 0.0, -normal, normal)
    weighted = (nrm * fn.unsqueeze(-1)).sum(dim=1)
    w = fn.sum(dim=-1, keepdim=True)
    default = torch.zeros_like(weighted)
    default[:, 2] = 1.0
    unit = weighted / weighted.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.where(w > 1e-6, unit, default)

  support = torch.stack(
    [_support_normal(left_pressure_sensor), _support_normal(right_pressure_sensor)],
    dim=1,
  )
  alignment = (foot_normals * support).sum(dim=-1).abs()
  n_feet = min(alignment.shape[1], is_support.shape[1])
  return (alignment[:, :n_feet] * is_support[:, :n_feet]).sum(dim=1) * (1.0 - amp)


def feet_gait(
        env: ManagerBasedRlEnv,
        period: float,
        offset: list[float],
        threshold: float,
        command_threshold: float,
        command_name: str,
        sensor_name: str,
) -> torch.Tensor:
    from src.tasks.velocity.mdp.observations import (
        command_amp_from_env,
        gait_cycle_phase,
        stance_duty,
    )

    del command_threshold
    sensor: ContactSensor = env.scene[sensor_name]
    is_contact = sensor.data.current_contact_time > 0
    global_phase = gait_cycle_phase(env, period, command_name).unsqueeze(1)
    offsets = torch.as_tensor(offset, device=env.device, dtype=global_phase.dtype).view(1, -1)
    leg_phase = (global_phase + offsets) % 1.0
    amp = command_amp_from_env(env, command_name)
    tau = stance_duty(amp, threshold).unsqueeze(1)
    is_stance = (leg_phase < tau)
    match = (is_stance == is_contact).float().mean(dim=1)
    return amp * match + (1.0 - amp)


def feet_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  del command_name, command_threshold
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
  vel_xy_norm = torch.norm(foot_vel_xy, dim=-1)
  vel_xy_norm_sq = torch.square(vel_xy_norm)
  cost = torch.sum(vel_xy_norm_sq * in_contact, dim=1)
  num_in_contact = torch.sum(in_contact)
  mean_slip_vel = torch.sum(vel_xy_norm * in_contact) / torch.clamp(
    num_in_contact, min=1
  )
  env.extras["log"]["Metrics/slip_velocity_mean"] = mean_slip_vel
  return cost


def stand_still_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  total_command = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  active = (total_command < command_threshold).float()
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
  vel_xy_norm_sq = torch.sum(torch.square(foot_vel_xy), dim=-1)
  n = min(vel_xy_norm_sq.shape[1], in_contact.shape[1])
  return torch.sum(vel_xy_norm_sq[:, :n] * in_contact[:, :n], dim=1) * active


def soft_landing(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force
  force_magnitude = torch.norm(forces, dim=-1)
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)
  landing_impact = force_magnitude * first_contact.float()
  cost = torch.sum(landing_impact, dim=1)
  num_landings = torch.sum(first_contact.float())
  mean_landing_force = torch.sum(landing_impact) / torch.clamp(num_landings, min=1)
  env.extras["log"]["Metrics/landing_force_mean"] = mean_landing_force
  from src.tasks.velocity.mdp.observations import command_amp_from_env

  amp = command_amp_from_env(env, command_name)
  return cost * amp


class variable_posture:

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None

    _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)
    self.joint_names = list(joint_names)
    self._name_to_idx = {n: i for i, n in enumerate(self.joint_names)}

    _, _, std_standing = resolve_matching_names_values(
      data=cfg.params["std_standing"],
      list_of_strings=joint_names,
    )
    self.std_standing = torch.tensor(
      std_standing, device=env.device, dtype=torch.float32
    )

    _, _, std_walking = resolve_matching_names_values(
      data=cfg.params["std_walking"],
      list_of_strings=joint_names,
    )
    self.std_walking = torch.tensor(std_walking, device=env.device, dtype=torch.float32)

    _, _, std_running = resolve_matching_names_values(
      data=cfg.params["std_running"],
      list_of_strings=joint_names,
    )
    self.std_running = torch.tensor(std_running, device=env.device, dtype=torch.float32)

    n = env.num_envs
    joint_ids = asset.find_joints(cfg.params["asset_cfg"].joint_names)[0]
    self.q_flat = default_joint_pos[:, joint_ids].clone()
    if self.q_flat.shape[0] == 1 and n > 1:
      self.q_flat = self.q_flat.expand(n, -1).contiguous()
    def _idx(*names: str) -> list[int | None]:
      return [self._name_to_idx.get(name) for name in names]

    self.i_ank_p = _idx("left_ankle_pitch_joint", "right_ankle_pitch_joint")
    self.i_hip_p = _idx("left_hip_pitch_joint", "right_hip_pitch_joint")

    def _mask(*needles: str) -> list[int]:
      return [i for i, n in enumerate(self.joint_names) if any(s in n for s in needles)]

    self._upper_ids = _mask("shoulder", "elbow", "wrist", "waist_yaw")
    self._lower_ids = _mask(
      "hip", "knee", "ankle", "waist_pitch", "waist_roll"
    )

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std_standing,
    std_walking,
    std_running,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    walking_threshold: float = 0.5,
    running_threshold: float = 1.5,
    left_pressure_sensor: str = "left_foot_pressure_contact",
    right_pressure_sensor: str = "right_foot_pressure_contact",
    contact_sensor_name: str = "feet_ground_contact",
  ) -> torch.Tensor:
    del (
      std_standing,
      std_walking,
      std_running,
      left_pressure_sensor,
      right_pressure_sensor,
      contact_sensor_name,
    )

    from src.tasks.velocity.mdp.observations import command_amp_from_env

    del walking_threshold
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None

    linear_speed = torch.norm(command[:, :2], dim=1)
    angular_speed = torch.abs(command[:, 2])
    total_speed = linear_speed + angular_speed
    amp = command_amp_from_env(env, command_name)
    running_mask = (total_speed >= running_threshold).float()
    walk_stand = 1.0 - running_mask
    std = (
      walk_stand.unsqueeze(1)
      * (
        (1.0 - amp).unsqueeze(1) * self.std_standing
        + amp.unsqueeze(1) * self.std_walking
      )
      + running_mask.unsqueeze(1) * self.std_running
    )

    standing = amp < 0.5
    current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    error_squared = torch.square(current_joint_pos - self.q_flat)
    per_joint = error_squared / (std**2)
    reward = torch.exp(-torch.mean(per_joint, dim=1))

    log = env.extras.setdefault("log", {})
    if self._upper_ids:
      log["Metrics/pose_upper"] = torch.exp(
        -per_joint[:, self._upper_ids].mean(dim=1)
      ).mean()
    if self._lower_ids:
      log["Metrics/pose_lower"] = torch.exp(
        -per_joint[:, self._lower_ids].mean(dim=1)
      ).mean()
    n_stand = standing.float().sum().clamp_min(1.0)
    for key, idxs in (
      ("Metrics/stand_ankle_pitch_rms", self.i_ank_p),
      ("Metrics/stand_hip_pitch_rms", self.i_hip_p),
    ):
      valid = [i for i in idxs if i is not None]
      if valid:
        err = current_joint_pos[:, valid] - self.q_flat[:, valid]
        rms = torch.sqrt(torch.mean(err.square(), dim=1))
        log[key] = (rms * standing.float()).sum() / n_stand

    return reward


def stand_still(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  current = asset.data.joint_pos[:, asset_cfg.joint_ids]
  default = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  if default.shape[0] == 1 and current.shape[0] > 1:
    default = default.expand(current.shape[0], -1)
  cost = torch.sum(torch.square(current - default), dim=1)
  if command_name is None:
    return cost
  command = env.command_manager.get_command(command_name)
  if command is None:
    return cost
  total_command = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  return cost * (total_command <= command_threshold).float()


def stand_still_joints(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  current = asset.data.joint_pos[:, asset_cfg.joint_ids]
  default = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  if default.shape[0] == 1 and current.shape[0] > 1:
    default = default.expand(current.shape[0], -1)
  cost = torch.sum(torch.square(current - default), dim=1)
  command = env.command_manager.get_command(command_name)
  if command is None:
    return cost
  total_command = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  return cost * (total_command < command_threshold).float()


def stand_leg_huber(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.1,
  delta: float = 0.15,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  current = asset.data.joint_pos[:, asset_cfg.joint_ids]
  default = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  if default.shape[0] == 1 and current.shape[0] > 1:
    default = default.expand(current.shape[0], -1)
  err = current - default
  abs_e = err.abs()
  huber = torch.where(
    abs_e <= delta,
    0.5 * err.square(),
    delta * (abs_e - 0.5 * delta),
  )
  cost = huber.sum(dim=1)
  command = env.command_manager.get_command(command_name)
  if command is None:
    return cost
  total_command = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  return cost * (total_command < command_threshold).float()


def stand_balance(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.1,
  contact_sensor_name: str = "feet_ground_contact",
  com_pelvis_sigma: float = 0.04,
  support_sigma: float = 0.05,
  com_pelvis_deadband: float = 0.025,
  support_deadband: float = 0.03,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  del com_pelvis_sigma, com_pelvis_deadband
  asset: Entity = env.scene[asset_cfg.name]
  if asset_cfg.site_ids is None or len(asset_cfg.site_ids) == 0:
    raise ValueError("stand_balance requires asset_cfg.site_names (foot sites).")

  indexing = asset.data.indexing
  com_xy = asset.data.data.subtree_com[:, indexing.root_body_id][..., :2]

  foot_xy = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]
  contact_sensor: ContactSensor = env.scene[contact_sensor_name]
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()
  n = min(foot_xy.shape[1], in_contact.shape[1])
  weights = in_contact[:, :n]
  wsum = weights.sum(dim=1, keepdim=True)
  has_support = wsum.squeeze(-1) > 0
  support_xy = (foot_xy[:, :n] * weights.unsqueeze(-1)).sum(dim=1) / wsum.clamp_min(
    1e-6
  )

  def _gauss(delta: torch.Tensor, deadband: float, sigma: float) -> torch.Tensor:
    err = torch.relu(delta - deadband)
    return torch.exp(-torch.square(err) / (sigma**2))

  com_center = _gauss(
    torch.linalg.norm(com_xy - support_xy, dim=1), support_deadband, support_sigma
  )
  reward = com_center * has_support.float()

  command = env.command_manager.get_command(command_name)
  standing = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  if command is not None:
    standing = (
      torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    ) < command_threshold
    reward = reward * standing.float()

  active = standing.float() * has_support.float()
  env.extras["log"]["Metrics/stand_balance_com_support"] = (
    torch.linalg.norm(com_xy - support_xy, dim=1) * active
  ).sum() / active.sum().clamp_min(1.0)
  return reward


def stand_still_base_vel(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  from mjlab.utils.lab_api.math import quat_apply
  from src.tasks.velocity.mdp.observations import command_amp_from_env

  del command_threshold
  asset: Entity = env.scene[asset_cfg.name]
  lin_vel_w = quat_apply(asset.data.root_link_quat_w, asset.data.root_link_lin_vel_b)
  cost = torch.sum(torch.square(lin_vel_w[:, :2]), dim=1)
  amp = command_amp_from_env(env, command_name)
  return cost * (1.0 - amp)


class stand_anchor_xy:

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.anchor_xy = torch.zeros(env.num_envs, 2, device=env.device)
    self.latched = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    self.last_episode_length = torch.full_like(env.episode_length_buf, -1)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    free_radius: float = 0.18,
    distance_scale: float = 0.15,
    max_cost: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    if distance_scale <= 0.0:
      raise ValueError(f"distance_scale must be positive, got {distance_scale}.")
    if free_radius < 0.0:
      raise ValueError(f"free_radius must be non-negative, got {free_radius}.")

    from src.tasks.velocity.mdp.observations import command_amp_from_env

    asset: Entity = env.scene[asset_cfg.name]
    amp = command_amp_from_env(env, command_name)
    root_xy = asset.data.root_link_pos_w[:, :2]
    standing = amp <= 1e-3

    episode_start = (env.episode_length_buf == 0) & (self.last_episode_length != 0)
    if bool(episode_start.any()):
      self.latched[episode_start] = False
      self.anchor_xy[episode_start] = 0.0

    moving = ~standing
    if bool(moving.any()):
      self.latched[moving] = False
      self.anchor_xy[moving] = root_xy[moving]

    entering = standing & ~self.latched
    if bool(entering.any()):
      self.anchor_xy[entering] = root_xy[entering]
      self.latched[entering] = True

    distance = torch.norm(root_xy - self.anchor_xy, dim=1)
    excess = torch.relu(distance - float(free_radius))
    cost = torch.square(excess / float(distance_scale))
    cost = torch.clamp(cost, max=float(max_cost)) * standing.float()

    log = env.extras.setdefault("log", {})
    active = standing.float()
    log["Metrics/stand_anchor_distance"] = (
      distance * active
    ).sum() / active.sum().clamp_min(1.0)

    self.last_episode_length.copy_(env.episode_length_buf)
    return cost


def stand_torso_ang_vel(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  from src.tasks.velocity.mdp.observations import command_amp_from_env

  amp = command_amp_from_env(env, command_name)
  return body_angular_velocity_penalty(env, asset_cfg) * (1.0 - amp)


def base_height_band(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  target_height: float = 0.7166,
  band_stand: float = 0.02,
  band_walk: float = 0.06,
  pelvis_site_name: str = "imu_in_pelvis",
  foot_site_names: tuple[str, ...] = ("left_foot", "right_foot"),
  contact_sensor_name: str = "feet_ground_contact",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  from src.tasks.velocity.mdp.observations import command_amp_from_env

  amp = command_amp_from_env(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  pelvis_id = asset.find_sites(pelvis_site_name)[0][0]
  foot_ids = asset.find_sites(foot_site_names)[0]
  pelvis_z = asset.data.site_pos_w[:, pelvis_id, 2]
  foot_z = asset.data.site_pos_w[:, foot_ids, 2]
  contact = env.scene[contact_sensor_name].data.found
  assert contact is not None
  w = (contact > 0).float()
  n = min(foot_z.shape[1], w.shape[1])
  w = w[:, :n]
  wsum = w.sum(dim=1)
  valid = wsum > 0
  height = pelvis_z - (foot_z[:, :n] * w).sum(dim=1) / wsum.clamp_min(1e-6)
  band = float(band_stand) + amp * (float(band_walk) - float(band_stand))
  below = (float(target_height) - band - height).clamp(min=0.0)
  above = (height - float(target_height) - float(band_stand)).clamp(min=0.0)
  cost = below + (1.0 - amp) * above
  cost = torch.where(valid, cost, torch.zeros_like(cost))
  log = env.extras.setdefault("log", {})
  for key, mask in (
    ("stand", (amp < 0.5) & valid),
    ("walk", (amp >= 0.5) & valid),
  ):
    log[f"Metrics/pelvis_height_{key}"] = (
      height[mask].mean() if bool(mask.any()) else height.new_zeros(())
    )
  return cost


def stand_energy(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  from src.tasks.velocity.mdp.observations import command_amp_from_env

  asset: Entity = env.scene[asset_cfg.name]
  qvel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  amp = command_amp_from_env(env, command_name)
  log = env.extras.setdefault("log", {})
  log["Metrics/command_amp"] = amp.mean()
  elapsed = getattr(env, "_stop_elapsed", None)
  if elapsed is not None:
    log["Metrics/stop_elapsed"] = elapsed.mean()
  return torch.sum(torch.abs(qvel), dim=1) * (1.0 - amp)


def yaw_only_base_vel(
  env: ManagerBasedRlEnv,
  command_name: str,
  lin_vel_threshold: float = 1e-6,
  ang_vel_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  lin_vel_xy = asset.data.root_link_lin_vel_b[:, :2]
  cost = torch.sum(torch.square(lin_vel_xy), dim=1)
  command = env.command_manager.get_command(command_name)
  if command is None:
    return cost
  lin_cmd = torch.norm(command[:, :2], dim=1)
  ang_cmd = torch.abs(command[:, 2])
  active = (lin_cmd < lin_vel_threshold) & (ang_cmd > ang_vel_threshold)
  return cost * active.float()


class yaw_only_anchor_drift:

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.anchor_xy = torch.zeros(env.num_envs, 2, device=env.device)
    self.was_active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    self.last_episode_length = torch.full_like(env.episode_length_buf, -1)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    free_radius: float = 0.08,
    distance_scale: float = 0.10,
    max_cost: float | None = 4.0,
    lin_vel_threshold: float = 1e-6,
    ang_vel_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    if distance_scale <= 0.0:
      raise ValueError(f"distance_scale must be positive, got {distance_scale}.")
    if free_radius < 0.0:
      raise ValueError(f"free_radius must be non-negative, got {free_radius}.")

    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."

    episode_start = (env.episode_length_buf == 0) & (self.last_episode_length != 0)
    self.was_active[episode_start] = False
    self.anchor_xy[episode_start] = 0.0

    lin_cmd = torch.norm(command[:, :2], dim=1)
    ang_cmd = torch.abs(command[:, 2])
    active = (lin_cmd < lin_vel_threshold) & (ang_cmd > ang_vel_threshold)
    entering = active & ~self.was_active

    root_xy = asset.data.root_link_pos_w[:, :2]
    self.anchor_xy[entering] = root_xy[entering]

    distance = torch.norm(root_xy - self.anchor_xy, dim=1)
    excess = torch.relu(distance - free_radius)
    cost = torch.square(excess / distance_scale)
    if max_cost is not None:
      cost = torch.clamp(cost, max=max_cost)
    cost *= active.float()

    active_count = active.float().sum().clamp_min(1.0)
    env.extras["log"]["Metrics/yaw_anchor_distance_mean"] = (
      distance * active.float()
    ).sum() / active_count
    env.extras["log"]["Metrics/yaw_anchor_active_fraction"] = active.float().mean()

    self.was_active.copy_(active)
    self.last_episode_length.copy_(env.episode_length_buf)
    return cost
