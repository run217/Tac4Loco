from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from src.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)
from src.terrains.perceptive_cfg import (
  ELEVATED_KINDS,
  STEP_KINDS,
  TRENCH_KINDS,
  column_terrain_names,
)
from mjlab.utils.lab_api.math import wrap_to_pi

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class CorridorAwareVelocityCommand(UniformVelocityCommand):
  cfg: CorridorAwareVelocityCommandCfg

  def __init__(self, cfg: CorridorAwareVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator
    if gen is None:
      raise ValueError("CorridorAwareVelocityCommand requires a terrain generator.")
    props = {name: st.proportion for name, st in gen.sub_terrains.items()}
    names = column_terrain_names(props, gen.num_cols)
    self._column_is_trench = torch.tensor(
      [n in TRENCH_KINDS for n in names],
      dtype=torch.bool,
      device=self.device,
    )
    self._column_is_elevated = torch.tensor(
      [n in ELEVATED_KINDS for n in names],
      dtype=torch.bool,
      device=self.device,
    )
    self._column_is_step = torch.tensor(
      [n in STEP_KINDS for n in names],
      dtype=torch.bool,
      device=self.device,
    )
    self._elevated_assist = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._elevated_forward_mode = torch.ones(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._trench_vx_sign = torch.ones(self.num_envs, device=self.device)
    self._cruise_vx = torch.zeros(self.num_envs, device=self.device)
    self._yaw_cmd = torch.zeros(self.num_envs, device=self.device)
    self._corridor_heading = torch.full(
      (self.num_envs,), math.pi / 2, device=self.device
    )

  def _trench_mask(self, env_ids: torch.Tensor) -> torch.Tensor:
    cols = self._env.scene.terrain.terrain_types[env_ids]
    return self._column_is_trench[cols]

  def _elevated_mask(self, env_ids: torch.Tensor) -> torch.Tensor:
    cols = self._env.scene.terrain.terrain_types[env_ids]
    return self._column_is_elevated[cols]

  def _step_mask(self, env_ids: torch.Tensor) -> torch.Tensor:
    cols = self._env.scene.terrain.terrain_types[env_ids]
    return self._column_is_step[cols]

  def _clamp_step_lin_vel(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    lim = float(self.cfg.step_lin_vel_abs_limit)
    self.vel_command_b[env_ids, 0].clamp_(min=-lim, max=lim)
    self.vel_command_b[env_ids, 1].clamp_(min=-lim, max=lim)

  def assisted_mask(self, env_ids: torch.Tensor) -> torch.Tensor:
    trench = self._trench_mask(env_ids)
    elevated = self._elevated_mask(env_ids)
    return trench | (elevated & self._elevated_assist[env_ids])

  def _sample_vx(
    self, env_ids: torch.Tensor, lo: float, hi: float
  ) -> torch.Tensor:
    r = torch.empty(len(env_ids), device=self.device)
    vx = r.uniform_(float(lo), float(hi))
    return torch.where(torch.abs(vx) < 0.1, torch.zeros_like(vx), vx)

  def _apply_assisted_vx(self, env_ids: torch.Tensor, vx: torch.Tensor) -> None:
    self._cruise_vx[env_ids] = vx
    self.vel_command_b[env_ids, 0] = vx
    self.vel_command_b[env_ids, 1] = 0.0
    self.vel_command_b[env_ids, 2] = 0.0
    self.is_standing_env[env_ids] = False
    self.is_heading_env[env_ids] = False
    self._yaw_cmd[env_ids] = 0.0
    self.heading_target[env_ids] = self._corridor_heading[env_ids]

  def _resample_trench_assisted_vx(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    lo, hi = self.cfg.assisted_lin_vel_x_forward
    mag = self._sample_vx(env_ids, abs(float(lo)), abs(float(hi)))
    mag = torch.abs(mag)
    vx = self._trench_vx_sign[env_ids] * mag
    if self.cfg.fixed_forward is not None:
      vx = self._trench_vx_sign[env_ids] * abs(float(self.cfg.fixed_forward))
    self._apply_assisted_vx(env_ids, vx)

  def _resample_elevated_assisted_vx(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    is_step = self._step_mask(env_ids)
    fwd = self._elevated_forward_mode[env_ids]
    vx = torch.zeros(len(env_ids), device=self.device)

    def _fill(mask: torch.Tensor, forward_range, backward_range) -> None:
      if not bool(mask.any()):
        return
      sub_fwd = fwd[mask]
      sub_ids = env_ids[mask]
      out = torch.zeros(len(sub_ids), device=self.device)
      if bool(sub_fwd.any()):
        lo, hi = forward_range
        out[sub_fwd] = self._sample_vx(sub_ids[sub_fwd], lo, hi)
      if bool((~sub_fwd).any()):
        lo, hi = backward_range
        out[~sub_fwd] = self._sample_vx(sub_ids[~sub_fwd], lo, hi)
      vx[mask] = out

    _fill(
      is_step,
      self.cfg.step_assisted_lin_vel_x_forward,
      self.cfg.step_assisted_lin_vel_x_backward,
    )
    _fill(
      ~is_step,
      self.cfg.assisted_lin_vel_x_forward,
      self.cfg.assisted_lin_vel_x_backward,
    )
    if self.cfg.fixed_forward is not None:
      vx = torch.full_like(vx, float(self.cfg.fixed_forward))
    self._apply_assisted_vx(env_ids, vx)

  def begin_elevated_episode(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    elev = env_ids[self._elevated_mask(env_ids)]
    if len(elev) == 0:
      return
    r = torch.empty(len(elev), device=self.device)
    self._elevated_assist[elev] = (
      r.uniform_(0.0, 1.0) < self.cfg.elevated_assist_ratio
    )
    self._elevated_forward_mode[elev] = True
    self._corridor_heading[elev] = math.pi / 2

  def configure_trench_spawn_command(
    self,
    env_ids: torch.Tensor,
    end_sign: torch.Tensor,
    face_sign: torch.Tensor,
  ) -> torch.Tensor:
    if len(env_ids) == 0:
      return torch.empty(0, device=self.device, dtype=torch.float32)
    sign = end_sign.float() * face_sign.float()
    yaw = face_sign.float() * (math.pi / 2)
    self._trench_vx_sign[env_ids] = sign
    self._corridor_heading[env_ids] = yaw
    self._resample_trench_assisted_vx(env_ids)
    return yaw

  def configure_elevated_spawn_command(
    self,
    env_ids: torch.Tensor,
    spawn_choice: torch.Tensor,
  ) -> torch.Tensor:
    yaw = torch.full(
      (len(env_ids),), float("nan"), device=self.device, dtype=torch.float32
    )
    if len(env_ids) == 0:
      return yaw

    assisted = self.assisted_mask(env_ids) & self._elevated_mask(env_ids)
    if not bool(assisted.any()):
      return yaw

    a_ids = env_ids[assisted]
    a_choice = spawn_choice[assisted]
    a_yaw = torch.full(
      (len(a_ids),), math.pi / 2, device=self.device, dtype=torch.float32
    )
    forward = torch.ones(len(a_ids), dtype=torch.bool, device=self.device)

    mid = a_choice == 1
    if bool(mid.any()):
      forward[mid] = torch.rand(int(mid.sum().item()), device=self.device) < 0.5
    entrance = a_choice == 0
    if bool(entrance.any()):
      forward[entrance] = True
    exit_ = a_choice == 2
    if bool(exit_.any()):
      forward[exit_] = False

    self._elevated_forward_mode[a_ids] = forward
    self._corridor_heading[a_ids] = a_yaw
    self._resample_elevated_assisted_vx(a_ids)
    yaw[assisted] = a_yaw
    return yaw

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    is_assisted = self.assisted_mask(env_ids)
    free_ids = env_ids[~is_assisted]
    assisted_ids = env_ids[is_assisted]
    if len(free_ids) > 0:
      super()._resample_command(free_ids)
      free_step = free_ids[self._step_mask(free_ids)]
      self._clamp_step_lin_vel(free_step)
    if len(assisted_ids) == 0:
      return

    is_trench = self._trench_mask(assisted_ids)
    trench_ids = assisted_ids[is_trench]
    elevated_assisted_ids = assisted_ids[~is_trench]

    if len(trench_ids) > 0:
      self._resample_trench_assisted_vx(trench_ids)

    if len(elevated_assisted_ids) > 0:
      self._resample_elevated_assisted_vx(elevated_assisted_ids)

  def _update_command(self) -> None:
    all_ids = torch.arange(self.num_envs, device=self.device)
    is_assisted = self.assisted_mask(all_ids)
    free_ids = all_ids[~is_assisted]
    if len(free_ids) > 0:
      if self.cfg.heading_command:
        self.heading_error[free_ids] = wrap_to_pi(
          self.heading_target[free_ids] - self.robot.data.heading_w[free_ids]
        )
        heading_ids = free_ids[self.is_heading_env[free_ids]]
        if len(heading_ids) > 0:
          self.vel_command_b[heading_ids, 2] = torch.clip(
            self.cfg.heading_control_stiffness * self.heading_error[heading_ids],
            min=self.cfg.ranges.ang_vel_z[0],
            max=self.cfg.ranges.ang_vel_z[1],
          )
      standing_ids = free_ids[self.is_standing_env[free_ids]]
      self.vel_command_b[standing_ids, :] = 0.0
      free_step = free_ids[self._step_mask(free_ids)]
      self._clamp_step_lin_vel(free_step)

    assisted_ids = all_ids[is_assisted]
    if len(assisted_ids) == 0:
      return

    self.vel_command_b[assisted_ids, 0] = self._cruise_vx[assisted_ids]
    self.vel_command_b[assisted_ids, 1] = 0.0

    if not self.cfg.use_heading_assist:
      self.vel_command_b[assisted_ids, 2] = 0.0
      return

    vx = self._cruise_vx[assisted_ids]
    standing = torch.abs(vx) < 0.1
    if bool(standing.all()):
      self._yaw_cmd[assisted_ids] = 0.0
      self.vel_command_b[assisted_ids, 2] = 0.0
      self.heading_target[assisted_ids] = self._corridor_heading[assisted_ids]
      self.heading_error[assisted_ids] = wrap_to_pi(
        self._corridor_heading[assisted_ids]
        - self.robot.data.heading_w[assisted_ids]
      )
      return

    origins = self._env.scene.env_origins[assisted_ids, 0]
    lat_err = self.robot.data.root_link_pos_w[assisted_ids, 0] - origins
    deadband = self.cfg.centerline_deadband
    effective = torch.sign(lat_err) * torch.clamp(
      torch.abs(lat_err) - deadband, min=0.0
    )
    heading_offset = torch.atan2(
      self.cfg.heading_lateral_gain * effective,
      torch.full_like(effective, self.cfg.heading_lookahead),
    )
    heading_offset = torch.clamp(
      heading_offset,
      min=-self.cfg.heading_max_ref_offset,
      max=self.cfg.heading_max_ref_offset,
    )
    face_sign = torch.sign(torch.sin(self._corridor_heading[assisted_ids]))
    face_sign = torch.where(face_sign == 0, torch.ones_like(face_sign), face_sign)
    sense = face_sign * torch.sign(vx)
    sense = torch.where(standing, torch.zeros_like(sense), sense)
    ref_yaw = self._corridor_heading[assisted_ids] + sense * heading_offset
    heading_error = wrap_to_pi(
      ref_yaw - self.robot.data.heading_w[assisted_ids]
    )
    target_yaw = torch.clamp(
      self.cfg.heading_yaw_gain * heading_error,
      min=-self.cfg.heading_yaw_rate_limit,
      max=self.cfg.heading_yaw_rate_limit,
    )
    target_yaw = torch.where(standing, torch.zeros_like(target_yaw), target_yaw)
    s = self.cfg.heading_yaw_smoothing
    self._yaw_cmd[assisted_ids] = (
      (1.0 - s) * self._yaw_cmd[assisted_ids] + s * target_yaw
    )
    self._yaw_cmd[assisted_ids] = torch.where(
      standing, torch.zeros_like(self._yaw_cmd[assisted_ids]), self._yaw_cmd[assisted_ids]
    )
    self.vel_command_b[assisted_ids, 2] = self._yaw_cmd[assisted_ids]
    self.heading_target[assisted_ids] = ref_yaw
    self.heading_error[assisted_ids] = heading_error


@dataclass(kw_only=True)
class CorridorAwareVelocityCommandCfg(UniformVelocityCommandCfg):

  fixed_forward: float | None = None
  assisted_lin_vel_x_forward: tuple[float, float] = (0.0, 1.0)
  assisted_lin_vel_x_backward: tuple[float, float] = (-1.0, 0.0)
  step_lin_vel_abs_limit: float = 0.5
  step_assisted_lin_vel_x_forward: tuple[float, float] = (0.0, 0.5)
  step_assisted_lin_vel_x_backward: tuple[float, float] = (-0.5, 0.0)
  elevated_assist_ratio: float = 0.90
  use_heading_assist: bool = True
  centerline_deadband: float = 0.05
  heading_lookahead: float = 1.2
  heading_lateral_gain: float = 1.0
  heading_max_ref_offset: float = 0.3
  heading_yaw_gain: float = 1.5
  heading_yaw_rate_limit: float = 0.3
  heading_yaw_smoothing: float = 0.2

  def build(self, env: ManagerBasedRlEnv) -> CorridorAwareVelocityCommand:
    return CorridorAwareVelocityCommand(self, env)
