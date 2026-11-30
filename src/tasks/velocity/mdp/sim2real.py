from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply

from src.terrains.perceptive_cfg import TRENCH_KINDS, column_terrain_names

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


@requires_model_fields(
  "body_mass",
  "body_inertia",
  recompute=RecomputeLevel.set_const,
)
def randomize_robot_mass_inertia(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  global_scale_range: tuple[float, float] = (0.95, 1.20),
  torso_payload_range: tuple[float, float] = (0.0, 1.5),
  torso_body_name: str = "torso_link",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  asset: Entity = env.scene[asset_cfg.name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  else:
    env_ids = env_ids.to(device=env.device, dtype=torch.long)

  local_body_ids = asset_cfg.body_ids
  model_body_ids = asset.indexing.body_ids[local_body_ids]
  if isinstance(model_body_ids, int):
    model_body_ids = torch.tensor([model_body_ids], device=env.device)
  elif not isinstance(model_body_ids, torch.Tensor):
    model_body_ids = torch.as_tensor(model_body_ids, device=env.device)
  model_body_ids = model_body_ids.to(device=env.device, dtype=torch.long)

  default_mass = env.sim.get_default_field("body_mass")[model_body_ids]
  default_inertia = env.sim.get_default_field("body_inertia")[model_body_ids]
  lo, hi = global_scale_range
  scale = torch.empty(len(env_ids), 1, device=env.device).uniform_(lo, hi)
  mass = default_mass.unsqueeze(0) * scale
  inertia = default_inertia.unsqueeze(0) * scale.unsqueeze(-1)

  torso_local_ids, _ = asset.find_bodies(torso_body_name)
  if len(torso_local_ids) != 1:
    raise ValueError(
      f"Expected one body matching '{torso_body_name}', got {torso_local_ids}"
    )
  torso_model_id = int(asset.indexing.body_ids[torso_local_ids[0]])
  torso_slots = (model_body_ids == torso_model_id).nonzero(as_tuple=False).flatten()
  if len(torso_slots) != 1:
    raise ValueError(f"Torso body '{torso_body_name}' is not selected by asset_cfg")
  torso_slot = int(torso_slots.item())

  payload_lo, payload_hi = torso_payload_range
  payload = torch.empty(len(env_ids), device=env.device).uniform_(
    payload_lo, payload_hi
  )
  torso_mass_before = mass[:, torso_slot].clone()
  torso_mass_after = torso_mass_before + payload
  torso_ratio = torso_mass_after / torso_mass_before.clamp_min(1e-6)
  mass[:, torso_slot] = torso_mass_after
  inertia[:, torso_slot] *= torso_ratio.unsqueeze(-1)

  env_grid, body_grid = torch.meshgrid(env_ids, model_body_ids, indexing="ij")
  env.sim.model.body_mass[env_grid, body_grid] = mass
  env.sim.model.body_inertia[env_grid, body_grid] = inertia


class apply_horizontal_body_force:

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    asset_cfg = cfg.params["asset_cfg"]
    self._asset: Entity = env.scene[asset_cfg.name]
    self._body_ids = asset_cfg.body_ids
    self._num_envs = env.num_envs
    self._device = env.device
    self._step_dt = float(env.step_dt)
    self._active = torch.zeros(
      self._num_envs, device=self._device, dtype=torch.bool
    )
    self._time_remaining = torch.zeros(self._num_envs, device=self._device)
    cooldown_s = cfg.params["cooldown_s"]
    self._cooldown_s = cooldown_s
    self._cooldown_remaining = self._sample_range(
      self._num_envs, cooldown_s
    )

  def _sample_range(
    self, count: int, value_range: tuple[float, float]
  ) -> torch.Tensor:
    lo, hi = value_range
    return torch.rand(count, device=self._device) * (hi - lo) + lo

  def _trench_mask(self, env_ids: torch.Tensor, env: ManagerBasedRlEnv) -> torch.Tensor:
    terrain = env.scene.terrain
    if terrain is None or terrain.cfg.terrain_generator is None:
      return torch.zeros(len(env_ids), device=self._device, dtype=torch.bool)
    generator = terrain.cfg.terrain_generator
    props = {name: sub.proportion for name, sub in generator.sub_terrains.items()}
    names = column_terrain_names(props, generator.num_cols)
    trench_cols = torch.tensor(
      [name in TRENCH_KINDS for name in names],
      device=self._device,
      dtype=torch.bool,
    )
    return trench_cols[terrain.terrain_types[env_ids]]

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    force_range: tuple[float, float],
    duration_s: tuple[float, float],
    cooldown_s: tuple[float, float],
    asset_cfg: SceneEntityCfg,
    body_point_offset: tuple[float, float, float] = (0.0, 0.0, 0.1),
    trench_longitudinal_only: bool = False,
    standing_force_range: tuple[float, float] | None = None,
  ) -> None:
    del env_ids, asset_cfg
    dt = self._step_dt

    self._time_remaining[self._active] -= dt
    expired = self._active & (self._time_remaining <= 0.0)
    if expired.any():
      expired_ids = expired.nonzero(as_tuple=False).flatten()
      zeros = torch.zeros((len(expired_ids), 1, 3), device=self._device)
      self._asset.write_external_wrench_to_sim(
        zeros, zeros, env_ids=expired_ids, body_ids=self._body_ids
      )
      self._active[expired_ids] = False
      self._time_remaining[expired_ids] = 0.0
      self._cooldown_remaining[expired_ids] = self._sample_range(
        len(expired_ids), cooldown_s
      )

    self._cooldown_remaining[~self._active] -= dt
    eligible = (~self._active) & (self._cooldown_remaining <= 0.0)
    if not eligible.any():
      return

    trigger_ids = eligible.nonzero(as_tuple=False).flatten()
    count = len(trigger_ids)
    magnitude = self._sample_range(count, force_range)
    if standing_force_range is not None:
      try:
        command_term = env.command_manager.get_term("twist")
      except KeyError:
        command_term = None
      is_standing = getattr(command_term, "is_standing_env", None)
      if isinstance(is_standing, torch.Tensor):
        standing = is_standing[trigger_ids]
        if bool(standing.any()):
          magnitude[standing] = self._sample_range(
            int(standing.sum().item()), standing_force_range
          )
    theta = torch.rand(count, device=self._device) * (2.0 * torch.pi)
    direction = torch.stack(
      [torch.cos(theta), torch.sin(theta), torch.zeros_like(theta)], dim=-1
    )

    if trench_longitudinal_only:
      trench = self._trench_mask(trigger_ids, env)
      if trench.any():
        body_quat = self._asset.data.body_com_quat_w[trigger_ids][:, self._body_ids]
        local_x = torch.tensor(
          [1.0, 0.0, 0.0], device=self._device
        ).expand(count, 3)
        body_x_w = quat_apply(body_quat[:, 0], local_x)
        body_x_w[:, 2] = 0.0
        body_x_w /= body_x_w.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sign = torch.where(
          torch.rand(count, device=self._device) < 0.5, -1.0, 1.0
        )
        longitudinal = body_x_w * sign.unsqueeze(-1)
        direction = torch.where(trench.unsqueeze(-1), longitudinal, direction)

    forces = (direction * magnitude.unsqueeze(-1)).unsqueeze(1)
    body_quat = self._asset.data.body_com_quat_w[trigger_ids][:, self._body_ids]
    offset_local = torch.tensor(body_point_offset, device=self._device)
    offset_w = quat_apply(body_quat[:, 0], offset_local.expand(count, 3))
    torques = torch.cross(offset_w, forces[:, 0], dim=-1).unsqueeze(1)
    self._asset.write_external_wrench_to_sim(
      forces, torques, env_ids=trigger_ids, body_ids=self._body_ids
    )

    self._time_remaining[trigger_ids] = self._sample_range(count, duration_s)
    self._active[trigger_ids] = True

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    if isinstance(env_ids, slice):
      count = self._num_envs
    else:
      count = len(env_ids)
    zeros = torch.zeros((count, 1, 3), device=self._device)
    self._asset.write_external_wrench_to_sim(
      zeros, zeros, env_ids=env_ids, body_ids=self._body_ids
    )
    self._active[env_ids] = False
    self._time_remaining[env_ids] = 0.0
    self._cooldown_remaining[env_ids] = self._sample_range(
      count, self._cooldown_s
    )
