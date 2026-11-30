# Modified by the Tac4Loco contributors from Unitree RL Mjlab.
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from src.terrains.corridor_terrains import (
  ELEVATED_ASSIST_BAN_HALF,
  ELEVATED_BOUNDARY_THICKNESS,
  TRENCH_BOUNDARY_INSET,
  TRENCH_BOUNDARY_THICKNESS,
  TRENCH_CHANNEL_HALF,
  compute_corridor_wall_y_rel_origin,
  elevated_platform_half_x,
  trench_soft_ban_half_x,
)
from src.terrains.perceptive_cfg import (
  ELEVATED_KINDS,
  TRENCH_KINDS,
  column_terrain_names,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _assisted_mask(env: ManagerBasedRlEnv, n: int, device: torch.device) -> torch.Tensor:
  assisted = torch.zeros(n, dtype=torch.bool, device=device)
  try:
    command_term = env.command_manager.get_term("twist")
  except KeyError:
    return assisted
  assisted_mask_fn = getattr(command_term, "assisted_mask", None)
  if callable(assisted_mask_fn):
    assisted = assisted_mask_fn(torch.arange(n, device=device))
  return assisted


def _column_wall_bans(
  gen,
  names: list[str],
  *,
  assist_ban_half: float,
  trench_channel_half: float,
  trench_inset: float,
  trench_thickness: float,
  barrier_thickness: float,
  device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
  protect_ban: list[float] = []
  punish_ban: list[float] = []
  size_x = float(gen.size[0])
  del barrier_thickness
  del trench_thickness
  for nm in names:
    sub = gen.sub_terrains.get(nm)
    if nm in ELEVATED_KINDS:
      protect_ban.append(elevated_platform_half_x(size_x))
      ah = getattr(sub, "assist_ban_half_x", None) if sub is not None else None
      punish_ban.append(float(ah) if ah is not None else float(assist_ban_half))
    elif nm in TRENCH_KINDS:
      ch = float(getattr(sub, "channel_half", trench_channel_half) or trench_channel_half)
      ban = trench_soft_ban_half_x(ch, trench_inset)
      protect_ban.append(ban)
      punish_ban.append(ban)
    else:
      protect_ban.append(float("inf"))
      punish_ban.append(float("inf"))
  return (
    torch.tensor(protect_ban, device=device, dtype=torch.float32),
    torch.tensor(punish_ban, device=device, dtype=torch.float32),
  )


def _column_wall_y_ranges(
  gen,
  names: list[str],
  device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  protect_y0: list[float] = []
  protect_y1: list[float] = []
  punish_y0: list[float] = []
  punish_y1: list[float] = []
  size_y = float(gen.size[1])
  for nm in names:
    sub = gen.sub_terrains.get(nm)
    if nm in ELEVATED_KINDS or nm in TRENCH_KINDS:
      if sub is not None and hasattr(sub, "corridor_wall_y_rel_origin"):
        (py0, py1), (uy0, uy1) = sub.corridor_wall_y_rel_origin()
      else:
        spawn_y = float(getattr(sub, "entrance_y", 1.0) if sub is not None else 1.0)
        (py0, py1), (uy0, uy1) = compute_corridor_wall_y_rel_origin(size_y, spawn_y)
      protect_y0.append(float(py0))
      protect_y1.append(float(py1))
      punish_y0.append(float(uy0))
      punish_y1.append(float(uy1))
    else:
      protect_y0.append(0.0)
      protect_y1.append(-1.0)
      punish_y0.append(0.0)
      punish_y1.append(-1.0)
  return (
    torch.tensor(protect_y0, device=device, dtype=torch.float32),
    torch.tensor(protect_y1, device=device, dtype=torch.float32),
    torch.tensor(punish_y0, device=device, dtype=torch.float32),
    torch.tensor(punish_y1, device=device, dtype=torch.float32),
  )


def elevated_boundary_timeout(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  barrier_thickness: float = ELEVATED_BOUNDARY_THICKNESS,
  elevated_z_min: float = 0.35,
  trench_channel_half: float = TRENCH_CHANNEL_HALF,
  trench_inset: float = TRENCH_BOUNDARY_INSET,
  trench_thickness: float = TRENCH_BOUNDARY_THICKNESS,
  assist_ban_half: float = ELEVATED_ASSIST_BAN_HALF,
  *,
  mode: Literal["protect", "punish"] = "protect",
  assisted_only: bool | None = None,
) -> torch.Tensor:
  del elevated_z_min
  if assisted_only is not None:
    mode = "punish" if assisted_only else "protect"

  terrain = env.scene.terrain
  gen = terrain.cfg.terrain_generator
  n = env.num_envs
  device = env.device
  out = torch.zeros(n, dtype=torch.bool, device=device)
  if gen is None:
    return out

  props = {name: st.proportion for name, st in gen.sub_terrains.items()}
  names = column_terrain_names(props, gen.num_cols)
  is_elev = torch.tensor(
    [nm in ELEVATED_KINDS for nm in names], dtype=torch.bool, device=device
  )
  is_trench = torch.tensor(
    [nm in TRENCH_KINDS for nm in names], dtype=torch.bool, device=device
  )
  cols = terrain.terrain_types
  elev_mask = is_elev[cols]
  trench_mask = is_trench[cols]
  if not bool(elev_mask.any() or trench_mask.any()):
    return out

  asset = env.scene[asset_cfg.name]
  pos = asset.data.root_link_pos_w
  origins = env.scene.env_origins
  lat = torch.abs(pos[:, 0] - origins[:, 0])
  y_rel = pos[:, 1] - origins[:, 1]
  assisted = _assisted_mask(env, n, device)

  protect_ban_col, punish_ban_col = _column_wall_bans(
    gen,
    names,
    assist_ban_half=assist_ban_half,
    trench_channel_half=trench_channel_half,
    trench_inset=trench_inset,
    trench_thickness=trench_thickness,
    barrier_thickness=barrier_thickness,
    device=device,
  )
  protect_y0_col, protect_y1_col, punish_y0_col, punish_y1_col = (
    _column_wall_y_ranges(gen, names, device)
  )
  protect_ban = protect_ban_col[cols]
  punish_ban = punish_ban_col[cols]
  protect_y0 = protect_y0_col[cols]
  protect_y1 = protect_y1_col[cols]
  punish_y0 = punish_y0_col[cols]
  punish_y1 = punish_y1_col[cols]
  trench_thick = float(trench_thickness)

  in_punish_y = (y_rel >= punish_y0) & (y_rel <= punish_y1)
  in_protect_y = (y_rel >= protect_y0) & (y_rel <= protect_y1)

  punish_elev = elev_mask & assisted & (lat > punish_ban) & in_punish_y
  in_trench_band = (
    trench_mask
    & (lat > punish_ban)
    & (lat < punish_ban + trench_thick)
    & in_punish_y
  )
  punish_trench = in_trench_band & assisted
  punish_hit = punish_elev | punish_trench
  if mode == "punish":
    return punish_hit

  protect_elev = elev_mask & (lat > protect_ban) & in_protect_y & ~punish_hit
  protect_trench = (
    trench_mask
    & (lat > protect_ban)
    & (lat < protect_ban + trench_thick)
    & in_protect_y
    & ~punish_hit
  )
  return protect_elev | protect_trench


def elevated_fall_timeout(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  minimum_root_height_from_origin: float = -0.20,
) -> torch.Tensor:
  terrain = env.scene.terrain
  gen = terrain.cfg.terrain_generator
  out = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  if gen is None:
    return out

  props = {name: st.proportion for name, st in gen.sub_terrains.items()}
  names = column_terrain_names(props, gen.num_cols)
  is_elevated = torch.tensor(
    [name in ELEVATED_KINDS for name in names],
    dtype=torch.bool,
    device=env.device,
  )
  elevated_mask = is_elevated[terrain.terrain_types]
  if not bool(elevated_mask.any()):
    return out

  asset = env.scene[asset_cfg.name]
  root_height_from_origin = (
    asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  )
  return elevated_mask & (
    root_height_from_origin < float(minimum_root_height_from_origin)
  )
