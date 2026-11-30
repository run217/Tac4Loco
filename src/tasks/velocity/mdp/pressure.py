"""Convert simulated foot contact forces into pressure observations and terrain estimates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

PressureMode = Literal["quantized", "continuous"]

PRESSURE_ROWS = 9
PRESSURE_COLS = 17
PRESSURE_RAW_DIM = 2 * PRESSURE_ROWS * PRESSURE_COLS
PRESSURE_PRESSURE_ONLY_FEATURE_DIM = 21
TERRAIN_PROPRIO_FEATURE_DIM = 16
PRESSURE_STEP_FEATURE_DIM = (
  PRESSURE_PRESSURE_ONLY_FEATURE_DIM + TERRAIN_PROPRIO_FEATURE_DIM
)
PRESSURE_HOLE_SENTINEL = -1.0
PRESSURE_HISTORY_LEN = 8
TEMPORAL_HISTORY_NEAR_COUNT = 3
TEMPORAL_HISTORY_FAR_STRIDE = 10
NUM_FOOT_SENSORS = 60

TERRAIN_ESTIMATE_DIM = 8
TERRAIN_CAUTION_HALF_LIFE_S = 0.7
TERRAIN_SLOPE_LIMIT_RAD = 0.7
_PLANTED_RELATIVE_SUPPORT_THRESHOLD = 0.05
_PLANTED_ABSOLUTE_SUPPORT_THRESHOLD_LEVELS = 1.0
_PLANTED_MIN_SUPPORT_POINTS = 3
_PLANTED_MIN_SPAN_REF = 0.03
_PLANTED_PLANE_THRESHOLD = 0.15
_G1_HIP_FRAME_TILT_RAD = 0.17489998429394246


def compute_temporal_buffer_len(
  history_len: int = PRESSURE_HISTORY_LEN,
  near_count: int = TEMPORAL_HISTORY_NEAR_COUNT,
  far_stride: int = TEMPORAL_HISTORY_FAR_STRIDE,
) -> int:
  near_count = min(max(1, near_count), history_len)
  far_count = max(history_len - near_count, 0)
  return max(history_len, near_count + far_count * far_stride)


PRESSURE_DENSE_HISTORY_LEN = compute_temporal_buffer_len()
PRESSURE_HIST_FLAT_DIM = PRESSURE_HISTORY_LEN * PRESSURE_STEP_FEATURE_DIM

_DISPLAY_LAYOUT_60 = {
  39: (0, 8),
  36: (0, 9),
  30: (0, 10),
  24: (0, 11),
  18: (0, 12),
  12: (0, 13),
  55: (1, 2),
  51: (1, 4),
  47: (1, 5),
  43: (1, 6),
  6: (1, 15),
  57: (2, 1),
  35: (2, 9),
  29: (2, 10),
  23: (2, 11),
  17: (2, 12),
  11: (2, 13),
  2: (2, 16),
  59: (3, 0),
  54: (3, 2),
  50: (3, 4),
  46: (3, 5),
  42: (3, 6),
  34: (3, 9),
  28: (3, 10),
  22: (3, 11),
  16: (3, 12),
  10: (3, 13),
  5: (3, 15),
  38: (4, 8),
  1: (4, 16),
  58: (5, 0),
  53: (5, 2),
  49: (5, 4),
  45: (5, 5),
  41: (5, 6),
  33: (5, 9),
  27: (5, 10),
  21: (5, 11),
  15: (5, 12),
  9: (5, 13),
  4: (5, 15),
  56: (6, 1),
  32: (6, 9),
  26: (6, 10),
  20: (6, 11),
  14: (6, 12),
  8: (6, 13),
  0: (6, 16),
  52: (7, 2),
  48: (7, 4),
  44: (7, 5),
  40: (7, 6),
  3: (7, 15),
  37: (8, 8),
  31: (8, 9),
  25: (8, 10),
  19: (8, 11),
  13: (8, 12),
  7: (8, 13),
}
_LAYOUT60_FLAT = tuple(
  _DISPLAY_LAYOUT_60[i][0] * PRESSURE_COLS + _DISPLAY_LAYOUT_60[i][1]
  for i in range(NUM_FOOT_SENSORS)
)
_VALID_FLAT = tuple(
  idx in frozenset(_LAYOUT60_FLAT) for idx in range(PRESSURE_ROWS * PRESSURE_COLS)
)

_G_ACCEL = 9.81
PRESSURE_SLICE_GRAMS_PER_LEVEL = (50.0, 100.0)
PRESSURE_SLICE_SEG_LEVELS = (20, 10)
PRESSURE_SLICE_N_PER_LEVEL = tuple(
  g / 1000.0 * _G_ACCEL for g in PRESSURE_SLICE_GRAMS_PER_LEVEL
)


def _slice_edges() -> tuple[list[float], list[float]]:
  force_edges = [0.0]
  level_edges = [0.0]
  for n_per_level, n_seg in zip(
    PRESSURE_SLICE_N_PER_LEVEL, PRESSURE_SLICE_SEG_LEVELS, strict=True
  ):
    force_edges.append(force_edges[-1] + n_seg * n_per_level)
    level_edges.append(level_edges[-1] + n_seg)
  return force_edges, level_edges


PRESSURE_SLICE_FORCE_EDGES, PRESSURE_SLICE_LEVEL_EDGES = _slice_edges()
PRESSURE_MAX_LEVEL = float(PRESSURE_SLICE_LEVEL_EDGES[-1])
PRESSURE_MAX_FORCE_N = float(PRESSURE_SLICE_FORCE_EDGES[-1])
_MAX_FORCE_CAP = 1e4

PRESSURE_GAIN_MIN = 0.9
PRESSURE_GAIN_MAX = 1.1
PRESSURE_FOOT_GAIN_MIN = 0.9
PRESSURE_FOOT_GAIN_MAX = 1.1
PRESSURE_ZOH_NORMAL_HZ = (30.0, 45.0)
PRESSURE_ZOH_FAULT_HZ = (10.0, 30.0)
PRESSURE_ZOH_FAULT_PROB = 0.20
PRESSURE_HYST_LOAD_TAU = (0.05, 0.30)
PRESSURE_HYST_UNLOAD_TAU = (0.03, 0.20)
PRESSURE_NOISE_SPLIT_LEVEL = 20.0
PRESSURE_NOISE_LOW_STD = 2.0
PRESSURE_NOISE_HIGH_STD = 1.5
PRESSURE_NOISE_LOW_CLIP = 4.0
PRESSURE_NOISE_HIGH_CLIP = 3.0
PRESSURE_NOISE_REFRESH_PACKETS = 5
PRESSURE_DEAD_PROB = 0.02
PRESSURE_DEAD_ROW_PROB = 0.02
PRESSURE_DEAD_COL_PROB = 0.02
PRESSURE_DEAD_SINGLE_FOOT_PROB = 0.02
PRESSURE_DEAD_BOTH_FEET_PROB = 0.005
PRESSURE_MODALITY_DROPOUT_PROB = 0.05


def left_foot_sensor_names() -> tuple[str, ...]:
  return tuple(f"left_foot_sensor_{i}_contact" for i in range(NUM_FOOT_SENSORS))


def right_foot_sensor_names() -> tuple[str, ...]:
  return tuple(f"right_foot_sensor_{i}_contact" for i in range(NUM_FOOT_SENSORS))


def valid_pressure_mask(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
  return torch.tensor(_VALID_FLAT, device=device, dtype=dtype).reshape(
    PRESSURE_ROWS, PRESSURE_COLS
  )


def quantize_pressure_to_levels(force: torch.Tensor) -> torch.Tensor:
  holes = force < 0
  remaining = force.clamp_min(0.0).clone()
  level = torch.zeros_like(force)
  for n_per, n_seg in zip(
    PRESSURE_SLICE_N_PER_LEVEL, PRESSURE_SLICE_SEG_LEVELS, strict=True
  ):
    seg_force = n_seg * n_per
    take = torch.clamp(remaining, max=seg_force)
    level = level + take / n_per
    remaining = remaining - take
  out = torch.round(level).clamp(0.0, PRESSURE_MAX_LEVEL)
  return torch.where(holes, force, out)


def format_forces_to_grid(forces_60: torch.Tensor) -> torch.Tensor:
  *batch, n = forces_60.shape
  assert n == NUM_FOOT_SENSORS
  flat = torch.full(
    (*batch, PRESSURE_ROWS * PRESSURE_COLS),
    PRESSURE_HOLE_SENTINEL,
    dtype=forces_60.dtype,
    device=forces_60.device,
  )
  targets = torch.tensor(_LAYOUT60_FLAT, device=forces_60.device, dtype=torch.long)
  flat[..., targets] = forces_60
  return flat.reshape(*batch, PRESSURE_ROWS, PRESSURE_COLS)


def _valid_mask(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
  return valid_pressure_mask(device, dtype)


def pool_pressure_regions(
  pressure: torch.Tensor, *, row_bins: int = 2, col_bins: int = 4,
  mode: PressureMode = "quantized",
) -> torch.Tensor:
  valid = _valid_mask(pressure.device, pressure.dtype)
  p = torch.where(valid.bool(), pressure, torch.zeros_like(pressure))
  limit = PRESSURE_MAX_FORCE_N if mode == "continuous" else PRESSURE_MAX_LEVEL
  p = torch.nan_to_num(p, nan=0.0, posinf=limit, neginf=0.0).clamp(0.0, limit)
  total = p.sum(dim=(-2, -1))
  row_bounds = [0] + [
    int(round((PRESSURE_ROWS * i) / row_bins)) for i in range(1, row_bins)
  ] + [PRESSURE_ROWS]
  col_bounds = [0] + [
    int(round((PRESSURE_COLS * i) / col_bins)) for i in range(1, col_bins)
  ] + [PRESSURE_COLS]
  pooled = []
  for r0, r1 in zip(row_bounds[:-1], row_bounds[1:]):
    for c0, c1 in zip(col_bounds[:-1], col_bounds[1:]):
      patch = p[..., r0:r1, c0:c1].sum(dim=(-2, -1))
      pooled.append(torch.where(total > 1e-6, patch / (total + 1e-6), 0.0))
  return torch.stack(pooled, dim=-1)


def summarize_pressure(pressure: torch.Tensor, mode: PressureMode = "quantized") -> dict[str, torch.Tensor]:
  valid = _valid_mask(pressure.device, pressure.dtype)
  p = torch.where(valid.bool(), pressure, torch.zeros_like(pressure)).clamp(
    0.0, PRESSURE_MAX_FORCE_N if mode == "continuous" else PRESSURE_MAX_LEVEL
  )
  load = p.sum(dim=(-2, -1))
  contact = (load > 1e-6).to(pressure.dtype)
  peak = p.amax(dim=(-2, -1))
  cols = PRESSURE_COLS
  rows = PRESSURE_ROWS
  x = torch.linspace(-1.0, 1.0, cols, device=pressure.device, dtype=pressure.dtype)
  y = torch.linspace(-1.0, 1.0, rows, device=pressure.device, dtype=pressure.dtype)
  x_grid = x.view(1, 1, cols).expand_as(p)
  y_grid = y.view(1, rows, 1).expand_as(p)
  w = torch.sqrt(p.clamp_min(0.0))
  w_sum = w.sum(dim=(-2, -1)) + 1e-6
  cop_x = (w * x_grid).sum(dim=(-2, -1)) / w_sum
  cop_y = (w * y_grid).sum(dim=(-2, -1)) / w_sum

  support_thr = torch.maximum(
    torch.full_like(peak, PRESSURE_SLICE_N_PER_LEVEL[0] if mode == "continuous" else _PLANTED_ABSOLUTE_SUPPORT_THRESHOLD_LEVELS),
    peak * _PLANTED_RELATIVE_SUPPORT_THRESHOLD,
  )
  support = (p >= support_thr[:, None, None]) & valid.bool()
  support_f = support.to(pressure.dtype)
  support_count = support_f.sum(dim=(-2, -1))
  count_safe = support_count.clamp_min(1.0)
  sx = (support_f * x_grid).sum(dim=(-2, -1)) / count_safe
  sy = (support_f * y_grid).sum(dim=(-2, -1)) / count_safe
  sxx = (support_f * (x_grid - sx[:, None, None]).square()).sum(dim=(-2, -1)) / count_safe
  syy = (support_f * (y_grid - sy[:, None, None]).square()).sum(dim=(-2, -1)) / count_safe
  sxy = (
    support_f
    * (x_grid - sx[:, None, None])
    * (y_grid - sy[:, None, None])
  ).sum(dim=(-2, -1)) / count_safe
  support_min_span = 0.5 * (
    sxx + syy - torch.sqrt((sxx - syy).square() + 4.0 * sxy.square())
  )
  enough = support_count >= float(_PLANTED_MIN_SUPPORT_POINTS)
  topology = torch.where(
    enough,
    (support_min_span / _PLANTED_MIN_SPAN_REF).clamp(0.0, 1.0),
    torch.zeros_like(support_min_span),
  )

  return {
    "load": load,
    "contact": contact,
    "peak": peak,
    "cop_longitudinal": cop_x,
    "cop_anatomical_lateral": cop_y,
    "support_count": support_count,
    "support_topology_confidence": topology,
  }


def pressure_only_step_features(
  left: torch.Tensor, right: torch.Tensor, mode: PressureMode = "quantized"
) -> torch.Tensor:
  left_raw = pool_pressure_regions(left, mode=mode)
  right_raw = pool_pressure_regions(right, mode=mode)
  ls = summarize_pressure(left, mode)
  rs = summarize_pressure(right, mode)
  left_r = torch.sqrt(ls["load"].clamp_min(0.0))
  right_r = torch.sqrt(rs["load"].clamp_min(0.0))
  balance = (left_r - right_r) / (left_r + right_r + 1e-6)
  bilateral = torch.stack(
    [
      ls["contact"],
      rs["contact"],
      balance.clamp(-1.0, 1.0),
      ((ls["cop_longitudinal"] - rs["cop_longitudinal"]) / 2.0).clamp(-1.0, 1.0),
      ((ls["cop_anatomical_lateral"] - rs["cop_anatomical_lateral"]) / 2.0).clamp(
        -1.0, 1.0
      ),
    ],
    dim=-1,
  )
  return torch.cat([left_raw, right_raw, bilateral], dim=-1)


def terrain_proprio_features(env: ManagerBasedRlEnv) -> torch.Tensor:
  robot = env.scene["robot"]
  root_ang_vel = robot.data.root_link_ang_vel_b
  proj_g = robot.data.projected_gravity_b
  default = robot.data.default_joint_pos
  assert default is not None
  joint_pos = robot.data.joint_pos_biased - default
  joint_vel = robot.data.joint_vel
  left_pos = joint_pos[:, 0:6]
  right_pos = joint_pos[:, 6:12]
  left_vel = joint_vel[:, 0:6]
  right_vel = joint_vel[:, 6:12]
  leg = torch.stack(
    [
      left_pos.mean(dim=-1),
      right_pos.mean(dim=-1),
      left_pos.abs().mean(dim=-1),
      right_pos.abs().mean(dim=-1),
      left_vel.abs().mean(dim=-1),
      right_vel.abs().mean(dim=-1),
      (left_pos - right_pos).mean(dim=-1),
    ],
    dim=-1,
  )
  feats = torch.cat([root_ang_vel, proj_g, leg], dim=-1)
  if feats.shape[-1] < TERRAIN_PROPRIO_FEATURE_DIM:
    pad = torch.zeros(
      feats.shape[0],
      TERRAIN_PROPRIO_FEATURE_DIM - feats.shape[-1],
      device=feats.device,
      dtype=feats.dtype,
    )
    feats = torch.cat([feats, pad], dim=-1)
  return feats[..., :TERRAIN_PROPRIO_FEATURE_DIM]


def sample_sparse_pressure_history(
  history: torch.Tensor,
  output_len: int = PRESSURE_HISTORY_LEN,
  *,
  near_count: int = TEMPORAL_HISTORY_NEAR_COUNT,
  far_stride: int = TEMPORAL_HISTORY_FAR_STRIDE,
) -> torch.Tensor:
  near_count = min(max(1, near_count), output_len)
  far_count = max(output_len - near_count, 0)
  dense_len = history.shape[-2]
  near_start = dense_len - near_count
  near_indices = list(range(near_start, dense_len))
  far_start = max(0, near_start - far_count * far_stride)
  far_indices = [far_start + idx * far_stride for idx in range(far_count)]
  idx = torch.tensor(
    far_indices + near_indices, device=history.device, dtype=torch.long
  )
  return history.index_select(dim=-2, index=idx)



_TAXEL_GEOM_IDS: dict[str, torch.Tensor] = {}


def _foot_side_from_sensor_name(sensor_name: str) -> str:
  if sensor_name.startswith("left_"):
    return "left"
  if sensor_name.startswith("right_"):
    return "right"
  raise ValueError(f"Cannot infer foot side from sensor '{sensor_name}'")


def _taxel_geom_ids(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  cached = _TAXEL_GEOM_IDS.get(sensor_name)
  if cached is not None and cached.device == torch.device(env.device):
    return cached
  side = _foot_side_from_sensor_name(sensor_name)
  mj_model = env.sim.mj_model
  ids: list[int] = []
  for i in range(NUM_FOOT_SENSORS):
    local = f"{side}_foot_sensor_{i}_contact"
    try:
      ids.append(int(mj_model.geom(f"robot/{local}").id))
    except KeyError:
      ids.append(int(mj_model.geom(local).id))
  tensor = torch.tensor(ids, device=env.device, dtype=torch.long)
  _TAXEL_GEOM_IDS[sensor_name] = tensor
  return tensor


def _sole_normals_world(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  geom_ids = _taxel_geom_ids(env, sensor_name)
  xmat = env.sim.data.geom_xmat[:, geom_ids]
  return xmat[..., :, 2]


def _foot_forces_from_sensor(
  env: ManagerBasedRlEnv, sensor_name: str
) -> torch.Tensor:
  sensor = env.scene[sensor_name]
  force = sensor.data.force
  normal = sensor.data.normal
  found = sensor.data.found
  if force is None or normal is None:
    return torch.zeros(env.num_envs, NUM_FOOT_SENSORS, device=env.device)

  n_taxel = force.shape[1]
  fn = force[..., 0]
  if found is not None:
    fn = fn * (found > 0).to(dtype=fn.dtype)
  support_on_taxel = -fn.unsqueeze(-1) * normal
  sole_normal = _sole_normals_world(env, sensor_name)
  n = min(n_taxel, sole_normal.shape[1], NUM_FOOT_SENSORS)
  out = torch.zeros(
    env.num_envs, NUM_FOOT_SENSORS, device=env.device, dtype=force.dtype
  )
  proj = (support_on_taxel[:, :n] * sole_normal[:, :n]).sum(dim=-1).abs()
  out[:, :n] = torch.nan_to_num(
    proj, nan=0.0, posinf=_MAX_FORCE_CAP, neginf=0.0
  ).clamp(0.0, _MAX_FORCE_CAP)
  return out




def _rotation_matrix(angle: torch.Tensor, axis: int) -> torch.Tensor:
  c = torch.cos(angle)
  s = torch.sin(angle)
  z = torch.zeros_like(angle)
  o = torch.ones_like(angle)
  if axis == 0:
    rows = (
      torch.stack((o, z, z), dim=-1),
      torch.stack((z, c, -s), dim=-1),
      torch.stack((z, s, c), dim=-1),
    )
  elif axis == 1:
    rows = (
      torch.stack((c, z, s), dim=-1),
      torch.stack((z, o, z), dim=-1),
      torch.stack((-s, z, c), dim=-1),
    )
  elif axis == 2:
    rows = (
      torch.stack((c, -s, z), dim=-1),
      torch.stack((s, c, z), dim=-1),
      torch.stack((z, z, o), dim=-1),
    )
  else:
    raise ValueError(f"axis must be 0, 1, or 2; got {axis}")
  return torch.stack(rows, dim=-2)


def _g1_ankle_roll_rot_world(
  pelvis_rot_world: torch.Tensor,
  joint_pos: torch.Tensor,
  joint_offset: int,
) -> torch.Tensor:
  q = joint_pos[:, joint_offset : joint_offset + 6]
  fixed = torch.full_like(q[:, 0], _G1_HIP_FRAME_TILT_RAD)
  rotations = (
    _rotation_matrix(q[:, 0], 1),
    _rotation_matrix(-fixed, 1),
    _rotation_matrix(q[:, 1], 0),
    _rotation_matrix(q[:, 2], 2),
    _rotation_matrix(fixed, 1),
    _rotation_matrix(q[:, 3], 1),
    _rotation_matrix(q[:, 4], 1),
    _rotation_matrix(q[:, 5], 0),
  )
  result = pelvis_rot_world
  for rotation in rotations:
    result = torch.matmul(result, rotation)
  return result


def _normal_to_robot_heading_slope(
  world_normal: torch.Tensor,
  pelvis_rot: torch.Tensor,
  slope_limit_rad: float = TERRAIN_SLOPE_LIMIT_RAD,
) -> torch.Tensor:
  world_up = torch.tensor(
    [0.0, 0.0, 1.0], device=world_normal.device, dtype=world_normal.dtype
  ).expand_as(world_normal)
  heading_x = pelvis_rot[..., :, 0].clone()
  heading_x[..., 2] = 0.0
  hx_norm = heading_x.norm(dim=-1, keepdim=True)
  default_x = torch.tensor(
    [1.0, 0.0, 0.0], device=world_normal.device, dtype=world_normal.dtype
  ).expand_as(heading_x)
  heading_x = torch.where(hx_norm > 1e-6, heading_x / hx_norm.clamp_min(1e-6), default_x)
  heading_y = torch.linalg.cross(world_up, heading_x)
  heading_y = heading_y / heading_y.norm(dim=-1, keepdim=True).clamp_min(1e-6)
  heading_rot = torch.stack([heading_x, heading_y, world_up], dim=-1)
  heading_normal = torch.einsum("...ji,...j->...i", heading_rot, world_normal)
  heading_normal = heading_normal / heading_normal.norm(dim=-1, keepdim=True).clamp_min(
    1e-6
  )
  pitch = torch.atan2(
    -heading_normal[..., 0], heading_normal[..., 2].clamp_min(1e-6)
  )
  roll = torch.atan2(
    heading_normal[..., 1], heading_normal[..., 2].clamp_min(1e-6)
  )
  slope = torch.stack([pitch, roll], dim=-1)
  return slope.clamp(-slope_limit_rad, slope_limit_rad)


def _planted_confidence(summary: dict[str, torch.Tensor]) -> torch.Tensor:
  presence = summary["contact"]
  plane = summary["support_topology_confidence"]
  return (plane.clamp(0.0, 1.0) * presence).to(plane.dtype)


@dataclass
class TerrainEstimateState:

  normals: torch.Tensor
  measured_at: torch.Tensor
  has_valid: torch.Tensor
  last_packet_at: torch.Tensor

  @classmethod
  def create(cls, batch: int, device, dtype):
    normals = torch.zeros(batch, 2, 3, device=device, dtype=dtype)
    normals[..., 2] = 1.0
    times = torch.full((batch, 2), -torch.inf, device=device, dtype=dtype)
    return cls(normals, times.clone(), torch.zeros_like(times, dtype=torch.bool), times)

  def step(self, *, normals, scores, pelvis_rot, now, packet_at, new_packet,
           aligned, max_packet_age, reset):
    self.normals[reset] = 0.0
    self.normals[reset, :, 2] = 1.0
    self.measured_at[reset] = -torch.inf
    self.has_valid[reset] = False
    self.last_packet_at[reset] = -torch.inf

    elapsed = now[:, None] - packet_at
    fresh = torch.isfinite(elapsed) & (elapsed >= 0) & (elapsed <= max_packet_age)
    finite_score = torch.isfinite(scores)
    current_score = torch.where(fresh & finite_score, scores.clamp(0, 1), 0.0)
    new = new_packet & fresh & (packet_at > self.last_packet_at)
    self.last_packet_at = torch.where(new, packet_at, self.last_packet_at)
    norm = torch.linalg.vector_norm(normals, dim=-1)
    valid_normal = torch.isfinite(normals).all(-1) & torch.isfinite(norm) & (norm > 1e-6)
    valid_normal &= normals[..., 2] > 1e-6
    identity = torch.eye(3, device=pelvis_rot.device, dtype=pelvis_rot.dtype)
    finite_pose = torch.isfinite(pelvis_rot).all(dim=(-2, -1))
    checked_pose = torch.where(finite_pose[:, None, None], pelvis_rot, identity)
    gram = checked_pose.transpose(-1, -2) @ checked_pose
    valid_pose = finite_pose & ((gram - identity).abs().amax(dim=(-2, -1)) < 1e-3)
    valid_pose &= (torch.linalg.det(checked_pose) - 1).abs() < 1e-3
    valid_pose &= checked_pose[:, :2, 0].norm(dim=-1) > 1e-6
    accept = new & aligned & valid_normal & valid_pose[:, None] & finite_score
    accept &= current_score > _PLANTED_PLANE_THRESHOLD
    unit = torch.nan_to_num(normals / norm.clamp_min(1e-6)[..., None])
    self.normals = torch.where(accept[..., None], unit, self.normals)
    self.measured_at = torch.where(accept, packet_at, self.measured_at)
    self.has_valid |= accept
    age = (now[:, None] - self.measured_at).clamp_min(0)
    caution = torch.where(self.has_valid, 1 - torch.exp2(-age / TERRAIN_CAUTION_HALF_LIFE_S), 1.0)
    safe_pose = torch.where(valid_pose[:, None, None], pelvis_rot, identity)
    slopes = torch.stack([
      _normal_to_robot_heading_slope(self.normals[:, i], safe_pose) for i in range(2)
    ], dim=1)
    visible = self.has_valid & valid_pose[:, None]
    slopes = torch.where(visible[..., None], slopes, 0.0)
    caution = torch.where(valid_pose[:, None], caution, 1.0)
    return torch.cat([slopes.flatten(1), current_score, caution], dim=-1)


def foot_terrain_estimate(
  env: ManagerBasedRlEnv, apply_sim2real: bool = True
) -> torch.Tensor:
  from mjlab.utils.lab_api.math import matrix_from_quat

  rt = _get_runtime(env)
  ep = env.episode_length_buf
  if rt.terrain_mode is not None and rt.terrain_mode != apply_sim2real:
    raise ValueError("Do not mix clean/augmented terrain estimators in one env")
  rt.terrain_mode = apply_sim2real
  if (rt.terrain_cache_ep_len is not None and rt.cached_terrain is not None
      and torch.equal(rt.terrain_cache_ep_len, ep)):
    return rt.cached_terrain

  left, right = foot_pressure_grids(env, apply_sim2real=apply_sim2real)
  scores = torch.stack([_planted_confidence(summarize_pressure(x, env.cfg.pressure_mode)) for x in (left, right)], -1)
  robot = env.scene["robot"]
  quat = robot.data.root_link_quat_w
  quat_norm = quat.norm(dim=-1, keepdim=True)
  valid_quat = torch.isfinite(quat).all(-1) & torch.isfinite(quat_norm[:, 0]) & (quat_norm[:, 0] > 1e-6)
  normalized_quat = torch.nan_to_num(quat / quat_norm.clamp_min(1e-6))
  pelvis_rot = matrix_from_quat(normalized_quat)
  pelvis_rot = torch.where(valid_quat[:, None, None], pelvis_rot, torch.nan)
  q = robot.data.joint_pos_biased
  normals = torch.stack([
    _g1_ankle_roll_rot_world(pelvis_rot, q, offset)[..., :, 2] for offset in (0, 6)
  ], dim=1)
  now = ep.to(dtype=normals.dtype) * float(env.step_dt)
  if rt.terrain_state is None:
    rt.terrain_state = TerrainEstimateState.create(env.num_envs, env.device, normals.dtype)
  if apply_sim2real:
    assert rt.packet_emitted is not None and rt.packet_ep is not None
    assert rt.zoh_period is not None
    new = rt.packet_emitted
    packet_at = rt.packet_ep.to(normals.dtype) * float(env.step_dt)
    max_age = rt.zoh_period[:, None] * float(env.step_dt) + 1e-6
  else:
    new = torch.ones_like(ep, dtype=torch.bool)
    packet_at = now
    max_age = float(env.step_dt) + 1e-6
  estimate = rt.terrain_state.step(
    normals=normals, scores=scores, pelvis_rot=pelvis_rot, now=now,
    packet_at=packet_at[:, None].expand(-1, 2),
    new_packet=new[:, None].expand(-1, 2),
    aligned=new[:, None].expand(-1, 2), max_packet_age=max_age,
    reset=_episode_start_mask(env),
  )
  rt.cached_terrain = estimate
  rt.terrain_cache_ep_len = ep.clone()
  return estimate


@dataclass
class _PressureRuntime:

  num_envs: int
  device: torch.device
  dtype: torch.dtype = torch.float32
  control_dt: float = 0.02
  cache_ep_len: torch.Tensor | None = None
  cached_left: torch.Tensor | None = None
  cached_right: torch.Tensor | None = None
  clean_cache_ep_len: torch.Tensor | None = None
  cached_clean_left: torch.Tensor | None = None
  cached_clean_right: torch.Tensor | None = None
  foot_gain_left: torch.Tensor | None = None
  foot_gain_right: torch.Tensor | None = None
  gain_left: torch.Tensor | None = None
  gain_right: torch.Tensor | None = None
  dead_left: torch.Tensor | None = None
  dead_right: torch.Tensor | None = None
  modality_dropout: torch.Tensor | None = None
  hyst_left: torch.Tensor | None = None
  hyst_right: torch.Tensor | None = None
  load_tau_l: torch.Tensor | None = None
  unload_tau_l: torch.Tensor | None = None
  load_tau_r: torch.Tensor | None = None
  unload_tau_r: torch.Tensor | None = None
  zoh_left: torch.Tensor | None = None
  zoh_right: torch.Tensor | None = None
  zoh_period: torch.Tensor | None = None
  zoh_phase: torch.Tensor | None = None
  noise_left: torch.Tensor | None = None
  noise_right: torch.Tensor | None = None
  noise_packet_age: torch.Tensor | None = None
  output_left: torch.Tensor | None = None
  output_right: torch.Tensor | None = None
  dense_hist: torch.Tensor | None = None
  hist_cache_ep_len: torch.Tensor | None = None
  cached_hist_flat: torch.Tensor | None = None
  packet_emitted: torch.Tensor | None = None
  packet_ep: torch.Tensor | None = None
  terrain_state: TerrainEstimateState | None = None
  terrain_mode: bool | None = None
  terrain_cache_ep_len: torch.Tensor | None = None
  cached_terrain: torch.Tensor | None = None
_RUNTIME_ATTR = "_pressure_runtime"


def _get_runtime(env: ManagerBasedRlEnv) -> _PressureRuntime:
  rt = getattr(env, _RUNTIME_ATTR, None)
  if (
    rt is None
    or rt.num_envs != env.num_envs
    or rt.device != torch.device(env.device)
  ):
    rt = _PressureRuntime(
      num_envs=env.num_envs,
      device=torch.device(env.device),
      control_dt=float(env.step_dt),
    )
    setattr(env, _RUNTIME_ATTR, rt)
  return rt


def _episode_start_mask(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.episode_length_buf == 0


def _merge_start(
  start: torch.Tensor, new: torch.Tensor, old: torch.Tensor
) -> torch.Tensor:
  shape = (start.shape[0],) + (1,) * (new.ndim - 1)
  return torch.where(start.view(shape), new, old)


def _resample_episode_augments(env: ManagerBasedRlEnv, rt: _PressureRuntime) -> None:
  b = env.num_envs
  device = rt.device
  dtype = rt.dtype
  start = _episode_start_mask(env)
  if rt.foot_gain_left is not None and not bool(start.any()):
    return
  rows, cols = PRESSURE_ROWS, PRESSURE_COLS
  valid = _valid_mask(device, dtype).bool()

  foot_gain_l = torch.empty(b, device=device, dtype=dtype).uniform_(
    PRESSURE_FOOT_GAIN_MIN, PRESSURE_FOOT_GAIN_MAX
  )
  foot_gain_r = torch.empty(b, device=device, dtype=dtype).uniform_(
    PRESSURE_FOOT_GAIN_MIN, PRESSURE_FOOT_GAIN_MAX
  )
  if rt.foot_gain_left is None:
    rt.foot_gain_left, rt.foot_gain_right = foot_gain_l, foot_gain_r
  else:
    rt.foot_gain_left = _merge_start(start, foot_gain_l, rt.foot_gain_left)
    rt.foot_gain_right = _merge_start(start, foot_gain_r, rt.foot_gain_right)

  gain_l = (
    torch.empty(b, rows, cols, device=device, dtype=dtype).uniform_(
      PRESSURE_GAIN_MIN, PRESSURE_GAIN_MAX
    )
  )
  gain_r = (
    torch.empty(b, rows, cols, device=device, dtype=dtype).uniform_(
      PRESSURE_GAIN_MIN, PRESSURE_GAIN_MAX
    )
  )
  if rt.gain_left is None:
    rt.gain_left, rt.gain_right = gain_l, gain_r
  else:
    rt.gain_left = _merge_start(start, gain_l, rt.gain_left)
    rt.gain_right = _merge_start(start, gain_r, rt.gain_right)

  point_l = torch.rand(b, rows, cols, device=device) < PRESSURE_DEAD_PROB
  point_r = torch.rand(b, rows, cols, device=device) < PRESSURE_DEAD_PROB

  def _structural() -> torch.Tensor:
    row_ok = valid.any(dim=1)
    col_ok = valid.any(dim=0)
    row_idx = torch.multinomial(row_ok.float().expand(b, -1), 1).squeeze(-1)
    col_idx = torch.multinomial(col_ok.float().expand(b, -1), 1).squeeze(-1)
    row_on = torch.rand(b, device=device) < PRESSURE_DEAD_ROW_PROB
    col_on = torch.rand(b, device=device) < PRESSURE_DEAD_COL_PROB
    ar = torch.arange(rows, device=device).view(1, rows, 1)
    ac = torch.arange(cols, device=device).view(1, 1, cols)
    dead_rows = row_on.view(b, 1, 1) & (ar == row_idx.view(b, 1, 1))
    dead_cols = col_on.view(b, 1, 1) & (ac == col_idx.view(b, 1, 1))
    return dead_rows.expand(-1, -1, cols) | dead_cols.expand(-1, rows, -1)

  struct_l = _structural()
  struct_r = _structural()
  both = torch.rand(b, device=device) < PRESSURE_DEAD_BOTH_FEET_PROB
  single = (torch.rand(b, device=device) < PRESSURE_DEAD_SINGLE_FOOT_PROB) & ~both
  single_left = torch.rand(b, device=device) < 0.5
  drop_l = both | (single & single_left)
  drop_r = both | (single & ~single_left)
  dead_l = point_l | struct_l | drop_l.view(b, 1, 1)
  dead_r = point_r | struct_r | drop_r.view(b, 1, 1)
  if rt.dead_left is None:
    rt.dead_left, rt.dead_right = dead_l, dead_r
  else:
    rt.dead_left = _merge_start(start, dead_l, rt.dead_left)
    rt.dead_right = _merge_start(start, dead_r, rt.dead_right)

  modality_dropout = torch.rand(b, device=device) < PRESSURE_MODALITY_DROPOUT_PROB
  if rt.modality_dropout is None:
    rt.modality_dropout = modality_dropout
  else:
    rt.modality_dropout = _merge_start(
      start, modality_dropout, rt.modality_dropout
    )

  def _tau(lo_hi: tuple[float, float]) -> torch.Tensor:
    lo, hi = lo_hi
    return torch.empty(b, device=device, dtype=dtype).uniform_(lo, hi)

  ll, lu = _tau(PRESSURE_HYST_LOAD_TAU), _tau(PRESSURE_HYST_UNLOAD_TAU)
  rl, ru = _tau(PRESSURE_HYST_LOAD_TAU), _tau(PRESSURE_HYST_UNLOAD_TAU)
  if rt.load_tau_l is None:
    rt.load_tau_l, rt.unload_tau_l = ll, lu
    rt.load_tau_r, rt.unload_tau_r = rl, ru
  else:
    rt.load_tau_l = _merge_start(start, ll, rt.load_tau_l)
    rt.unload_tau_l = _merge_start(start, lu, rt.unload_tau_l)
    rt.load_tau_r = _merge_start(start, rl, rt.load_tau_r)
    rt.unload_tau_r = _merge_start(start, ru, rt.unload_tau_r)

  normal_hz = torch.empty(b, device=device, dtype=dtype).uniform_(
    *PRESSURE_ZOH_NORMAL_HZ
  )
  fault_hz = torch.empty(b, device=device, dtype=dtype).uniform_(
    *PRESSURE_ZOH_FAULT_HZ
  )
  fault = torch.rand(b, device=device) < PRESSURE_ZOH_FAULT_PROB
  hz = torch.where(fault, fault_hz, normal_hz)
  control_hz = 1.0 / max(rt.control_dt, 1e-6)
  period = (control_hz / hz).clamp_min(1.0)
  phase = torch.zeros(b, device=device, dtype=dtype)
  if rt.zoh_period is None:
    rt.zoh_period, rt.zoh_phase = period, phase
  else:
    rt.zoh_period = _merge_start(start, period, rt.zoh_period)


def _apply_gain(
  force: torch.Tensor, foot_gain: torch.Tensor, taxel_gain: torch.Tensor
) -> torch.Tensor:
  valid = _valid_mask(force.device, force.dtype).bool()
  out = (
    force.clamp_min(0.0) * foot_gain.view(-1, 1, 1) * taxel_gain
  ).clamp(0.0, _MAX_FORCE_CAP)
  return torch.where(
    valid, out, torch.full_like(force, PRESSURE_HOLE_SENTINEL)
  )


def _apply_hysteresis(
  current: torch.Tensor,
  previous: torch.Tensor | None,
  load_tau: torch.Tensor,
  unload_tau: torch.Tensor,
  dt: float,
  start: torch.Tensor,
) -> torch.Tensor:
  if previous is None:
    return current
  load_a = 1.0 - torch.exp(-dt / load_tau.clamp_min(1e-4))
  unload_a = 1.0 - torch.exp(-dt / unload_tau.clamp_min(1e-4))
  loading = current >= previous
  alpha = torch.where(
    loading, load_a.view(-1, 1, 1), unload_a.view(-1, 1, 1)
  )
  filtered = previous + alpha * (current - previous)
  valid = _valid_mask(current.device, current.dtype).bool()
  filtered = torch.where(
    valid, filtered.clamp(0.0, _MAX_FORCE_CAP), PRESSURE_HOLE_SENTINEL
  )
  return _merge_start(start, current, filtered)


def _apply_zoh_pair(
  left: torch.Tensor,
  right: torch.Tensor,
  held_l: torch.Tensor | None,
  held_r: torch.Tensor | None,
  period: torch.Tensor,
  phase: torch.Tensor,
  start: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  if held_l is None or held_r is None:
    return left, right, torch.zeros_like(phase), torch.ones_like(start)
  adv = phase + 1.0
  emit = adv >= period
  cont_phase = torch.where(emit, adv - period, adv)
  new_phase = torch.where(start, torch.zeros_like(phase), cont_phase)
  emit = torch.where(start, torch.ones_like(emit, dtype=torch.bool), emit)
  grid = emit.view(-1, 1, 1)
  out_l = torch.where(grid, left, held_l)
  out_r = torch.where(grid, right, held_r)
  out_l = _merge_start(start, left, out_l)
  out_r = _merge_start(start, right, out_r)
  return out_l, out_r, new_phase, emit


def _refresh_level_noise(
  env: ManagerBasedRlEnv,
  rt: _PressureRuntime,
  start: torch.Tensor,
  emit: torch.Tensor,
) -> None:
  shape = (env.num_envs, PRESSURE_ROWS, PRESSURE_COLS)
  if rt.noise_packet_age is None:
    refresh = torch.ones(env.num_envs, device=rt.device, dtype=torch.bool)
    age = torch.zeros(env.num_envs, device=rt.device, dtype=torch.long)
  else:
    age = rt.noise_packet_age
    refresh = start | (emit & (age >= PRESSURE_NOISE_REFRESH_PACKETS))

  next_age = torch.where(
    start,
    torch.ones_like(age),
    torch.where(
      emit,
      torch.where(refresh, torch.ones_like(age), age + 1),
      age,
    ),
  )
  rt.noise_packet_age = next_age
  if not bool(refresh.any()):
    return

  sampled_l = torch.randn(shape, device=rt.device, dtype=rt.dtype)
  sampled_r = torch.randn(shape, device=rt.device, dtype=rt.dtype)
  if rt.noise_left is None or rt.noise_right is None:
    rt.noise_left, rt.noise_right = sampled_l, sampled_r
  else:
    rt.noise_left = _merge_start(refresh, sampled_l, rt.noise_left)
    rt.noise_right = _merge_start(refresh, sampled_r, rt.noise_right)


def _apply_level_noise(levels: torch.Tensor, held_noise: torch.Tensor) -> torch.Tensor:
  valid = _valid_mask(levels.device, levels.dtype).bool()
  contacting = valid & (levels > 0.0)
  low_load = levels <= PRESSURE_NOISE_SPLIT_LEVEL
  std = torch.where(
    low_load,
    torch.full_like(levels, PRESSURE_NOISE_LOW_STD),
    torch.full_like(levels, PRESSURE_NOISE_HIGH_STD),
  )
  clip = torch.where(
    low_load,
    torch.full_like(levels, PRESSURE_NOISE_LOW_CLIP),
    torch.full_like(levels, PRESSURE_NOISE_HIGH_CLIP),
  )
  noise = (held_noise * std).clamp(-clip, clip)
  out = torch.round(levels + noise).clamp(0.0, PRESSURE_MAX_LEVEL)
  filled = torch.where(contacting, out, torch.zeros_like(levels))
  return torch.where(valid, filled, torch.full_like(levels, PRESSURE_HOLE_SENTINEL))


def _apply_dead(
  levels: torch.Tensor, dead: torch.Tensor
) -> torch.Tensor:
  valid = _valid_mask(levels.device, levels.dtype).bool()
  zeroed = torch.where(dead, torch.zeros_like(levels), levels)
  return torch.where(valid, zeroed, torch.full_like(levels, PRESSURE_HOLE_SENTINEL))


def _clean_force_grids(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  left_f = format_forces_to_grid(
    _foot_forces_from_sensor(env, "left_foot_pressure_contact")
  )
  right_f = format_forces_to_grid(
    _foot_forces_from_sensor(env, "right_foot_pressure_contact")
  )
  return left_f, right_f


def foot_pressure_grids(
  env: ManagerBasedRlEnv, apply_sim2real: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
  rt = _get_runtime(env)
  ep = env.episode_length_buf
  if apply_sim2real:
    if (
      rt.cache_ep_len is not None
      and rt.cached_left is not None
      and torch.equal(rt.cache_ep_len, ep)
    ):
      return rt.cached_left, rt.cached_right
  elif (
    rt.clean_cache_ep_len is not None
    and rt.cached_clean_left is not None
    and torch.equal(rt.clean_cache_ep_len, ep)
  ):
    return rt.cached_clean_left, rt.cached_clean_right

  left_f, right_f = _clean_force_grids(env)
  start = _episode_start_mask(env)

  if apply_sim2real:
    _resample_episode_augments(env, rt)
    assert rt.foot_gain_left is not None and rt.foot_gain_right is not None
    assert rt.gain_left is not None and rt.gain_right is not None
    left_f = _apply_gain(left_f, rt.foot_gain_left, rt.gain_left)
    right_f = _apply_gain(right_f, rt.foot_gain_right, rt.gain_right)

    left_f = _apply_hysteresis(
      left_f,
      rt.hyst_left,
      rt.load_tau_l,  # type: ignore[arg-type]
      rt.unload_tau_l,  # type: ignore[arg-type]
      rt.control_dt,
      start,
    )
    right_f = _apply_hysteresis(
      right_f,
      rt.hyst_right,
      rt.load_tau_r,  # type: ignore[arg-type]
      rt.unload_tau_r,  # type: ignore[arg-type]
      rt.control_dt,
      start,
    )
    rt.hyst_left, rt.hyst_right = left_f, right_f

    left_f, right_f, rt.zoh_phase, emit = _apply_zoh_pair(
      left_f,
      right_f,
      rt.zoh_left,
      rt.zoh_right,
      rt.zoh_period,  # type: ignore[arg-type]
      rt.zoh_phase,  # type: ignore[arg-type]
      start,
    )
    rt.zoh_left, rt.zoh_right = left_f, right_f
    rt.packet_emitted = emit.clone()
    rt.packet_ep = (ep.clone() if rt.packet_ep is None
                    else torch.where(emit, ep, rt.packet_ep))

    if env.cfg.pressure_mode == "continuous":
      sampled_left = left_f.clamp_max(PRESSURE_MAX_FORCE_N)
      sampled_right = right_f.clamp_max(PRESSURE_MAX_FORCE_N)
    else:
      _refresh_level_noise(env, rt, start, emit)
      assert rt.noise_left is not None and rt.noise_right is not None
      sampled_left = _apply_level_noise(
        quantize_pressure_to_levels(left_f), rt.noise_left
      )
      sampled_right = _apply_level_noise(
        quantize_pressure_to_levels(right_f), rt.noise_right
      )
    assert rt.dead_left is not None and rt.dead_right is not None
    sampled_left = _apply_dead(sampled_left, rt.dead_left)
    sampled_right = _apply_dead(sampled_right, rt.dead_right)
    assert rt.modality_dropout is not None
    sampled_left = _apply_dead(
      sampled_left, rt.modality_dropout.view(-1, 1, 1)
    )
    sampled_right = _apply_dead(
      sampled_right, rt.modality_dropout.view(-1, 1, 1)
    )
    if rt.output_left is None or rt.output_right is None:
      left, right = sampled_left, sampled_right
    else:
      left = torch.where(emit.view(-1, 1, 1), sampled_left, rt.output_left)
      right = torch.where(emit.view(-1, 1, 1), sampled_right, rt.output_right)
    left = _merge_start(start, sampled_left, left)
    right = _merge_start(start, sampled_right, right)
    rt.output_left, rt.output_right = left, right
    rt.cache_ep_len = ep.clone()
    rt.cached_left, rt.cached_right = left, right
  else:
    if env.cfg.pressure_mode == "continuous":
      left = left_f.clamp_max(PRESSURE_MAX_FORCE_N)
      right = right_f.clamp_max(PRESSURE_MAX_FORCE_N)
    else:
      left = quantize_pressure_to_levels(left_f)
      right = quantize_pressure_to_levels(right_f)
    rt.clean_cache_ep_len = ep.clone()
    rt.cached_clean_left, rt.cached_clean_right = left, right

  return left, right


def foot_pressure_raw(
  env: ManagerBasedRlEnv, apply_sim2real: bool = True
) -> torch.Tensor:
  left, right = foot_pressure_grids(env, apply_sim2real=apply_sim2real)
  return torch.cat(
    [left.reshape(env.num_envs, -1), right.reshape(env.num_envs, -1)], dim=-1
  )


def foot_pressure_raw_privileged(env: ManagerBasedRlEnv) -> torch.Tensor:
  return foot_pressure_raw(env, apply_sim2real=False)


def foot_pressure_step_features(
  env: ManagerBasedRlEnv, apply_sim2real: bool = True
) -> torch.Tensor:
  left, right = foot_pressure_grids(env, apply_sim2real=apply_sim2real)
  valid = _valid_mask(left.device, left.dtype).bool()
  left_f = torch.where(valid, left.clamp_min(0.0), torch.zeros_like(left))
  right_f = torch.where(valid, right.clamp_min(0.0), torch.zeros_like(right))
  pressure_part = pressure_only_step_features(left_f, right_f, env.cfg.pressure_mode)
  proprio = terrain_proprio_features(env)
  feats = torch.cat([pressure_part, proprio], dim=-1)
  if feats.shape[-1] < PRESSURE_STEP_FEATURE_DIM:
    pad = torch.zeros(
      feats.shape[0],
      PRESSURE_STEP_FEATURE_DIM - feats.shape[-1],
      device=feats.device,
      dtype=feats.dtype,
    )
    feats = torch.cat([feats, pad], dim=-1)
  return feats[..., :PRESSURE_STEP_FEATURE_DIM]


def foot_pressure_hist_flat(
  env: ManagerBasedRlEnv, apply_sim2real: bool = True
) -> torch.Tensor:
  rt = _get_runtime(env)
  ep = env.episode_length_buf
  if (
    rt.hist_cache_ep_len is not None
    and rt.cached_hist_flat is not None
    and torch.equal(rt.hist_cache_ep_len, ep)
  ):
    return rt.cached_hist_flat

  step = foot_pressure_step_features(env, apply_sim2real=apply_sim2real)
  b, f = step.shape
  start = _episode_start_mask(env)
  dense_len = PRESSURE_DENSE_HISTORY_LEN

  if rt.dense_hist is None or rt.dense_hist.shape[0] != b:
    rt.dense_hist = step.unsqueeze(1).expand(b, dense_len, f).clone()
  else:
    rolled = torch.roll(rt.dense_hist, shifts=-1, dims=1)
    rolled[:, -1, :] = step
    fresh = step.unsqueeze(1).expand(b, dense_len, f).clone()
    rt.dense_hist = _merge_start(start, fresh, rolled)

  sampled = sample_sparse_pressure_history(rt.dense_hist, PRESSURE_HISTORY_LEN)
  flat = sampled.reshape(b, -1)
  rt.hist_cache_ep_len = ep.clone()
  rt.cached_hist_flat = flat
  return flat
