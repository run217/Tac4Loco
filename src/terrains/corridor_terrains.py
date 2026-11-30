"""Generate terrain geometry and spawn origins from corridor parameters."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeometry,
  TerrainOutput,
)
from mjlab.terrains.utils import make_plane


def _quat_wxyz_from_euler_xyz(
  roll: float, pitch: float, yaw: float
) -> np.ndarray:
  cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
  cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
  cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
  return np.array(
    [
      cr * cp * cy + sr * sp * sy,
      sr * cp * cy - cr * sp * sy,
      cr * sp * cy + sr * cp * sy,
      cr * cp * sy - sr * sp * cy,
    ],
    dtype=np.float64,
  )


def _add_box(
  body: mujoco.MjsBody,
  *,
  pos: tuple[float, float, float],
  size: tuple[float, float, float],
  euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
  friction: tuple[float, float, float] = (1.0, 0.005, 0.0001),
  contype: int = 1,
  conaffinity: int = 1,
  rgba: tuple[float, float, float, float] | None = None,
) -> mujoco.MjsGeom:
  geom = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=size,
    pos=pos,
  )
  geom.quat = _quat_wxyz_from_euler_xyz(*euler)
  geom.friction = friction
  geom.contype = contype
  geom.conaffinity = conaffinity
  if rgba is not None:
    geom.rgba = rgba
  return geom


def _gray(height: float) -> tuple[float, float, float, float]:
  c = float(np.clip(0.35 + 0.15 * height, 0.2, 0.8))
  return (c, c, c, 1.0)


TRENCH_BOUNDARY_THICKNESS = 0.50
TRENCH_BOUNDARY_INSET = 0.12
TRENCH_CHANNEL_HALF = 0.95

ELEVATED_ASSIST_BAN_HALF = 2.0 * TRENCH_CHANNEL_HALF
ELEVATED_RUNWAY_HALF = ELEVATED_ASSIST_BAN_HALF
PUNISH_WALL_ENTRANCE_OVERHANG = 2.5
CORRIDOR_WALL_Y0 = 0.2
CORRIDOR_WALL_Y1_MARGIN = 0.2


def corridor_protect_wall_y_patch(
  size_y: float,
  *,
  wall_end_y: float | None = None,
) -> tuple[float, float]:
  y1_src = float(size_y if wall_end_y is None else wall_end_y)
  return float(CORRIDOR_WALL_Y0), float(max(y1_src - CORRIDOR_WALL_Y1_MARGIN, 1.0))


def compute_corridor_wall_y_rel_origin(
  size_y: float,
  spawn_y: float,
  *,
  wall_end_y: float | None = None,
  overhang: float = PUNISH_WALL_ENTRANCE_OVERHANG,
) -> tuple[tuple[float, float], tuple[float, float]]:
  py0, py1 = corridor_protect_wall_y_patch(size_y, wall_end_y=wall_end_y)
  uy0 = float(py0) - float(overhang)
  oy = float(spawn_y)
  return (float(py0) - oy, float(py1) - oy), (uy0 - oy, float(py1) - oy)

ELEVATED_BOUNDARY_THICKNESS = 0.15
ELEVATED_BOUNDARY_Z_BOTTOM = -0.20
ELEVATED_BOUNDARY_HEIGHT = 2.40
ELEVATED_EDGE_MARGIN = 0.5 * ELEVATED_BOUNDARY_THICKNESS
PROTECT_WALL_COLOR = (0.55, 0.22, 0.18, 0.9)
PUNISH_WALL_COLOR = (0.85, 0.55, 0.15, 0.55)
ELEVATED_OUTER_WALL_COLOR = PROTECT_WALL_COLOR
ELEVATED_ASSIST_WALL_COLOR = PUNISH_WALL_COLOR


def elevated_platform_half_x(size_x: float | None = None) -> float:
  if size_x is None:
    return float(ELEVATED_ASSIST_BAN_HALF)
  return max(float(size_x) * 0.5 - 0.02, 1.5)


def trench_soft_ban_half_x(
  channel_half: float = TRENCH_CHANNEL_HALF,
  inset: float = TRENCH_BOUNDARY_INSET,
) -> float:
  return float(channel_half) - float(inset)


def trench_punish_wall_half_x(
  channel_half: float = TRENCH_CHANNEL_HALF,
  inset: float = TRENCH_BOUNDARY_INSET,
  thickness: float = TRENCH_BOUNDARY_THICKNESS,
) -> float:
  return trench_soft_ban_half_x(channel_half, inset) + 0.5 * float(thickness)


def elevated_wall_centerline_half_x(
  ban_half_x: float,
  thickness: float = ELEVATED_BOUNDARY_THICKNESS,
) -> float:
  return float(ban_half_x) + 0.5 * float(thickness)


def _add_corridor_side_walls(
  body: mujoco.MjsBody,
  *,
  cx: float,
  hx: float,
  y0: float,
  y1: float,
  color: tuple[float, float, float, float],
  thickness: float = ELEVATED_BOUNDARY_THICKNESS,
) -> list[TerrainGeometry]:
  half_len = 0.5 * (y1 - y0)
  if half_len < 0.3:
    return []
  mid_y = 0.5 * (y0 + y1)
  thick = float(thickness)
  z_bot = ELEVATED_BOUNDARY_Z_BOTTOM
  hz = ELEVATED_BOUNDARY_HEIGHT * 0.5
  z_c = z_bot + hz
  geoms: list[TerrainGeometry] = []
  for sign in (-1.0, 1.0):
    x = cx + sign * hx
    geoms.append(
      TerrainGeometry(
        geom=_add_box(
          body,
          pos=(x, mid_y, z_c),
          size=(thick * 0.5, half_len, hz),
          contype=0,
          conaffinity=0,
          rgba=color,
        ),
        color=color,
      )
    )
  return geoms


def _add_dual_corridor_walls(
  body: mujoco.MjsBody,
  *,
  cx: float,
  protect_hx: float,
  punish_hx: float,
  y0: float,
  y1: float,
  protect_thickness: float = ELEVATED_BOUNDARY_THICKNESS,
  punish_thickness: float = ELEVATED_BOUNDARY_THICKNESS,
  punish_entrance_overhang: float = PUNISH_WALL_ENTRANCE_OVERHANG,
) -> list[TerrainGeometry]:
  geoms: list[TerrainGeometry] = []
  geoms.extend(
    _add_corridor_side_walls(
      body,
      cx=cx,
      hx=protect_hx,
      y0=y0,
      y1=y1,
      color=PROTECT_WALL_COLOR,
      thickness=protect_thickness,
    )
  )
  punish_y0 = float(y0) - float(punish_entrance_overhang)
  geoms.extend(
    _add_corridor_side_walls(
      body,
      cx=cx,
      hx=punish_hx,
      y0=punish_y0,
      y1=y1,
      color=PUNISH_WALL_COLOR,
      thickness=punish_thickness,
    )
  )
  return geoms


def _add_trench_surround_flats(
  body: mujoco.MjsBody,
  *,
  size: tuple[float, float],
  cx: float,
  channel_half: float,
  entrance_y: float,
  exit_y: float,
  friction: tuple[float, float, float],
) -> list[TerrainGeometry]:
  geoms: list[TerrainGeometry] = []
  sx, sy = size
  for x_center, half_x in (
    (0.5 * (cx - channel_half), 0.5 * (cx - channel_half)),
    (0.5 * (cx + channel_half + sx), 0.5 * (sx - (cx + channel_half))),
  ):
    if half_x < 0.05:
      continue
    geoms.append(
      TerrainGeometry(
        geom=_add_box(
          body,
          pos=(x_center, sy * 0.5, -0.05),
          size=(half_x, sy * 0.5, 0.05),
          friction=friction,
        ),
        color=(0.45, 0.45, 0.45, 1.0),
      )
    )
  for y_center, half_y in (
    (entrance_y * 0.5, entrance_y * 0.5),
    (0.5 * (exit_y + sy), 0.5 * (sy - exit_y)),
  ):
    if half_y < 0.05:
      continue
    geoms.append(
      TerrainGeometry(
        geom=_add_box(
          body,
          pos=(cx, y_center, -0.05),
          size=(sx * 0.5 - 0.02, half_y, 0.05),
          friction=friction,
        ),
        color=(0.5, 0.5, 0.5, 1.0),
      )
    )
  return geoms

def trench_end_spawn_offsets(
  *,
  size_y: float,
  entrance_y: float,
  spawn_inside_offset: float,
  origin_y: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
  exit_y = float(size_y) - float(entrance_y)
  start_y = float(entrance_y) + float(spawn_inside_offset)
  end_y = float(exit_y) - float(spawn_inside_offset)
  oy = float(origin_y)
  return (
    (0.0, float(start_y - oy), 0.0),
    (0.0, float(end_y - oy), 0.0),
  )


@dataclass(kw_only=True)
class BoxVTrenchTerrainCfg(SubTerrainCfg):

  wall_half_width: float = 0.5
  wall_half_thickness: float = 0.1
  wall_x_offset: float = 0.389
  wall_pitch: float = 0.43
  wall_z: float = 0.1
  entrance_y: float = 1.0
  spawn_z: float = 0.07
  spawn_inside_offset: float = 0.35
  channel_half: float = TRENCH_CHANNEL_HALF
  friction: tuple[float, float, float] = (1.0, 0.005, 0.0001)

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del difficulty, rng
    body = spec.body("terrain")
    cx = self.size[0] * 0.5
    cy = self.size[1] * 0.5
    exit_y = self.size[1] - self.entrance_y
    geoms: list[TerrainGeometry] = _add_trench_surround_flats(
      body,
      size=self.size,
      cx=cx,
      channel_half=self.channel_half,
      entrance_y=self.entrance_y,
      exit_y=exit_y,
      friction=self.friction,
    )
    half_len = max(0.5 * (exit_y - self.entrance_y), 1.0)
    v_size = (self.wall_half_width, half_len, self.wall_half_thickness)
    geoms.extend(
      [
        TerrainGeometry(
          geom=_add_box(
            body,
            pos=(cx - self.wall_x_offset, cy, self.wall_z),
            size=v_size,
            euler=(0.0, self.wall_pitch, 0.0),
            friction=self.friction,
          ),
          color=_gray(0.2),
        ),
        TerrainGeometry(
          geom=_add_box(
            body,
            pos=(cx + self.wall_x_offset, cy, self.wall_z),
            size=v_size,
            euler=(0.0, -self.wall_pitch, 0.0),
            friction=self.friction,
          ),
          color=_gray(0.2),
        ),
      ]
    )
    ch_hx = trench_punish_wall_half_x(self.channel_half)
    wall_y0, wall_y1 = corridor_protect_wall_y_patch(self.size[1])
    geoms.extend(
      _add_dual_corridor_walls(
        body,
        cx=cx,
        protect_hx=ch_hx,
        punish_hx=ch_hx,
        y0=wall_y0,
        y1=wall_y1,
        protect_thickness=TRENCH_BOUNDARY_THICKNESS,
        punish_thickness=TRENCH_BOUNDARY_THICKNESS,
      )
    )
    spawn_y = self.spawn_origin_y()
    origin = np.array([cx, spawn_y, self.spawn_z], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geoms)

  def spawn_origin_y(self) -> float:
    exit_y = self.size[1] - self.entrance_y
    return float(0.5 * (self.entrance_y + exit_y))

  def end_spawn_offsets(
    self,
  ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    return trench_end_spawn_offsets(
      size_y=self.size[1],
      entrance_y=self.entrance_y,
      spawn_inside_offset=self.spawn_inside_offset,
      origin_y=self.spawn_origin_y(),
    )

  def corridor_wall_y_rel_origin(
    self,
  ) -> tuple[tuple[float, float], tuple[float, float]]:
    return compute_corridor_wall_y_rel_origin(self.size[1], self.spawn_origin_y())


@dataclass(kw_only=True)
class BoxVTrenchSpliceTerrainCfg(SubTerrainCfg):

  entrance_y: float = 1.0
  spawn_z: float = 0.07
  spawn_inside_offset: float = 0.35
  channel_half: float = TRENCH_CHANNEL_HALF
  surround_channel_half: float = 1.20
  friction: tuple[float, float, float] = (1.0, 0.005, 0.0001)

  def spawn_origin_y(self) -> float:
    exit_y = self.size[1] - self.entrance_y
    return float(0.5 * (self.entrance_y + exit_y))

  def end_spawn_offsets(
    self,
  ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    return trench_end_spawn_offsets(
      size_y=self.size[1],
      entrance_y=self.entrance_y,
      spawn_inside_offset=self.spawn_inside_offset,
      origin_y=self.spawn_origin_y(),
    )

  def corridor_wall_y_rel_origin(
    self,
  ) -> tuple[tuple[float, float], tuple[float, float]]:
    return compute_corridor_wall_y_rel_origin(self.size[1], self.spawn_origin_y())

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del difficulty, rng
    body = spec.body("terrain")
    cx = self.size[0] * 0.5
    exit_y = self.size[1] - self.entrance_y
    y0 = self.entrance_y - (-9.0)
    geoms: list[TerrainGeometry] = _add_trench_surround_flats(
      body,
      size=self.size,
      cx=cx,
      channel_half=self.surround_channel_half,
      entrance_y=self.entrance_y,
      exit_y=exit_y,
      friction=self.friction,
    )
    segments = [
      (-0.389, -8.0, -0.03, 0.175, 2.0),
      (-0.389, -4.0, 0.0, 0.26, 2.0),
      (-0.48, 0.0, -0.1, 0.0, 2.0),      
      (-0.48, 4.0, -0.18, -0.175, 2.0),
      (-0.389, 8.0, -0.03, 0.175, 2.0),
      
      (0.389, -7.5, -0.03, -0.175, 2.5),
      (0.389, -2.5, -0.0, -0.26, 2.5),
      (0.48, 2.5, -0.18, 0.175, 2.5),
      (0.48, 7.5, -0.1, 0.0, 2.5),
      
    ]
    for x_off, y_old, z, ey, hy in segments:
      geoms.append(
        TerrainGeometry(
          geom=_add_box(
            body,
            pos=(cx + x_off, y_old + y0, z),
            size=(0.5, hy, 0.1),
            euler=(0.0, ey, 0.0),
            friction=self.friction,
          ),
          color=_gray(0.25),
        )
      )
    ch_hx = trench_punish_wall_half_x(self.channel_half)
    wall_y0, wall_y1 = corridor_protect_wall_y_patch(self.size[1])
    geoms.extend(
      _add_dual_corridor_walls(
        body,
        cx=cx,
        protect_hx=ch_hx,
        punish_hx=ch_hx,
        y0=wall_y0,
        y1=wall_y1,
        protect_thickness=TRENCH_BOUNDARY_THICKNESS,
        punish_thickness=TRENCH_BOUNDARY_THICKNESS,
      )
    )
    spawn_y = self.spawn_origin_y()
    origin = np.array([cx, spawn_y, self.spawn_z], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geoms)


@dataclass(kw_only=True)
class BoxSlopeCorridorTerrainCfg(SubTerrainCfg):

  entrance_y: float = 1.0
  spawn_z: float = -0.15
  z_shift: float = 1.5
  end_pad_len: float = 5.0
  mid_flat_len: float = 1.5
  mid_flat_underlap: float = 1.0
  assist_ban_half_x: float = TRENCH_CHANNEL_HALF
  side_wall_height: float = 1.0
  side_wall_thickness: float = 0.15
  box_half_z: float = 0.1
  friction: tuple[float, float, float] = (1.0, 0.005, 0.0001)
  segments: tuple[tuple[float, float, float, float], ...] = (
    (-8.0, -0.9, 0.26, 2.5),
    (-3.75, -1.0, -0.34, 2.0),
    (-0.05, -1.06, 0.34, 2.0),
    (4.0, -1.0, -0.26, 2.3),
  )

  def _y0(self) -> float:
    return self.entrance_y - (-9.0)

  def _pad_len(self) -> float:
    return min(self.end_pad_len, self.size[1] * 0.28)

  def spawn_origin_y(self) -> float:
    return float(min(self._pad_len() * 0.25, 1.2))

  def corridor_wall_y_rel_origin(
    self,
  ) -> tuple[tuple[float, float], tuple[float, float]]:
    return compute_corridor_wall_y_rel_origin(self.size[1], self.spawn_origin_y())

  def _platform_half_x(self) -> float:
    return elevated_platform_half_x(self.size[0])

  def _layout(
    self,
  ) -> tuple[
    list[tuple[float, float, float, float]],
    float,
    float,
    float,
  ]:
    if len(self.segments) < 4:
      raise ValueError("slope corridor expects 4 segments (2 pyramids)")
    y0 = self._y0()
    p1 = self.segments[:2]
    p2 = self.segments[2:4]
    p1_end = max((y_old + y0) + hy for y_old, _z, _ex, hy in p1)
    p2_start = min((y_old + y0) - hy for y_old, _z, _ex, hy in p2)
    y_shift = self.mid_flat_len - (p2_start - p1_end)
    mid_y0 = p1_end
    mid_y1 = p1_end + self.mid_flat_len
    placed: list[tuple[float, float, float, float]] = [
      (y_old + y0, z_old, ex, hy) for y_old, z_old, ex, hy in p1
    ]
    placed.extend(
      (y_old + y0 + y_shift, z_old, ex, hy) for y_old, z_old, ex, hy in p2
    )
    return placed, mid_y0, mid_y1, y_shift

  def elevated_spawn_offsets(
    self,
  ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    spawn_y = self.spawn_origin_y()
    placed, mid_y0, mid_y1, _y_shift = self._layout()
    surface_z = 0.0
    hz = self.box_half_z
    for y_c, z_old, _ex, hy in placed:
      if (spawn_y >= y_c - hy) and (spawn_y <= y_c + hy):
        surface_z = max(surface_z, z_old + self.z_shift + hz)
    origin_z = surface_z + self.spawn_z
    z_off = float(0.0 + self.spawn_z - origin_z)
    mid_flat_y = 0.5 * (mid_y0 + mid_y1)
    exit_y = self.size[1] - spawn_y
    return (
      (0.0, float(mid_flat_y - spawn_y), z_off),
      (0.0, float(exit_y - spawn_y), z_off),
    )

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del difficulty, rng
    body = spec.body("terrain")
    cx = self.size[0] * 0.5
    hx = self._platform_half_x()
    pad = self._pad_len()
    placed, mid_y0, mid_y1, _y_shift = self._layout()
    geoms: list[TerrainGeometry] = []

    geoms.append(
      TerrainGeometry(
        geom=_add_box(
          body,
          pos=(cx, pad * 0.5, -0.05),
          size=(hx, pad * 0.5, 0.05),
          friction=self.friction,
        ),
        color=(0.5, 0.5, 0.5, 1.0),
      )
    )
    geoms.append(
      TerrainGeometry(
        geom=_add_box(
          body,
          pos=(cx, self.size[1] - pad * 0.5, -0.05),
          size=(hx, pad * 0.5, 0.05),
          friction=self.friction,
        ),
        color=(0.5, 0.5, 0.5, 1.0),
      )
    )

    under = max(self.mid_flat_underlap, 0.0)
    flat_y0 = mid_y0 - under
    flat_y1 = mid_y1 + under
    mid_len = flat_y1 - flat_y0
    if mid_len > 1e-6:
      geoms.append(
        TerrainGeometry(
          geom=_add_box(
            body,
            pos=(cx, 0.5 * (flat_y0 + flat_y1), -0.05),
            size=(hx, 0.5 * mid_len, 0.05),
            friction=self.friction,
          ),
          color=(0.5, 0.5, 0.5, 1.0),
        )
      )

    for y_c, z_old, ex, hy in placed:
      z_c = z_old + self.z_shift
      geoms.append(
        TerrainGeometry(
          geom=_add_box(
            body,
            pos=(cx, y_c, z_c),
            size=(hx, hy, self.box_half_z),
            euler=(ex, 0.0, 0.0),
            friction=self.friction,
          ),
          color=_gray(z_c),
        )
      )

    wall_y0, wall_y1 = corridor_protect_wall_y_patch(self.size[1])
    geoms.extend(
      _add_dual_corridor_walls(
        body,
        cx=cx,
        protect_hx=elevated_wall_centerline_half_x(hx),
        punish_hx=elevated_wall_centerline_half_x(float(self.assist_ban_half_x)),
        y0=wall_y0,
        y1=wall_y1,
      )
    )

    spawn_y = self.spawn_origin_y()
    surface_z = 0.0
    for y_c, z_old, _ex, hy in placed:
      if (spawn_y >= y_c - hy) and (spawn_y <= y_c + hy):
        surface_z = max(surface_z, z_old + self.z_shift + self.box_half_z)
    origin = np.array(
      [cx, spawn_y, surface_z + self.spawn_z], dtype=np.float64
    )
    return TerrainOutput(origin=origin, geometries=geoms)


def _fixed_step_depths(
  n_steps: int,
  *,
  default: float = 0.30,
  deep: float = 0.50,
  n_deep: int = 10,
  seed: int = 20260720,
) -> tuple[float, ...]:
  rng = np.random.default_rng(seed)
  depths = np.full(n_steps, default, dtype=np.float64)
  n_deep = min(n_deep, n_steps)
  if n_deep > 0:
    depths[rng.choice(n_steps, size=n_deep, replace=False)] = deep
  return tuple(float(d) for d in depths)


_STEP_HS = 0.05
_STEP_HL = 0.10
_STEP_HEIGHT_DELTAS: tuple[float, ...] = (
  *((_STEP_HS,) * 6),
  *((_STEP_HL,) * 5),
  *((_STEP_HS,) * 6),
  *((_STEP_HL,) * 5),
  *((_STEP_HL,) * 6),
  *((_STEP_HS,) * 5),
  *((_STEP_HL,) * 6),
  *((_STEP_HS,) * 5),
)
_STEP_DEPTHS: tuple[float, ...] = _fixed_step_depths(len(_STEP_HEIGHT_DELTAS))


@dataclass(kw_only=True)
class BoxStepCorridorTerrainCfg(SubTerrainCfg):

  step_height_small: float = _STEP_HS
  step_height_large: float = _STEP_HL
  step_depths: tuple[float, ...] = _STEP_DEPTHS
  entrance_y: float = 1.0
  spawn_z: float = 0.0
  platform_length: float = 1.2
  small_crest_len: float = 1.5
  mid_flat_len: float = 1.5
  assist_ban_half_x: float = 0.35
  friction: tuple[float, float, float] = (1.0, 0.005, 0.0001)

  def spawn_origin_y(self) -> float:
    return float(min(self.entrance_y, self.platform_length * 0.5))

  def corridor_wall_y_rel_origin(
    self,
  ) -> tuple[tuple[float, float], tuple[float, float]]:
    return compute_corridor_wall_y_rel_origin(self.size[1], self.spawn_origin_y())

  def _platform_half_x(self) -> float:
    return elevated_platform_half_x(self.size[0])

  def elevated_spawn_offsets(
    self,
  ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    hs = self.step_height_small
    hl = self.step_height_large
    height_deltas = (
      *((hs,) * 6),
      *((hl,) * 5),
      *((hs,) * 6),
      *((hl,) * 5),
      *((hl,) * 6),
      *((hs,) * 5),
      *((hl,) * 6),
      *((hs,) * 5),
    )
    depths = self.step_depths
    n_half = 11
    origin_y = min(self.entrance_y, self.platform_length * 0.5)
    origin_z = self.spawn_z
    y = self.platform_length
    z = 0.0
    for dh, depth in zip(height_deltas[0:n_half], depths[0:n_half], strict=True):
      z += dh
      y += depth
    y += self.small_crest_len
    for dh, depth in zip(
      tuple(-d for d in height_deltas[n_half : 2 * n_half]),
      depths[n_half : 2 * n_half],
      strict=True,
    ):
      z += dh
      y += depth
    mid_flat_y = y + self.mid_flat_len * 0.5
    exit_y = self.size[1] - origin_y
    z_off = float(0.0 - origin_z)
    return (
      (0.0, float(mid_flat_y - origin_y), z_off),
      (0.0, float(exit_y - origin_y), z_off),
    )

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del difficulty, rng
    body = spec.body("terrain")
    cx = self.size[0] * 0.5
    hx = self._platform_half_x()
    geoms: list[TerrainGeometry] = []
    hs = self.step_height_small
    hl = self.step_height_large
    height_deltas = (
      *((hs,) * 6),
      *((hl,) * 5),
      *((hs,) * 6),
      *((hl,) * 5),
      *((hl,) * 6),
      *((hs,) * 5),
      *((hl,) * 6),
      *((hs,) * 5),
    )
    depths = self.step_depths
    if len(depths) != len(height_deltas):
      raise ValueError(
        f"step_depths length {len(depths)} != n_steps {len(height_deltas)}"
      )

    def add_flat(y0: float, length: float, z_top: float = 0.0) -> float:
      hy = length * 0.5
      top = max(z_top, 0.02)
      geoms.append(
        TerrainGeometry(
          geom=_add_box(
            body,
            pos=(cx, y0 + hy, top * 0.5 - 0.05),
            size=(hx, hy, top * 0.5 + 0.05),
            friction=self.friction,
          ),
          color=_gray(z_top),
        )
      )
      return y0 + length

    def add_run(
      y0: float,
      z0: float,
      deltas: tuple[float, ...],
      run_depths: tuple[float, ...],
    ) -> tuple[float, float]:
      y = y0
      z = z0
      for dh, depth in zip(deltas, run_depths, strict=True):
        z += dh
        top = max(z, 0.02)
        geoms.append(
          TerrainGeometry(
            geom=_add_box(
              body,
              pos=(cx, y + depth * 0.5, top * 0.5 - 0.05),
              size=(hx, depth * 0.5, top * 0.5 + 0.05),
              friction=self.friction,
            ),
            color=_gray(z),
          )
        )
        y += depth
      return y, z

    n_half = 11
    small_up = height_deltas[0:n_half]
    small_dn = tuple(-d for d in height_deltas[n_half : 2 * n_half])
    large_up = height_deltas[2 * n_half : 3 * n_half]
    large_dn = tuple(-d for d in height_deltas[3 * n_half : 4 * n_half])
    d0 = depths[0:n_half]
    d1 = depths[n_half : 2 * n_half]
    d2 = depths[2 * n_half : 3 * n_half]
    d3 = depths[3 * n_half : 4 * n_half]

    y = 0.0
    y = add_flat(y, self.platform_length, 0.0)
    y, z = add_run(y, 0.0, small_up, d0)
    y = add_flat(y, self.small_crest_len, z)
    y, z = add_run(y, z, small_dn, d1)
    y = add_flat(y, self.mid_flat_len, 0.0)
    y, z = add_run(y, 0.0, large_up, d2)
    y, z = add_run(y, z, large_dn, d3)
    y = add_flat(y, max(self.size[1] - y, 0.5), 0.0)

    wall_y0, wall_y1 = corridor_protect_wall_y_patch(self.size[1])
    geoms.extend(
      _add_dual_corridor_walls(
        body,
        cx=cx,
        protect_hx=elevated_wall_centerline_half_x(hx),
        punish_hx=elevated_wall_centerline_half_x(float(self.assist_ban_half_x)),
        y0=wall_y0,
        y1=wall_y1,
      )
    )

    origin = np.array(
      [cx, self.spawn_origin_y(), self.spawn_z],
      dtype=np.float64,
    )
    return TerrainOutput(origin=origin, geometries=geoms)


@dataclass(kw_only=True)
class BoxScatteredObstacleTerrainCfg(SubTerrainCfg):

  num_boxes: int = 36
  num_slopes: int = 24
  min_box_size: float = 0.5
  max_box_size: float = 6.0
  height_range: tuple[float, float] = (0.02, 0.15)
  slope_thickness_range: tuple[float, float] = (0.25, 0.55)
  slope_rise_range: tuple[float, float] = (0.03, 0.15)
  edge_border: float = 0.4
  spawn_clear_radius: float = 1.5
  yaw_range: tuple[float, float] = (-float(np.pi), float(np.pi))
  friction: tuple[float, float, float] = (1.0, 0.005, 0.0001)
  max_surface_height: float = 0.15

  def _box_clears_spawn(
    self, x: float, y: float, width: float, length: float, cx: float, cy: float
  ) -> bool:
    reach = float(np.hypot(0.5 * width, 0.5 * length))
    return float(np.hypot(x - cx, y - cy)) >= float(self.spawn_clear_radius) + reach

  def _sample_box_size(self, rng: np.random.Generator) -> tuple[float, float]:
    width = float(np.exp(rng.uniform(np.log(self.min_box_size), np.log(self.max_box_size))))
    length = float(np.exp(rng.uniform(np.log(self.min_box_size), np.log(self.max_box_size))))
    return width, length

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del difficulty
    body = spec.body("terrain")
    sx, sy = self.size
    cx, cy = sx * 0.5, sy * 0.5
    geoms: list[TerrainGeometry] = []
    geoms.extend(
      TerrainGeometry(geom=geom, color=(0.45, 0.45, 0.45, 1.0))
      for geom in make_plane(body, self.size, 0.0, center_zero=False)
    )

    total = int(self.num_boxes + self.num_slopes)
    n_x = int(np.ceil(np.sqrt(total * sx / sy)))
    n_y = int(np.ceil(total / max(n_x, 1)))
    xs = np.linspace(self.edge_border, sx - self.edge_border, n_x)
    ys = np.linspace(self.edge_border, sy - self.edge_border, n_y)
    cells = [(float(x), float(y)) for y in ys for x in xs]
    rng.shuffle(cells)
    cell_w = (sx - 2 * self.edge_border) / max(n_x, 1)
    cell_h = (sy - 2 * self.edge_border) / max(n_y, 1)

    placements: list[tuple[float, float, float, float]] = []
    for x0, y0 in cells:
      if len(placements) >= total:
        break
      for _ in range(12):
        x = float(
          np.clip(
            x0 + rng.uniform(-0.4, 0.4) * cell_w,
            self.edge_border,
            sx - self.edge_border,
          )
        )
        y = float(
          np.clip(
            y0 + rng.uniform(-0.4, 0.4) * cell_h,
            self.edge_border,
            sy - self.edge_border,
          )
        )
        width, length = self._sample_box_size(rng)
        if self._box_clears_spawn(x, y, width, length, cx, cy):
          placements.append((x, y, width, length))
          break
    attempts = 0
    while len(placements) < total and attempts < total * 80:
      attempts += 1
      x = float(rng.uniform(self.edge_border, sx - self.edge_border))
      y = float(rng.uniform(self.edge_border, sy - self.edge_border))
      width, length = self._sample_box_size(rng)
      if self._box_clears_spawn(x, y, width, length, cx, cy):
        placements.append((x, y, width, length))

    rng.shuffle(placements)
    flat_placements = placements[: self.num_boxes]
    slope_placements = placements[
      self.num_boxes : self.num_boxes + self.num_slopes
    ]

    h_lo, h_hi = self.height_range
    h_hi = min(float(h_hi), float(self.max_surface_height))
    r_lo, r_hi = self.slope_rise_range
    r_hi = min(float(r_hi), float(self.max_surface_height))
    max_h = float(self.max_surface_height)

    for x, y, width, length in flat_placements:
      height = float(rng.uniform(h_lo, h_hi))
      yaw = float(rng.uniform(*self.yaw_range))
      geom = _add_box(
        body,
        pos=(x, y, 0.5 * height),
        size=(0.5 * width, 0.5 * length, 0.5 * height),
        euler=(0.0, 0.0, yaw),
        friction=self.friction,
        rgba=(0.30, 0.43, 0.55, 1.0),
      )
      geoms.append(TerrainGeometry(geom=geom, color=(0.30, 0.43, 0.55, 1.0)))

    for x, y, width, length in slope_placements:
      thickness = float(rng.uniform(*self.slope_thickness_range))
      hx, hy, hz = 0.5 * width, 0.5 * length, 0.5 * thickness
      rise = float(rng.uniform(r_lo, r_hi))
      use_roll = bool(rng.integers(0, 2))
      half_span = hy if use_roll else hx
      sin_a = float(np.clip(rise / (2.0 * max(half_span, 1e-6)), 0.0, 0.99))
      angle = float(np.arcsin(sin_a))
      if bool(rng.integers(0, 2)):
        angle = -angle
      roll, pitch = (angle, 0.0) if use_roll else (0.0, angle)
      cos_a = float(np.cos(angle))
      z_center = half_span * abs(sin_a) - hz * cos_a
      if use_roll:
        z_max = z_center + hy * abs(np.sin(angle)) + hz * abs(np.cos(angle))
      else:
        z_max = z_center + hx * abs(np.sin(angle)) + hz * abs(np.cos(angle))
      if z_max > max_h + 1e-6:
        z_center -= float(z_max - max_h)
      geom = _add_box(
        body,
        pos=(x, y, z_center),
        size=(hx, hy, hz),
        euler=(roll, pitch, 0.0),
        friction=self.friction,
        rgba=(0.42, 0.32, 0.18, 1.0),
      )
      geoms.append(TerrainGeometry(geom=geom, color=(0.42, 0.32, 0.18, 1.0)))

    origin = np.array([cx, cy, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geoms)
