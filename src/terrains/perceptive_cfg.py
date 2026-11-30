"""Build a mixed terrain grid from a curriculum stage and grid dimensions."""

from __future__ import annotations

from collections import Counter
from typing import Literal

import numpy as np

from mjlab.terrains import BoxFlatTerrainCfg, HfRandomUniformTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGenerator, TerrainGeneratorCfg

from src.terrains.corridor_terrains import (
  BoxScatteredObstacleTerrainCfg,
  BoxSlopeCorridorTerrainCfg,
  BoxStepCorridorTerrainCfg,
  BoxVTrenchSpliceTerrainCfg,
  BoxVTrenchTerrainCfg,
)

StageName = Literal["stage1", "stage2", "stage3"]

STAGE_PROPORTIONS: dict[StageName, dict[str, float]] = {
  "stage1": {"flat": 3.0, "rough": 2.0},
  "stage2": {
    "rough": 0.5,
    "trench": 1.0,
    "flat": 1.0,
    "slope15": 1.0,
    "rough2": 0.5,
  },
  "stage3": {
    "slope15": 0.5,
    "flat": 1.0,
    "trench": 0.5,
    "trench_splice": 0.5,
    "rough": 0.5,
    "scattered_boxes": 1.0,
  },
}

TRENCH_KINDS = frozenset({"trench", "trench_splice"})
ENTRANCE_SPAWN_KINDS = frozenset(TRENCH_KINDS)
CORRIDOR_KINDS = frozenset({"trench", "trench_splice", "slope15", "step"})
ELEVATED_KINDS = frozenset({"slope15", "step"})
STEP_KINDS = frozenset({"step"})


def _block_column_names(
  proportions: dict[str, float], num_cols: int
) -> list[str]:
  names = list(proportions.keys())
  weights = np.array([proportions[n] for n in names], dtype=np.float64)
  weights /= weights.sum()
  cumsum = np.cumsum(weights)
  out: list[str] = []
  for index in range(num_cols):
    sub_index = int(np.min(np.where(index / num_cols + 0.001 < cumsum)[0]))
    out.append(names[sub_index])
  return out


def _plain_round_robin(block: list[str], order: list[str]) -> list[str]:
  remaining = Counter(block)
  out: list[str] = []
  while remaining:
    progressed = False
    for name in order:
      if remaining[name] > 0:
        out.append(name)
        remaining[name] -= 1
        if remaining[name] == 0:
          del remaining[name]
        progressed = True
    if not progressed:
      break
  return out


def _trench_beside_other_corridor(left: str | None, right: str | None) -> bool:
  for a, b in ((left, right), (right, left)):
    if a is None or b is None:
      continue
    if a in TRENCH_KINDS and b in CORRIDOR_KINDS and b not in TRENCH_KINDS:
      return True
  return False


def _interleave_round_robin(
  block: list[str], order: list[str]
) -> list[str]:
  remaining = Counter(block)
  non_trench_order = [n for n in order if n not in TRENCH_KINDS]
  trench_order = [n for n in order if n in TRENCH_KINDS]
  non_trench_block = [n for n in block if n not in TRENCH_KINDS]
  base = _plain_round_robin(non_trench_block, non_trench_order)

  trenches: list[str] = []
  for name in trench_order:
    trenches.extend([name] * remaining[name])

  for trench in trenches:
    best_i = 0
    best_score = -10**9
    for i in range(len(base) + 1):
      left = base[i - 1] if i > 0 else None
      right = base[i] if i < len(base) else None
      if _trench_beside_other_corridor(left, trench) or _trench_beside_other_corridor(
        trench, right
      ):
        score = -100
      else:
        score = 0
      if left is None or left not in CORRIDOR_KINDS:
        score += 2
      elif left in TRENCH_KINDS:
        score += 1
      if right is None or right not in CORRIDOR_KINDS:
        score += 2
      elif right in TRENCH_KINDS:
        score += 1
      score -= abs(i - len(base) / 2) * 0.01
      if score > best_score:
        best_score = score
        best_i = i
    base.insert(best_i, trench)
  return base


def column_terrain_names(
  proportions: dict[str, float], num_cols: int
) -> list[str]:
  order = list(proportions.keys())
  block = _block_column_names(proportions, num_cols)
  return _interleave_round_robin(block, order)


_ORIG_GENERATE_CURRICULUM = None


class Tac4LocoTerrainGeneratorCfg(TerrainGeneratorCfg):
  """Use the stage-specific column order for Tac4Loco terrains."""


def install_interleaved_curriculum_patch() -> None:
  global _ORIG_GENERATE_CURRICULUM
  if _ORIG_GENERATE_CURRICULUM is not None:
    return
  _ORIG_GENERATE_CURRICULUM = TerrainGenerator._generate_curriculum_terrains

  original = _ORIG_GENERATE_CURRICULUM

  def _generate_curriculum_terrains(self, spec) -> None:
    if not isinstance(self.cfg, Tac4LocoTerrainGeneratorCfg):
      return original(self, spec)
    props = {
      name: float(sub_cfg.proportion)
      for name, sub_cfg in self.cfg.sub_terrains.items()
    }
    col_names = column_terrain_names(props, self.cfg.num_cols)
    sub_cfgs = self.cfg.sub_terrains

    for sub_col in range(self.cfg.num_cols):
      kind = col_names[sub_col]
      sub_cfg = sub_cfgs[kind]
      for sub_row in range(self.cfg.num_rows):
        lower, upper = self.cfg.difficulty_range
        difficulty = (sub_row + self.np_rng.uniform()) / self.cfg.num_rows
        difficulty = lower + (upper - lower) * difficulty
        world_position = self._get_sub_terrain_position(sub_row, sub_col)
        spawn_origin = self._create_terrain_geom(
          spec,
          world_position,
          difficulty,
          sub_cfg,
          sub_row,
          sub_col,
        )
        self.terrain_origins[sub_row, sub_col] = spawn_origin

  TerrainGenerator._generate_curriculum_terrains = _generate_curriculum_terrains




def _rough_cfg(proportion: float) -> HfRandomUniformTerrainCfg:
  return HfRandomUniformTerrainCfg(
    proportion=proportion,
    noise_range=(0.0, 0.15),
    noise_step=0.005,
    downsampled_scale=1.0,
    border_width=0.25,
  )


def _obstacle_rough_cfg(proportion: float) -> HfRandomUniformTerrainCfg:
  return HfRandomUniformTerrainCfg(
    proportion=proportion,
    noise_range=(0.0, 0.15),
    noise_step=0.025,
    horizontal_scale=0.25,
    downsampled_scale=0.25,
    border_width=0.50,
  )


def _sub_terrains(proportions: dict[str, float]) -> dict:
  builders = {
    "flat": lambda p: BoxFlatTerrainCfg(proportion=p),
    "rough": _rough_cfg,
    "rough2": _rough_cfg,
    "obstacle_rough": _obstacle_rough_cfg,
    "scattered_boxes": lambda p: BoxScatteredObstacleTerrainCfg(proportion=p),
    "trench": lambda p: BoxVTrenchTerrainCfg(proportion=p),
    "trench_splice": lambda p: BoxVTrenchSpliceTerrainCfg(proportion=p),
    "slope15": lambda p: BoxSlopeCorridorTerrainCfg(proportion=p),
    "step": lambda p: BoxStepCorridorTerrainCfg(proportion=p),
  }
  subs = {}
  for name, weight in proportions.items():
    if name not in builders:
      raise KeyError(f"Unknown terrain kind: {name}")
    subs[name] = builders[name](weight)
  return subs

def make_perceptive_terrain_cfg(
  stage: StageName = "stage1",
  *,
  num_cols: int = 12,
  num_rows: int = 3,
  size: tuple[float, float] | None = None,
  border_width: float = 5.0,
  proportions: dict[str, float] | None = None,
) -> TerrainGeneratorCfg:
  install_interleaved_curriculum_patch()
  props = proportions or STAGE_PROPORTIONS[stage]
  if size is None:
    size = (
      (16.0, 20.0) if stage in ("stage2", "stage3") else (8.0, 20.0)
    )
  return Tac4LocoTerrainGeneratorCfg(
    seed=42,
    curriculum=True,
    size=size,
    border_width=border_width,
    border_height=1.0,
    num_rows=num_rows,
    num_cols=num_cols,
    color_scheme="height",
    sub_terrains=_sub_terrains(props),
    difficulty_range=(0.0, 1.0),
    add_lights=True,
  )
