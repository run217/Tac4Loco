"""Map proprioception and tactile observations to policy or value predictions."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import MLP, EmpiricalNormalization, HiddenState
from rsl_rl.modules.distribution import Distribution
from rsl_rl.utils import resolve_callable

from src.tasks.velocity.mdp.pressure import (
  PRESSURE_COLS,
  PRESSURE_HISTORY_LEN,
  PRESSURE_ROWS,
  PRESSURE_STEP_FEATURE_DIM,
  TERRAIN_ESTIMATE_DIM,
  valid_pressure_mask,
)

_PRESSURE_RAW_DIM = 2 * PRESSURE_ROWS * PRESSURE_COLS
_PRESSURE_HIST_DIM = PRESSURE_HISTORY_LEN * PRESSURE_STEP_FEATURE_DIM
_TERRAIN_GROUP = "terrain_estimate"


class PressurePatchTokenizer(nn.Module):
  def __init__(self, token_dim: int = 64):
    super().__init__()
    self.conv = nn.Sequential(
      nn.Conv2d(2, 16, kernel_size=3, padding=1),
      nn.SiLU(),
      nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
      nn.SiLU(),
      nn.Conv2d(32, token_dim, kernel_size=3, stride=2, padding=1),
      nn.SiLU(),
    )

  def forward(self, pressure: torch.Tensor) -> torch.Tensor:
    valid = valid_pressure_mask(pressure.device, pressure.dtype).expand_as(pressure)
    force = torch.where(valid.bool(), pressure.clamp_min(0.0), torch.zeros_like(pressure))
    total = force.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    shape = torch.where(total > 1e-6, force / total, torch.zeros_like(force))
    x = torch.stack([shape, valid], dim=1)
    feat = self.conv(x)
    b, c, h, w = feat.shape
    return feat.permute(0, 2, 3, 1).reshape(b, h * w, c)


class PressureCrossAttentionEncoder(nn.Module):
  def __init__(
    self,
    base_obs_dim: int,
    final_latent_dim: int = 32,
    token_dim: int = 64,
    num_heads: int = 4,
    query_hidden_dim: int = 128,
    fusion_hidden_dim: int = 128,
    tokens_per_foot: int = 15,
  ):
    super().__init__()
    self.token_dim = token_dim
    self.num_heads = num_heads
    self.patch_tokenizer = PressurePatchTokenizer(token_dim=token_dim)
    self.query_mlp = nn.Sequential(
      nn.Linear(base_obs_dim, query_hidden_dim),
      nn.SiLU(),
      nn.Linear(query_hidden_dim, token_dim),
    )
    self.q_proj = nn.Linear(token_dim, token_dim)
    self.k_proj = nn.Linear(token_dim, token_dim)
    self.v_proj = nn.Linear(token_dim, token_dim)
    self.attn_out = nn.Linear(token_dim, token_dim)
    self.left_pos = nn.Parameter(torch.randn(1, tokens_per_foot, token_dim) * 0.02)
    self.right_pos = nn.Parameter(torch.randn(1, tokens_per_foot, token_dim) * 0.02)
    self.foot_id = nn.Parameter(torch.randn(2, 1, token_dim) * 0.02)
    self.out = nn.Sequential(
      nn.Linear(token_dim * 3, fusion_hidden_dim),
      nn.SiLU(),
      nn.Linear(fusion_hidden_dim, final_latent_dim),
      nn.Tanh(),
    )
    self.norm_kv = nn.LayerNorm(token_dim)
    self.norm_attn = nn.LayerNorm(token_dim)

  def forward(
    self, base_obs: torch.Tensor, left: torch.Tensor, right: torch.Tensor
  ) -> torch.Tensor:
    left_tokens = self.patch_tokenizer(left)
    right_tokens = self.patch_tokenizer(right)
    b, tl, d = left_tokens.shape
    if tl != self.left_pos.shape[1]:
      left_pos = torch.nn.functional.interpolate(
        self.left_pos.transpose(1, 2), size=tl, mode="linear", align_corners=False
      ).transpose(1, 2)
      right_pos = torch.nn.functional.interpolate(
        self.right_pos.transpose(1, 2),
        size=right_tokens.shape[1],
        mode="linear",
        align_corners=False,
      ).transpose(1, 2)
    else:
      left_pos, right_pos = self.left_pos, self.right_pos
    left_tokens = left_tokens + left_pos + self.foot_id[0:1]
    right_tokens = right_tokens + right_pos + self.foot_id[1:2]
    kv = self.norm_kv(torch.cat([left_tokens, right_tokens], dim=1))
    q = self.query_mlp(base_obs).unsqueeze(1)
    head_dim = self.token_dim // self.num_heads
    qh = self.q_proj(q).view(b, 1, self.num_heads, head_dim).transpose(1, 2)
    kh = self.k_proj(kv).view(b, -1, self.num_heads, head_dim).transpose(1, 2)
    vh = self.v_proj(kv).view(b, -1, self.num_heads, head_dim).transpose(1, 2)
    attn = torch.softmax((qh @ kh.transpose(-2, -1)) * (head_dim**-0.5), dim=-1)
    attended = (attn @ vh).transpose(1, 2).reshape(b, 1, self.token_dim)
    attended = self.norm_attn(self.attn_out(attended)).squeeze(1)
    pooled = torch.cat([attended, kv.mean(dim=1), kv.amax(dim=1)], dim=-1)
    return self.out(pooled)


class TemporalPressureEncoder(nn.Module):
  def __init__(
    self,
    history_len: int = PRESSURE_HISTORY_LEN,
    feature_dim: int = PRESSURE_STEP_FEATURE_DIM,
    latent_dim: int = 32,
  ):
    super().__init__()
    self.history_len = history_len
    self.feature_dim = feature_dim
    self.conv = nn.Sequential(
      nn.Conv1d(feature_dim, 64, kernel_size=3, padding=1),
      nn.SiLU(),
      nn.Conv1d(64, 64, kernel_size=3, padding=1),
      nn.SiLU(),
    )
    self.fc = nn.Sequential(nn.Linear(64 * 3, latent_dim), nn.SiLU())

  def forward(self, history_flat: torch.Tensor) -> torch.Tensor:
    x = history_flat.view(-1, self.history_len, self.feature_dim).transpose(1, 2)
    x = self.conv(x).transpose(1, 2)
    fused = torch.cat([x[:, -1], x.mean(dim=1), x[:, -1] - x[:, 0]], dim=-1)
    return self.fc(fused)


class PressureAwareMLPModel(MLPModel):

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict | None = None,
    use_raw_pressure_encoder: bool = True,
    use_temporal_encoder: bool = True,
    terrain_late_fuse: bool = False,
    raw_pressure_latent_dim: int = 32,
    temporal_latent_dim: int = 32,
    attention_num_heads: int = 4,
    attention_token_dim: int = 64,
    pressure_raw_group: str | None = None,
    pressure_hist_group: str | None = None,
    **kwargs,
  ) -> None:
    del kwargs
    nn.Module.__init__(self)
    self.is_recurrent = False
    self.use_raw_pressure_encoder = use_raw_pressure_encoder
    self.use_temporal_encoder = use_temporal_encoder
    self.terrain_late_fuse = bool(terrain_late_fuse)

    all_groups, _ = self._get_obs_dim(obs, obs_groups, obs_set)
    if pressure_raw_group is None:
      pressure_raw_group = next(
        (g for g in all_groups if g.startswith("pressure_raw")),
        "pressure_raw",
      )
    if pressure_hist_group is None:
      pressure_hist_group = next(
        (g for g in all_groups if g.startswith("pressure_hist")),
        "pressure_hist",
      )
    self.pressure_raw_group = pressure_raw_group
    self.pressure_hist_group = pressure_hist_group
    self.terrain_group = _TERRAIN_GROUP if _TERRAIN_GROUP in all_groups else None

    exclude = {pressure_raw_group, pressure_hist_group}
    if self.terrain_group is not None and self.terrain_late_fuse:
      exclude.add(self.terrain_group)
    self.proprio_groups = [g for g in all_groups if g not in exclude]
    self.obs_groups = all_groups
    self.proprio_dim = sum(int(obs[g].shape[-1]) for g in self.proprio_groups)
    if pressure_raw_group not in obs or pressure_hist_group not in obs:
      raise KeyError(
        f"PressureAwareMLPModel requires '{pressure_raw_group}' and "
        f"'{pressure_hist_group}' observation groups"
      )
    if self.terrain_group is not None:
      tdim = int(obs[self.terrain_group].shape[-1])
      if tdim != TERRAIN_ESTIMATE_DIM:
        raise ValueError(
          f"'{self.terrain_group}' dim {tdim} != TERRAIN_ESTIMATE_DIM "
          f"{TERRAIN_ESTIMATE_DIM}"
        )

    self.obs_normalization = obs_normalization
    fused_dim = self.proprio_dim
    self.spatial = None
    self.temporal = None
    if use_raw_pressure_encoder:
      fused_dim += raw_pressure_latent_dim
      self.spatial = PressureCrossAttentionEncoder(
        base_obs_dim=self.proprio_dim,
        final_latent_dim=raw_pressure_latent_dim,
        token_dim=attention_token_dim,
        num_heads=attention_num_heads,
      )
    if use_temporal_encoder:
      fused_dim += temporal_latent_dim
      self.temporal = TemporalPressureEncoder(latent_dim=temporal_latent_dim)
    if self.terrain_group is not None and self.terrain_late_fuse:
      fused_dim += TERRAIN_ESTIMATE_DIM

    self.obs_normalizer = (
      EmpiricalNormalization(self.proprio_dim) if obs_normalization else nn.Identity()
    )

    if distribution_cfg is not None:
      dist_cfg = dict(distribution_cfg)
      dist_class: type[Distribution] = resolve_callable(dist_cfg.pop("class_name"))  # type: ignore
      self.distribution = dist_class(output_dim, **dist_cfg)
      mlp_out = self.distribution.input_dim
    else:
      self.distribution = None
      mlp_out = output_dim

    self.mlp = MLP(fused_dim, mlp_out, hidden_dims, activation)
    if self.distribution is not None:
      self.distribution.init_mlp_weights(self.mlp)
    self.obs_dim = fused_dim

  def _encode(self, obs: TensorDict) -> torch.Tensor:
    proprio = torch.cat([obs[g] for g in self.proprio_groups], dim=-1)
    proprio = self.obs_normalizer(proprio)
    parts = [proprio]
    if self.spatial is not None:
      raw = obs[self.pressure_raw_group]
      left = raw[..., : PRESSURE_ROWS * PRESSURE_COLS].reshape(
        -1, PRESSURE_ROWS, PRESSURE_COLS
      )
      right = raw[..., PRESSURE_ROWS * PRESSURE_COLS :].reshape(
        -1, PRESSURE_ROWS, PRESSURE_COLS
      )
      parts.append(self.spatial(proprio, left, right))
    if self.temporal is not None:
      parts.append(self.temporal(obs[self.pressure_hist_group]))
    if self.terrain_group is not None and self.terrain_late_fuse:
      parts.append(obs[self.terrain_group])
    return torch.cat(parts, dim=-1)

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
  ) -> torch.Tensor:
    del masks, hidden_state
    return self._encode(obs)

  def update_normalization(self, obs: TensorDict) -> None:
    if self.obs_normalization:
      proprio = torch.cat([obs[g] for g in self.proprio_groups], dim=-1)
      self.obs_normalizer.update(proprio)  # type: ignore

  def as_onnx(self, verbose: bool) -> nn.Module:
    return _OnnxPressureAwareMLPModel(self, verbose)


class _OnnxPressureAwareMLPModel(nn.Module):

  is_recurrent: bool = False

  def __init__(self, model: PressureAwareMLPModel, verbose: bool) -> None:
    super().__init__()
    self.verbose = verbose
    self.proprio_dim = model.proprio_dim
    self.terrain_late_fuse = (
      model.terrain_group is not None and model.terrain_late_fuse
    )
    self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
    self.spatial = copy.deepcopy(model.spatial) if model.spatial is not None else None
    self.temporal = (
      copy.deepcopy(model.temporal) if model.temporal is not None else None
    )
    self.mlp = copy.deepcopy(model.mlp)
    if model.distribution is not None:
      self.deterministic_output = model.distribution.as_deterministic_output_module()
    else:
      self.deterministic_output = nn.Identity()

  def forward(
    self,
    proprio: torch.Tensor,
    pressure_raw: torch.Tensor,
    pressure_hist: torch.Tensor,
    terrain_estimate: torch.Tensor | None = None,
  ) -> torch.Tensor:
    proprio = self.obs_normalizer(proprio)
    parts: list[torch.Tensor] = [proprio]
    if self.spatial is not None:
      left = pressure_raw[..., : PRESSURE_ROWS * PRESSURE_COLS].reshape(
        -1, PRESSURE_ROWS, PRESSURE_COLS
      )
      right = pressure_raw[..., PRESSURE_ROWS * PRESSURE_COLS :].reshape(
        -1, PRESSURE_ROWS, PRESSURE_COLS
      )
      parts.append(self.spatial(proprio, left, right))
    if self.temporal is not None:
      parts.append(self.temporal(pressure_hist))
    if self.terrain_late_fuse:
      if terrain_estimate is None:
        raise ValueError("terrain_estimate input required when terrain_late_fuse=True")
      parts.append(terrain_estimate)
    return self.deterministic_output(self.mlp(torch.cat(parts, dim=-1)))

  def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
    outs: list[torch.Tensor] = [
      torch.zeros(1, self.proprio_dim),
      torch.zeros(1, _PRESSURE_RAW_DIM),
      torch.zeros(1, _PRESSURE_HIST_DIM),
    ]
    if self.terrain_late_fuse:
      outs.append(torch.zeros(1, TERRAIN_ESTIMATE_DIM))
    return tuple(outs)

  @property
  def input_names(self) -> list[str]:
    names = ["obs", "pressure_raw", "pressure_hist"]
    if self.terrain_late_fuse:
      names.append("terrain_estimate")
    return names

  @property
  def output_names(self) -> list[str]:
    return ["actions"]
