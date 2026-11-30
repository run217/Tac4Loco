"""Save and validate the pressure observation format for training and play."""

import torch
from mjlab.rl.runner import MjlabOnPolicyRunner


class PressureRunner(MjlabOnPolicyRunner):
  def _pressure_format(self):
    return {"version": 1, "mode": self.env.unwrapped.cfg.pressure_mode}

  def save(self, path, infos=None):
    super().save(path, {**(infos or {}), "pressure_format": self._pressure_format()})

  def load(self, path, load_cfg=None, strict=True, map_location=None):
    with open(path, "rb") as stream:
      metadata = torch.load(stream, map_location="meta", weights_only=False)
      stored = (metadata.get("infos") or {}).get("pressure_format")
      expected = self._pressure_format()
      if stored is None:
        raise ValueError("Checkpoint has no pressure_format metadata. Verify its origin and label a copy before loading.")
      if stored != expected:
        raise ValueError(f"Checkpoint pressure_format {stored!r} does not match task {expected!r}.")
      del metadata
      stream.seek(0)
      return super().load(stream, load_cfg, strict, map_location)
