from __future__ import annotations


def apply() -> None:
  import os
  from pathlib import Path

  tmp = os.environ.get("TMPDIR") or os.environ.get("TMP") or "/tmp"
  try:
    Path(tmp).mkdir(parents=True, exist_ok=True)
  except OSError:
    fallback = Path("/tmp") / f"{os.getuid()}-tmp"
    fallback.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(fallback)

  try:
    import warnings

    import warp as wp

    wp.init()
    if not (wp.get_device().is_cuda and not wp.is_conditional_graph_supported()):
      return

    import mujoco_warp as mjwarp
    import mujoco_warp._src.io as io_mod
    import mujoco_warp._src.warp_util as warp_util

    def _check_toolkit_driver() -> None:
      wp.init()
      if wp.get_device().is_cuda and not wp.is_conditional_graph_supported():
        warnings.warn(
          "CUDA driver < 12.4: mujoco_warp running without graph_conditional.",
          RuntimeWarning,
          stacklevel=2,
        )

    warp_util.check_toolkit_driver = _check_toolkit_driver

    _orig_put_model = io_mod.put_model

    def _put_model(mjm):
      model = _orig_put_model(mjm)
      model.opt.graph_conditional = False
      return model

    io_mod.put_model = _put_model
    mjwarp.put_model = _put_model
    print("[WARN] CUDA driver < 12.4: disabled mujoco_warp graph_conditional")
  except Exception as exc:
    print(f"[WARN] cuda_driver_compat skipped: {exc}")
