"""Train the selected curriculum stages, passing each final checkpoint to the next stage."""

from __future__ import annotations

import dataclasses
import os
import pickle
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = Path(__file__).resolve().parent
for _p in (_REPO_ROOT, _SCRIPTS):
  if str(_p) not in sys.path:
    sys.path.insert(0, str(_p))

from cuda_driver_compat import apply as _apply_cuda_driver_compat

_apply_cuda_driver_compat()

import tyro

import mjlab
from mjlab.tasks.registry import list_tasks

from train import TrainConfig, launch_train_workers, pin_cuda_visible_devices

StageName = Literal["stage1", "stage2", "stage3"]
_ALL_STAGES: tuple[StageName, ...] = ("stage1", "stage2", "stage3")


@dataclass(frozen=True)
class _StageLaunchSpec:

  task_id: str
  log_dir: str
  exp_root: str
  stage: str
  gpu_ids: list[int] | Literal["all"] | None
  num_envs: int | None
  max_iterations: int | None
  reset_learning_iteration: bool
  resume: bool
  sensor_randomization: bool
  load_run: str | None
  load_checkpoint: str | None
  seed: int | None = None


@dataclass
class CurriculumTrainConfig:

  seed: int | None = None
  keep_learning_iteration: bool = False
  pressure_mode: Literal["quantized", "continuous"] = "quantized"
  sensor_randomization: bool = True
  stage: str = "all"
  restore_checkpoint_path: str | None = None
  max_iterations: int | None = None
  stage1_max_iterations: int | None = None
  stage2_max_iterations: int | None = None
  stage3_max_iterations: int | None = None
  num_envs: int | None = None
  gpu_ids: list[int] | Literal["all"] | None = field(default_factory=lambda: [0])
  run_name: str = "train"
  logger: Literal["tensorboard"] = "tensorboard"


def _parse_stages(raw: str) -> list[StageName]:
  raw = raw.strip().lower()
  if raw == "all":
    return list(_ALL_STAGES)
  parts = [p.strip() for p in raw.split(",") if p.strip()]
  out: list[StageName] = []
  for p in parts:
    if p not in _ALL_STAGES:
      raise ValueError(f"Unknown stage '{p}'. Expected one of {_ALL_STAGES} or 'all'.")
    out.append(p)  # type: ignore[arg-type]
  if not out:
    raise ValueError("Select at least one training stage.")
  return [s for s in _ALL_STAGES if s in out]


def _sanitize_tag(raw: str) -> str:
  s = raw.strip().replace(" ", "_")
  s = re.sub(r"[^A-Za-z0-9._+-]+", "_", s)
  return s.strip("._") or "run"


def _stage_max_iterations(args: CurriculumTrainConfig, stage: StageName) -> int | None:
  per_stage = {
    "stage1": args.stage1_max_iterations,
    "stage2": args.stage2_max_iterations,
    "stage3": args.stage3_max_iterations,
  }[stage]
  if per_stage is not None:
    return per_stage
  if args.max_iterations is not None:
    return args.max_iterations
  return 6001 if stage == "stage1" else None


def _find_latest_checkpoint(log_dir: Path) -> Path | None:
  checkpoints = (
    (int(match.group(1)), path)
    for path in log_dir.glob("model_*.pt")
    if (match := re.fullmatch(r"model_([0-9]+)\.pt", path.name)) and path.is_file()
  )
  return max(checkpoints, default=(0, None))[1]


def _configure_resume_fields(
  *,
  prev_ckpt: Path,
  exp_root: Path,
  prev_stage: StageName | None,
) -> tuple[str, str]:
  if not prev_ckpt.is_file():
    raise FileNotFoundError(f"Resume checkpoint not found: {prev_ckpt}")

  load_checkpoint = prev_ckpt.name
  if prev_stage is not None:
    load_run = prev_stage
  else:
    synth = exp_root / "_restore"
    synth.mkdir(parents=True, exist_ok=True)
    link = synth / prev_ckpt.name
    if link.exists() or link.is_symlink():
      link.unlink()
    link.symlink_to(prev_ckpt.resolve())
    load_run = "_restore"
  print(f"[CURRICULUM] Resume from: {prev_ckpt} (load_run={load_run})")
  return re.escape(load_run) + "$", re.escape(load_checkpoint) + "$"


def _build_train_config(spec: _StageLaunchSpec) -> TrainConfig:
  cfg = TrainConfig.from_task(spec.task_id)
  cfg = dataclasses.replace(
    cfg,
    gpu_ids=spec.gpu_ids,
    reset_learning_iteration=spec.reset_learning_iteration,
    sensor_randomization=spec.sensor_randomization,
  )
  if spec.seed is not None:
    cfg.agent.seed = spec.seed
  if spec.num_envs is not None:
    cfg.env.scene.num_envs = spec.num_envs
  if spec.max_iterations is not None:
    cfg.agent.max_iterations = spec.max_iterations
  cfg.agent.upload_model = False
  cfg.agent.experiment_name = Path(spec.exp_root).name
  cfg.agent.run_name = spec.stage
  if spec.resume:
    if not spec.load_run or not spec.load_checkpoint:
      raise ValueError("resume=True requires load_run and load_checkpoint")
    cfg.agent.resume = True
    cfg.agent.load_run = spec.load_run
    cfg.agent.load_checkpoint = spec.load_checkpoint
  return cfg


def _stage_worker_main(spec_path: str) -> None:

  for _p in (_REPO_ROOT, _SCRIPTS):
    if str(_p) not in sys.path:
      sys.path.insert(0, str(_p))

  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401

  with open(spec_path, "rb") as f:
    spec: _StageLaunchSpec = pickle.load(f)

  cfg = _build_train_config(spec)
  log_dir = Path(spec.log_dir)
  print(
    f"[CURRICULUM] stage worker pid={os.getpid()} stage={spec.stage} "
    f"task={spec.task_id}",
    flush=True,
  )
  launch_train_workers(spec.task_id, cfg, log_dir)


def _launch_stage_subprocess(spec: _StageLaunchSpec) -> None:
  log_dir = Path(spec.log_dir)
  log_dir.mkdir(parents=True, exist_ok=True)

  env = os.environ.copy()
  py_path = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
  for path in (str(_SCRIPTS), str(_REPO_ROOT)):
    if path not in py_path:
      py_path.insert(0, path)
  env["PYTHONPATH"] = os.pathsep.join(py_path)
  pinned = pin_cuda_visible_devices(env, spec.gpu_ids)
  spec = dataclasses.replace(spec, gpu_ids=pinned)
  spec_path = log_dir / "_stage_launch_spec.pkl"
  with open(spec_path, "wb") as f:
    pickle.dump(spec, f, protocol=pickle.HIGHEST_PROTOCOL)

  cmd = [
    sys.executable,
    str(Path(__file__).resolve()),
    "--curriculum-stage-worker",
    str(spec_path),
  ]
  print(
    f"[CURRICULUM] Launching isolated stage process for {spec.stage} "
    f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')!r}...",
    flush=True,
  )
  result = subprocess.run(cmd, cwd=str(_REPO_ROOT), env=env, check=False)
  if result.returncode != 0:
    raise RuntimeError(
      f"Curriculum stage {spec.stage} failed (exitcode={result.returncode}). "
      f"See worker logs above."
    )


def main() -> None:
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401

  _ = list_tasks()

  args = tyro.cli(CurriculumTrainConfig, config=mjlab.TYRO_FLAGS)
  stages = _parse_stages(args.stage)
  component = "tacloco" if args.pressure_mode == "quantized" else "tacloco_continuous"
  user_tag = _sanitize_tag(args.run_name)
  stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  name_prefix = f"{stamp}_{component}_{user_tag}"

  exp_root = Path.cwd() / "logs" / "rsl_rl" / f"g1_mixed_curriculum_{name_prefix}"
  exp_root.mkdir(parents=True, exist_ok=False)
  print(f"[CURRICULUM] name_prefix={name_prefix}")

  prev_ckpt: Path | None = (
    Path(args.restore_checkpoint_path) if args.restore_checkpoint_path else None
  )

  for i, stage in enumerate(stages):
    task_id = f"Unitree-G1-Mixed-{stage.capitalize()}"
    if args.pressure_mode == "continuous":
      task_id += "-Continuous"
    stage_iters = _stage_max_iterations(args, stage)
    print(f"\n[CURRICULUM] === {stage} → {task_id} ===")
    if stage_iters is not None:
      print(f"[CURRICULUM] max_iterations={stage_iters}")

    log_dir = exp_root / stage
    log_dir.mkdir(parents=True, exist_ok=True)

    load_run: str | None = None
    load_checkpoint: str | None = None
    if prev_ckpt is not None:
      prev_stage = stages[i - 1] if i > 0 else None
      load_run, load_checkpoint = _configure_resume_fields(
        prev_ckpt=prev_ckpt, exp_root=exp_root, prev_stage=prev_stage
      )

    spec = _StageLaunchSpec(
      task_id=task_id,
      log_dir=str(log_dir),
      exp_root=str(exp_root),
      stage=stage,
      gpu_ids=args.gpu_ids,
      num_envs=args.num_envs,
      max_iterations=stage_iters,
      seed=args.seed,
      reset_learning_iteration=prev_ckpt is not None and not args.keep_learning_iteration,
      resume=prev_ckpt is not None,
      sensor_randomization=args.sensor_randomization,
      load_run=load_run,
      load_checkpoint=load_checkpoint,
    )

    _launch_stage_subprocess(spec)

    latest = _find_latest_checkpoint(log_dir)
    if latest is None:
      raise RuntimeError(f"No checkpoint found after {stage} in {log_dir}")
    prev_ckpt = latest
    print(f"[CURRICULUM] {stage} done. Checkpoint: {prev_ckpt}")

  print(f"\n[CURRICULUM] Finished stages {stages}. Logs: {exp_root}")


if __name__ == "__main__":
  if len(sys.argv) >= 3 and sys.argv[1] == "--curriculum-stage-worker":
    _stage_worker_main(sys.argv[2])
  else:
    main()
