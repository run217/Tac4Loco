# Modified by the Tac4Loco contributors from Unitree RL Mjlab.
"""Train a policy from a task configuration and save checkpoints."""

import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

from cuda_driver_compat import apply as _apply_cuda_driver_compat

_apply_cuda_driver_compat()

import tyro

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.gpu import select_gpus
from mjlab.utils.os import dump_yaml, get_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder


@dataclass(frozen=True)
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  agent: RslRlBaseRunnerCfg
  video: bool = False
  video_length: int = 200
  video_interval: int = 2000
  enable_nan_guard: bool = False
  torchrunx_log_dir: str | None = None
  gpu_ids: list[int] | Literal["all"] | None = field(default_factory=lambda: [0])
  reset_learning_iteration: bool = False
  sensor_randomization: bool = True

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id)
    agent_cfg = load_rl_cfg(task_id)
    agent_cfg.logger = "tensorboard"
    agent_cfg.upload_model = False
    return TrainConfig(env=env_cfg, agent=agent_cfg)


def run_train(task_id: str, cfg: TrainConfig, log_dir: Path) -> None:
  if cfg.agent.logger != "tensorboard":
    raise ValueError("Tac4Loco training only supports TensorBoard logging.")
  cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
  if cuda_visible == "":
    device = "cpu"
    seed = cfg.agent.seed
    rank = 0
  else:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_rank)
    device = f"cuda:{local_rank}"
    seed = cfg.agent.seed + local_rank

  configure_torch_backends()

  cfg.agent.seed = seed
  cfg.env.seed = seed

  print(f"[INFO] Training with: device={device}, seed={seed}, rank={rank}")

  if cfg.enable_nan_guard:
    cfg.env.sim.nan_guard.enabled = True
    print(f"[INFO] NaN guard enabled, output dir: {cfg.env.sim.nan_guard.output_dir}")

  if rank == 0:
    print(f"[INFO] Logging experiment in directory: {log_dir}")

  if not cfg.sensor_randomization:
    for name in ("actor", "critic"):
      if name in cfg.env.observations:
        cfg.env.observations[name].enable_corruption = False
    for name in ("pressure_raw", "pressure_hist", "terrain_estimate"):
      if name in cfg.env.observations:
        for term in cfg.env.observations[name].terms.values():
          if "apply_sim2real" in term.params:
            term.params["apply_sim2real"] = False
    cfg.env.events.pop("encoder_bias", None)

  env = ManagerBasedRlEnv(
    cfg=cfg.env, device=device, render_mode="rgb_array" if cfg.video else None
  )

  log_root_path = log_dir.parent

  resume_path: Path | None = None
  if cfg.agent.resume:
    resume_path = get_checkpoint_path(
      log_root_path, cfg.agent.load_run, cfg.agent.load_checkpoint
    )

  if cfg.video and rank == 0:
    env = VideoRecorder(
      env,
      video_folder=Path(log_dir) / "videos" / "train",
      step_trigger=lambda step: step % cfg.video_interval == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )
    print("[INFO] Recording videos during training.")

  env = RslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions)

  agent_cfg = asdict(cfg.agent)
  env_cfg = asdict(cfg.env)
  runner_cls = load_runner_cls(task_id)
  if runner_cls is None:
    runner_cls = MjlabOnPolicyRunner

  runner = runner_cls(env, agent_cfg, str(log_dir), device)

  runner.add_git_repo_to_log(__file__)
  if resume_path is not None:
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    runner.load(str(resume_path))
    if cfg.reset_learning_iteration:
      runner.current_learning_iteration = 0
      print("[INFO]: Reset learning iteration to 0 for per-stage budget.")

  if rank == 0:
    dump_yaml(log_dir / "params" / "env.yaml", env_cfg)
    dump_yaml(log_dir / "params" / "agent.yaml", agent_cfg)

  runner.learn(
    num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True
  )

  env.close()


def pin_cuda_visible_devices(
  env: dict[str, str],
  gpu_ids: list[int] | Literal["all"] | None,
) -> list[int] | Literal["all"] | None:
  already = env.get("CUDA_VISIBLE_DEVICES")
  if already in (None, ""):
    already = os.environ.get("CUDA_VISIBLE_DEVICES")
  if already not in (None, ""):
    visible = [x for x in already.split(",") if x != ""]
    env["CUDA_VISIBLE_DEVICES"] = already
    return list(range(len(visible)))
  selected, num_gpus = select_gpus(gpu_ids)
  if selected is None:
    env["CUDA_VISIBLE_DEVICES"] = ""
    return None
  env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected))
  return list(range(num_gpus))


def launch_train_workers(task_id: str, cfg: TrainConfig, log_dir: Path) -> None:
  already = os.environ.get("CUDA_VISIBLE_DEVICES")
  if already not in (None, ""):
    visible = [x for x in already.split(",") if x != ""]
    selected_gpus = list(range(len(visible)))
    num_gpus = len(visible)
    print(
      f"[INFO] Keeping existing CUDA_VISIBLE_DEVICES={already!r} "
      f"(not remapping --gpu-ids={cfg.gpu_ids!r} onto physical ids)",
      flush=True,
    )
  else:
    selected_gpus, num_gpus = select_gpus(cfg.gpu_ids)
    if selected_gpus is None:
      os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
      os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))
  os.environ["MUJOCO_GL"] = "egl"

  if num_gpus <= 1:
    run_train(task_id, cfg, log_dir)
    return

  import torchrunx

  logging.basicConfig(level=logging.INFO)

  scripts_dir = str(Path(__file__).resolve().parent)
  repo_root = str(Path(__file__).resolve().parents[1])
  py_path = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
  for path in (scripts_dir, repo_root):
    if path not in py_path:
      py_path.insert(0, path)
  os.environ["PYTHONPATH"] = os.pathsep.join(py_path)

  if "TORCHRUNX_LOG_DIR" not in os.environ:
    if cfg.torchrunx_log_dir is not None:
      os.environ["TORCHRUNX_LOG_DIR"] = cfg.torchrunx_log_dir
    else:
      os.environ["TORCHRUNX_LOG_DIR"] = str(log_dir / "torchrunx")

  print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
  torchrunx.Launcher(
    hostnames=["localhost"],
    workers_per_host=num_gpus,
    backend=None,
    copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY + ("MUJOCO*",),
  ).run(run_train, task_id, cfg, log_dir)


def launch_training(task_id: str, args: TrainConfig | None = None):
  args = args or TrainConfig.from_task(task_id)

  log_root_path = Path("logs") / "rsl_rl" / args.agent.experiment_name
  log_root_path.resolve()
  log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  if args.agent.run_name:
    log_dir_name += f"_{args.agent.run_name}"
  log_dir = log_root_path / log_dir_name

  launch_train_workers(task_id, args, log_dir)


def main():
  import mjlab.tasks  # noqa: F401
  import src.tasks  # noqa: F401

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args

  launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
  main()
