# Modified by the Tac4Loco contributors from Unitree RL Mjlab.
"""Build the G1 velocity environment configuration for a training stage."""

import math

from src.assets.robots import (
  G1_ACTION_SCALE,
  get_g1_perceptive_robot_cfg,
)
from src.assets.robots.unitree_g1.g1_constants import TAXEL_SLIDING_FRICTION
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  GridPatternCfg,
  ObjRef,
  RayCastSensorCfg,
)
from src.tasks.velocity import mdp
from src.tasks.velocity.mdp import pressure as pressure_mdp
from src.tasks.velocity.mdp.corridor_command import CorridorAwareVelocityCommandCfg
from src.tasks.velocity.mdp.velocity_command import UniformVelocityCommandCfg
from src.tasks.velocity.velocity_env_cfg import Tac4LocoEnvCfg, make_velocity_env_cfg
from src.terrains.perceptive_cfg import StageName, make_perceptive_terrain_cfg


def _foot_clearance_ray_cfg(name: str, site_name: str) -> RayCastSensorCfg:
  return RayCastSensorCfg(
    name=name,
    frame=ObjRef(type="site", name=site_name, entity="robot"),
    ray_alignment="world",
    pattern=GridPatternCfg(size=(0.0, 0.0), resolution=0.1, direction=(0.0, 0.0, -1.0)),
    max_distance=0.5,
    exclude_parent_body=True,
    debug_vis=False,
  )


def _pelvis_spawn_ray_cfg() -> RayCastSensorCfg:
  return RayCastSensorCfg(
    name="pelvis_spawn_ray",
    frame=ObjRef(type="site", name="imu_in_pelvis", entity="robot"),
    ray_alignment="world",
    pattern=GridPatternCfg(size=(0.0, 0.0), resolution=0.1, direction=(0.0, 0.0, -1.0)),
    max_distance=3.0,
    exclude_parent_body=True,
    debug_vis=False,
  )


def _add_pressure_sensors_and_obs(
  cfg: ManagerBasedRlEnvCfg,
  *,
  play: bool,
) -> None:
  left_names = pressure_mdp.left_foot_sensor_names()
  right_names = pressure_mdp.right_foot_sensor_names()

  left_pressure_cfg = ContactSensorCfg(
    name="left_foot_pressure_contact",
    primary=ContactMatch(
      mode="geom",
      pattern=left_names,
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force", "normal"),
    reduce="maxforce",
    num_slots=1,
    secondary_policy="any",
  )
  right_pressure_cfg = ContactSensorCfg(
    name="right_foot_pressure_contact",
    primary=ContactMatch(
      mode="geom",
      pattern=right_names,
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force", "normal"),
    reduce="maxforce",
    num_slots=1,
    secondary_policy="any",
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    left_pressure_cfg,
    right_pressure_cfg,
  )

  cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 256)
  cfg.sim.njmax = max(getattr(cfg.sim, "njmax", 0) or 0, 1024)
  cfg.sim.contact_sensor_maxmatch = max(cfg.sim.contact_sensor_maxmatch or 0, 2048)

  _sim2real = not play
  cfg.observations["pressure_raw"] = ObservationGroupCfg(
    terms={
      "raw": ObservationTermCfg(
        func=pressure_mdp.foot_pressure_raw,
        params={"apply_sim2real": _sim2real},
      ),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )
  cfg.observations["pressure_raw_priv"] = ObservationGroupCfg(
    terms={
      "raw": ObservationTermCfg(func=pressure_mdp.foot_pressure_raw_privileged),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )
  cfg.observations["pressure_hist"] = ObservationGroupCfg(
    terms={
      "step": ObservationTermCfg(
        func=pressure_mdp.foot_pressure_hist_flat,
        params={"apply_sim2real": _sim2real},
      ),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )
  cfg.observations["terrain_estimate"] = ObservationGroupCfg(
    terms={
      "est": ObservationTermCfg(
        func=pressure_mdp.foot_terrain_estimate,
        params={"apply_sim2real": _sim2real},
      ),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )


def unitree_g1_rough_env_cfg(
  play: bool = False,
) -> Tac4LocoEnvCfg:
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 2048
  cfg.sim.nconmax = 256
  cfg.sim.njmax = 1024
  cfg.scene.entities = {"robot": get_g1_perceptive_robot_cfg()}

  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = "pelvis"

  site_names = ("left_foot", "right_foot")
  foot_taxel_names = (
    pressure_mdp.left_foot_sensor_names() + pressure_mdp.right_foot_sensor_names()
  )
  geom_names = foot_taxel_names

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  extra_sensors: tuple = (feet_ground_cfg, self_collision_cfg, _pelvis_spawn_ray_cfg())
  extra_sensors = extra_sensors + (
    _foot_clearance_ray_cfg("left_foot_clearance", "left_foot"),
    _foot_clearance_ray_cfg("right_foot_clearance", "right_foot"),
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + extra_sensors

  _add_pressure_sensors_and_obs(cfg, play=play)

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = G1_ACTION_SCALE

  cfg.viewer.body_name = "torso_link"

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.15

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

  cfg.rewards["pose"].params["std_standing"] = {
    r".*hip_pitch.*": 0.2,
    r".*hip_roll.*": 0.1,
    r".*hip_yaw.*": 0.1,
    r".*knee.*": 0.2,
    r".*ankle_pitch.*": 0.15,
    r".*ankle_roll.*": 0.1,
    r".*waist_yaw.*": 0.1,
    r".*waist_roll.*": 0.08,
    r".*waist_pitch.*": 0.08,
    r".*shoulder_pitch.*": 0.1,
    r".*shoulder_roll.*": 0.1,
    r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.1,
    r".*wrist.*": 0.1,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.15,
    r".*hip_yaw.*": 0.15,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.15,
    r".*ankle_roll.*": 0.1,
    r".*waist_yaw.*": 0.15,
    r".*waist_roll.*": 0.1,
    r".*waist_pitch.*": 0.1,
    r".*shoulder_pitch.*": 0.15,
    r".*shoulder_roll.*": 0.1,
    r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.1,
    r".*wrist.*": 0.1,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.25,
    r".*hip_yaw.*": 0.25,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.25,
    r".*ankle_roll.*": 0.1,
    r".*waist_yaw.*": 0.25,
    r".*waist_roll.*": 0.1,
    r".*waist_pitch.*": 0.1,
    r".*shoulder_pitch.*": 0.25,
    r".*shoulder_roll.*": 0.1,
    r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.1,
    r".*wrist.*": 0.1,
  }

  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["stand_torso_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)
  for reward_name in [
    "foot_slip",
    "stand_still_slip",
    "stand_balance",
  ]:
    cfg.rewards[reward_name].params["asset_cfg"].site_names = site_names
  cfg.rewards["stand_leg_huber"].params["asset_cfg"].joint_names = (
    ".*hip_.*",
    ".*knee.*",
    ".*ankle_.*",
    "waist_pitch_joint",
    "waist_roll_joint",
  )
  cfg.rewards["support_normal_alignment"].params[
    "asset_cfg"
  ].site_names = site_names
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.events.pop("robot_mass_inertia", None)
    cfg.events.pop("base_com", None)
    cfg.events.pop("encoder_bias", None)
    cfg.curriculum = {}
    if "foot_friction" in cfg.events:
      mu = TAXEL_SLIDING_FRICTION
      cfg.events["foot_friction"].params["ranges"] = (mu, mu)
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )
    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def unitree_g1_mixed_env_cfg(
  stage: StageName = "stage1",
  play: bool = False,
  *,
  pressure_mode: pressure_mdp.PressureMode = "quantized",
  use_heading_assist: bool = True,
  num_cols: int = 6,
  num_rows: int = 3,
) -> Tac4LocoEnvCfg:
  cfg = unitree_g1_rough_env_cfg(
    play=play
  )

  cfg.pressure_mode = pressure_mode
  assert cfg.scene.terrain is not None
  if stage == "stage3" and num_cols < 7:
    num_cols = 7
  terrain_gen = make_perceptive_terrain_cfg(
    stage=stage,  # type: ignore[arg-type]
    num_cols=num_cols,
    num_rows=num_rows,
  )
  if play:
    col_cap = 7 if stage == "stage3" else 6
    terrain_gen.num_cols = min(num_cols, col_cap)
    terrain_gen.num_rows = min(num_rows, 2)
    terrain_gen.border_width = 10.0
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = terrain_gen
  cfg.scene.terrain.max_init_terrain_level = num_rows - 1

  base_twist = cfg.commands["twist"]
  assert isinstance(base_twist, UniformVelocityCommandCfg)
  base_twist.ranges.lin_vel_x = (-1.0, 1.0)
  base_twist.ranges.lin_vel_y = (-0.5, 0.5)
  base_twist.ranges.ang_vel_z = (-1.0, 1.0)
  cfg.commands["twist"] = CorridorAwareVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=base_twist.resampling_time_range,
    rel_standing_envs=0.10,
    rel_yaw_only_envs=0.05,
    heading_command=True,
    heading_control_stiffness=base_twist.heading_control_stiffness,
    debug_vis=True,
    ranges=base_twist.ranges,
    viz=base_twist.viz,
    assisted_lin_vel_x_forward=(0.0, 1.0),
    assisted_lin_vel_x_backward=(-1.0, 0.0),
    step_lin_vel_abs_limit=0.5,
    step_assisted_lin_vel_x_forward=(0.0, 0.5),
    step_assisted_lin_vel_x_backward=(-0.5, 0.0),
    elevated_assist_ratio=0.90,
    use_heading_assist=use_heading_assist,
    heading_yaw_rate_limit=0.5,
    heading_yaw_smoothing=0.2,
  )
  if "push_robot" in cfg.events:
    cfg.events["push_robot"].params["trench_longitudinal_only"] = True

  cfg.events["reset_base"] = EventTermCfg(
    func=mdp.reset_root_state_perceptive,
    mode="reset",
    params={
      "pose_range": {
        "x": (-0.5, 0.5),
        "y": (-0.5, 0.5),
        "z": (0.0, 0.0),
        "yaw": (-math.pi, math.pi),
      },
      "velocity_range": {},
    },
  )

  cfg.curriculum.pop("terrain_levels", None)
  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  cfg.observations["actor"].terms.pop("height_scan", None)
  cfg.observations["critic"].terms.pop("height_scan", None)


  cfg.terminations["elevated_boundary"] = TerminationTermCfg(
    func=mdp.elevated_boundary_timeout,
    time_out=True,
    params={"mode": "protect"},
  )
  cfg.terminations["assisted_elevated_boundary"] = TerminationTermCfg(
    func=mdp.elevated_boundary_timeout,
    params={"mode": "punish"},
  )
  cfg.terminations["elevated_fall"] = TerminationTermCfg(
    func=mdp.elevated_fall_timeout,
    time_out=True,
  )

  cfg.events["lift_spawn_z"] = EventTermCfg(
    func=mdp.lift_free_terrain_spawn_z,
    mode="reset",
    params={},
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.events.pop("randomize_terrain", None)
    cfg.curriculum = {}
    twist_cmd = cfg.commands["twist"]
    twist_cmd.ranges.lin_vel_x = (-1.0, 1.0)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-1.0, 1.0)
    if "foot_friction" in cfg.events:
      mu = TAXEL_SLIDING_FRICTION
      cfg.events["foot_friction"].params["ranges"] = (mu, mu)

  return cfg
