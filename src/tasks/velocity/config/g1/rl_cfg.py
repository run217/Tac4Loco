# Modified by the Tac4Loco contributors from Unitree RL Mjlab.
"""Configure the actor, critic and PPO algorithm for G1 training."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def unitree_g1_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  model_cls = "src.tasks.velocity.rl.pressure_model:PressureAwareMLPModel"
  obs_groups = {
    "actor": ("actor", "pressure_raw", "pressure_hist", "terrain_estimate"),
    "critic": ("critic", "pressure_raw_priv", "pressure_hist", "terrain_estimate"),
  }
  cfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      class_name=model_cls,
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      class_name=model_cls,
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    obs_groups=obs_groups,
    experiment_name="g1_perceptive_velocity",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=10001,
    logger="tensorboard",
  )
  return cfg
