# Tac4Loco

**English** | [中文](README_zh.md)

Tac4Loco trains the Unitree G1 to follow velocity commands using plantar pressure and proprioception in MuJoCo. It uses mjlab for simulation and RSL-RL for training.

The related paper has been submitted for RA-L [Paper link](https://arxiv.org/abs/2608.15766).

![From left to right: walking forward on a slope, traversing obstacles, and crossing a V-shaped trench.](doc/slope-obstacles-vtrench.gif)

From left to right: walking forward on a slope, traversing obstacles, and crossing a V-shaped trench.

## Installation

From the repository root, create and activate a Conda environment on Linux with a CUDA-capable NVIDIA GPU.

```bash
conda create -n tac4loco python=3.11 -y
conda activate tac4loco
python -m pip install -r requirements.txt
```

## Training

```bash
python scripts/train_curriculum.py --stage all --num-envs 2048
```

For full training, we recommend a minimum of 2048 parallel environments in total. At that scale, we recommend at least 30 GB of total GPU memory. If memory allows, you can increase the environment count to 4096.

The curriculum runs S1 on flat and rough ground, S2 with trenches and slopes, and S3 with spliced trenches and scattered obstacles. Each stage passes its latest checkpoint to the next. Use `--stage` to select the training stages and `--restore-checkpoint-path <path>` to load an existing checkpoint.

- **Pressure.** The default `--pressure-mode quantized` uses the paper's 0–30 levels. Use `--pressure-mode continuous` for force readings in newtons.
- **Sensor randomization.** Enabled during training. Pass `--sensor-randomization False` to disable pressure sensor perturbations, proprioceptive noise and encoder bias. Dynamics randomization stays active.

Checkpoints and logs are saved to `logs/rsl_rl/`. View curves with `tensorboard --logdir logs/rsl_rl`. Run `python scripts/train_curriculum.py --help` for more options.

## Playback

Load a checkpoint from your training run with the matching stage and pressure mode.

```bash
python -c 'import src.tasks; from mjlab.scripts.play import main; main()' \
  Unitree-G1-Mixed-Stage1 --checkpoint-file /path/to/stage1/model_6000.pt \
  --num-envs 1 --viewer viser
```

Open the Viser address printed in the terminal. Change the stage number as needed. Append `-Continuous` to the task name for a continuous checkpoint.

## License

Tac4Loco is released under [Apache 2.0](LICENCE). The bundled Unitree G1 meshes retain their [BSD 3-Clause license](doc/license/unitree-g1-mesh-license). See [NOTICE](NOTICE) for upstream attribution.

## Acknowledgments

We thank the maintainers and contributors of the open-source projects used by Tac4Loco.

- Base G1 model, velocity task and training code. [Unitree RL Mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)
- Simulation environments and policy playback. [mjlab](https://github.com/mujocolab/mjlab)
- PPO training. [RSL-RL](https://github.com/leggedrobotics/rsl_rl)
