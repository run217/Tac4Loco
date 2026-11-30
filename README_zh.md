# Tac4Loco

[English](README.md) | **中文**

Tac4Loco 在 MuJoCo 中训练 Unitree G1 利用足底压力和本体感知跟踪速度指令。项目使用 mjlab 运行仿真，使用 RSL-RL 训练策略。

论文链接：[Tac4Loco](https://arxiv.org/abs/2608.15766)

![从左到右依次为坡面前进、穿越障碍和跨越 V 形沟。](doc/slope-obstacles-vtrench.gif)

从左到右依次为坡面前进、穿越障碍和跨越 V 形沟。

## 安装

在配有支持 CUDA 的 NVIDIA GPU 的 Linux 环境中，从仓库根目录创建并激活 Conda 环境。

```bash
conda create -n tac4loco python=3.11 -y
conda activate tac4loco
python -m pip install -r requirements.txt
```

## 训练

```bash
python scripts/train_curriculum.py --stage all --num-envs 2048
```

完整训练的并行环境总数建议至少为 2048，此规模下建议预留至少 30 GB 总显存。显存充足时，可将环境数增加到 4096。

S1 使用平地和粗糙地面，S2 加入沟槽和坡面，S3 加入拼接沟槽和散布障碍物。每个阶段的最新 checkpoint 会自动传给下一阶段。可用 `--stage` 选择训练阶段，用 `--restore-checkpoint-path <path>` 加载已有 checkpoint。

- **足底压力。** 默认 `--pressure-mode quantized` 使用论文中的 0–30 级切片读数。设为 `--pressure-mode continuous` 可使用以牛顿为单位的连续力。
- **传感器域随机。** 训练时默认开启。传入 `--sensor-randomization False` 可关闭足底压力扰动、本体观测噪声和编码器偏置。动力学随机化独立生效。

模型和日志保存在 `logs/rsl_rl/`，可用 `tensorboard --logdir logs/rsl_rl` 查看曲线。更多选项可运行 `python scripts/train_curriculum.py --help` 查看。

## 回放

使用训练生成的 checkpoint，选择匹配的阶段和压力模式。

```bash
python -c 'import src.tasks; from mjlab.scripts.play import main; main()' \
  Unitree-G1-Mixed-Stage1 --checkpoint-file /path/to/stage1/model_6000.pt \
  --num-envs 1 --viewer viser
```

打开终端打印的 Viser 地址。根据需要修改任务名中的阶段编号。连续力模型的任务名加上 `-Continuous`。

## 许可证

Tac4Loco 采用 [Apache 2.0](LICENCE) 许可证。随仓库分发的 Unitree G1 网格保留 [BSD 3-Clause 许可](doc/license/unitree-g1-mesh-license)。上游署名见 [NOTICE](NOTICE)。

## 致谢

感谢以下开源项目的维护者和贡献者。

- G1 基础模型、速度跟踪任务和训练代码。 [Unitree RL Mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)
- 仿真环境与策略回放。 [mjlab](https://github.com/mujocolab/mjlab)
- PPO 训练。 [RSL-RL](https://github.com/leggedrobotics/rsl_rl)
