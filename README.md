# amp_dynamimic_ode_mjlab

基于内置 `ThirdParty/mjlab`（MuJoCo-Warp）构建的 **DynaMimic + 可微 AMP + ODE Policy** 人形机器人全向拟人行走训练与部署框架（默认机器人：**RoboParty RP1 24-DoF**）。

## 核心架构与特性

1. **物理先验可微世界模型（DynaMimic + Warp 刚体动力学）**
   - 网络以航向不变状态、动作、域随机化参数与各候选支撑连杆的运动学特征为输入，预测 4 × 5 ms 子步接触力旋量 $W_t \in \mathbb{R}^{4 \times |\mathcal{C}| \times 6}$ 及广义残差力 $\tau_{\text{res}, t}$，显式满足单边法向力、摩擦锥、连杆力矩界与 $SE(2)$ 航向等变性。
   - 通过自定义 Warp CUDA 前向/反向算子（`src/dynamimic/warp_dynamics.py`）与纯 PyTorch 拉格朗日刚体动力学（`src/dynamimic/dynamics.py`，CRBA + RNEA + Tiled Cholesky + 半隐式欧拉积分）解析积分下一状态，并利用预测的足端接触力直接驱动可微的防滑、防绊脚与着陆冲击惩罚。

2. **可微 AMP 拟人步态先验（Differentiable AMP over 32-step SHAC BPTT）**
   - **跨步时间窗与速度软匹配**：判别器采用 13 步 `stride=3` 抽 5 帧（覆盖 `0.24 s`，每帧 69 维：机身线/角速度、重力投影、关节角/速与双脚双腕局部位置），更新时按策略速度指令实时采用 **70% Gumbel-Max 滑动窗口软匹配 + 30% 均匀保底**采样参考动作，并用回放池缓存的 `fp16` 真实特征（含终止前真实状态）训练。
   - **一阶风格梯度与防对抗利用**：在 32 步 SHAC 想象中将 LSGAN 风格奖励直接接入可微计算图（通过 `rl.amp.amp_grad_scale` 控制梯度强度），并配合 **Spectral Normalization + R1 梯度惩罚**、静止指令解耦（`skip_disc`）与矢状面左右镜像增强（WM + 判别器 + Policy 三端镜像）。

3. **ODE 动作动力学策略头 + 双核速度牵引**
   - ODE 增量积分输出头：
     $$\Delta a_t = \operatorname{clip}\!\big(\text{dec}(o_{t-4:t}),\, -\delta,\, \delta\big), \qquad a_t = \operatorname{clip}(a_{t-1} + \Delta a_t,\, a_{\min},\, a_{\max})$$
     天然抑制高频抖动，降低电机冲击。
   - 线速度跟踪采用**窄高斯核 + 宽高斯核 + 平滑 L1 牵引**，确保低速精修与高速（最高 `2.5 m/s`）加速全程都有清晰的一阶梯度。

4. **训练稳定性与全链路加速**
   - 集成自模仿学习（`rl.policy.sil`）、策略 EMA（`rl.policy.pi_ema=0.995`）、价值梯度一致性（`rl.policy.v_gcons=0.5`，精确对齐跨步 AMP 局部梯度）、`MuonAdam` + `FlatAdam` + 捕获式 `AdamW`、WSD 学习率调度以及 `wm_update` / `disc_update` / `policy_update` 三路 CUDA Graph 加速（4096 并行环境显存占用 < 10 GB）。
   - **任务与配置分层管理**：参考 `amp_ppo_mjlab` 的配置模式，将环境/奖励/速度指令/动作权重（`env_cfg.py`）与算法超参数（`rl_cfg.py`）按任务注册（如 `RP1-AMP-Flat`），通过 `tyro` 自动生成分组 CLI，并在训练启动时自动落盘 `params/env.yaml` 与 `params/rl.yaml`。

## Conda 环境配置

```bash
conda env create -f environment.yml
conda activate dynamimic_mjlab

# 或在已有兼容的 conda 环境中直接安装 editable 包：
pip install --no-build-isolation --no-deps -e ./ThirdParty/mjlab -e .
```

> `scripts/train.py`、`scripts/play.py`、`scripts/gamepad_vel_play.py`、`tools/export_onnx.py` 和 `src/dynamimic/__init__.py` 均已自动将 `./ThirdParty/mjlab/src` 置于 `sys.path` 首位，无需额外配置 `PYTHONPATH`。

## 使用方式

```bash
# 0. 查看所有已注册任务
python scripts/list_envs.py

# 1. 训练 RP1 平地或复杂地形（自动建时间戳目录，保存 params/*.yaml 与 TensorBoard 日志）
python scripts/train.py RP1-AMP-Flat --run-name baseline
python scripts/train.py RP1-AMP-Rough --run-name rough_v1

#    查看 TensorBoard（含单项奖励拆分、速度误差、WM 与 AMP 判别器曲线）
tensorboard --logdir logs/rp1_amp_dynamimic

#    支持通过 tyro 在命令行覆盖任意训练参数（完整列表见 --help）
python scripts/train.py RP1-AMP-Flat --log-dir logs/rp1_exp1 \
  --env.events.push.no-enabled --rl.amp.style-reward-scale 5.0 --rl.seed 1

# 2. 键盘实时遥控 RP1（teleop_twist_keyboard 风格，窗口顶部实时显示 cmd vs robot 速度曲线）
python scripts/gamepad_vel_play.py --ckpt logs/rp1_amp_dynamimic/ckpt_008000.pt

# 3. 固定速度演示 / 批量全向速度 GPU 无头评估
python scripts/play.py --ckpt logs/rp1_amp_dynamimic/ckpt_008000.pt --vx 1.0 --loop
python scripts/play.py --ckpt logs/rp1_amp_dynamimic/ckpt_008000.pt --eval --out logs/rp1_amp_dynamimic/eval.json

# 4. 导出部署 ONNX + YAML
python tools/export_onnx.py logs/rp1_amp_dynamimic/ckpt_008000.pt deploy/rp1_amp.onnx
```

## 目录结构

```text
amp_dynamimic_ode_mjlab/
├── ThirdParty/mjlab/         # 内置 mjlab 源码（MuJoCo-Warp 仿真引擎）
├── assets/
│   ├── rp1/                  # RoboParty RP1 (24-DoF) 常量、MJCF 与 STL 网格
│   │   ├── rp1_constants.py
│   │   ├── mjcf/
│   │   └── meshes/
│   └── motions/
│       └── amp_rp1/          # 26 段 RP1 全向行走/慢跑/侧移/转向 AMP 动作 (.pkl)
├── environment.yml           # Conda 环境配置
├── pyproject.toml            # Python 包配置 (dynamimic)
├── scripts/
│   ├── list_envs.py          # 列出所有已注册任务 ID
│   ├── train.py              # 训练入口（任务注册表 + tyro 分组 CLI）
│   ├── play.py               # 固定速度播放 & 批量 GPU 评估入口
│   └── gamepad_vel_play.py   # MuJoCo 键盘实时速度遥控与速度曲线显示
├── tools/
│   └── export_onnx.py        # ONNX + YAML 导出与数值一致性校验
└── src/
    ├── tasks/                # 任务注册表与按机器人拆分的 env_cfg / rl_cfg
    │   ├── __init__.py       # TaskSpec、register_task、list_tasks、load_task_cfg
    │   └── amp/config/rp1/
    │       ├── __init__.py   # 注册 RP1-AMP-Flat 任务
    │       ├── env_cfg.py    # RP1 _sim / _observations / _commands / _rewards / _events / _terminations
    │       └── rl_cfg.py     # RP1 AMP / WorldModel / Policy / Optim 超参数
    └── dynamimic/            # 核心算法与训练框架
        ├── __init__.py       # 绑定 assets/ 与 ThirdParty/mjlab，导出 DynaMimicRunner / Configs
        ├── config.py         # 分组配置 dataclass（EnvCfg / RlCfg / TrainCfg + YAML 落盘）
        ├── runner.py         # DynaMimicRunner（SHAC + AMP、CUDA Graph、v_gcons）
        ├── amp.py            # AMPMotionDataset（70/30 速度软匹配）、DiscMirror、AMPDiscriminator
        ├── dynamics.py       # MjModel 解析的可微拉格朗日刚体前向动力学（CRBA + RNEA）
        ├── warp_dynamics.py  # 自定义 Warp CUDA 前向/反向刚体动力学算子
        ├── networks.py       # DynaMimicWorldModel、ODE Policy、Critic
        ├── optim.py          # 可捕获 MuonAdam 与 FlatAdam
        ├── objective.py      # SHAC 想象目标函数
        ├── buffer.py         # GPU 端回放池（含 fp16 接触力旋量与判别器特征缓存）
        ├── env.py            # 基于 ThirdParty/mjlab 的 LocomotionSim 与接触力旋量采集
        ├── mdp.py            # 行走观测、软终止、站立解耦与 AMP 判别器特征
        ├── rewards.py        # 独立可微纯张量奖励函数库（同步驱动 BPTT 与 TensorBoard 单项监控）
        ├── terminations.py   # 可插拔硬/软终止函数库（支持相对地形高度）
        ├── terrains.py       # 多地形生成器封装与 GPU 可微 HeightField（高度/坡度查询）
        ├── motion.py         # 50 Hz 控制步长常量与 .pkl 动作加载器
        ├── dr.py & mirror.py # 域随机化与全链路矢状面左右镜像（状态/观测/动作/力旋量）
        ├── kinematics.py     # MJCF 解析的 PyTorch 可微前向运动学
        ├── rotations.py      # 逐元素可编译 SO(3)/四元数/6D 工具
        └── robot.py          # RobotSpec 定义与 assets/<robot> 加载器
```
