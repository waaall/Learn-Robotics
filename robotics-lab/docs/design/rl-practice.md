# G1 训练参数实读：从一条速度命令到一次 PPO 更新

[课程总纲](reinforcement-learning.md) · [关节与奖励](rl-foundations.md) · [算法](rl-algorithms.md) · [整机行走](rl-locomotion.md) · [部署](rl-deployment.md)

**诊断案例：前向速度命令为 0.3 m/s，实际速度偏低，速度跟踪奖励仍然较高。**

本文依据同一版本的公开训练代码，依次核对观测、动作、控制周期、奖励、策略更新与评估。示例帧采用假设数值说明计算过程，不代表实测故障。

## 系统版本与证据来源

依据 [Unitree RL Gym 固定提交 276801e](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b) 的 G1 双腿 12 动作配置，和仓库[现有 G1 仿真适配](humanoid.md)采用的上游版本一致。以下区分三类信息：

- **源码事实**：类的默认配置、继承关系、运算顺序和接口；运行时允许覆盖的值以实际配置为准。公开配置不能证明随附权重当初使用了全部默认参数。
- **代入结果**：在上述默认值和给定示例输入下，用几行等价的标量计算解释数量级。代码只为阅读，省略张量批次、类型和环境管理。
- **诊断假设**：解释某类现象可能由什么造成，以及看哪组对照才能区分。它们不构成对这份权重或任何实机的故障结论。

## 1 · 速度命令、网络输入与实际速度

**对应 02、06、19、23 课。** 训练时，G1 的 Actor 读取 47 维输入。Critic 所用的特权观测还多出 3 维基座线速度。策略要追踪的命令和仿真器测出的实际速度，在不同位置参与计算。[观测拼接](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_env.py#L61-L88) · [训练配置](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_config.py#L20-L23)

| Actor 输入 | 维数 | 核对项 |
|---|---:|---|
| 机身角速度、机身系重力方向 | 3 + 3 | 轴方向、四元数顺序、角速度单位 |
| 前向、侧向、偏航命令 | 3 | 原始命令、平滑后的命令与缩放后的输入 |
| 相对默认姿态的关节角、关节速度 | 12 + 12 | 零位、关节顺序、缩放是否执行了两次 |
| 上一动作 | 12 | 保存的是动作空间的值，还是弧度目标 |
| 步态相位正弦和余弦 | 2 | 相位是否按真实策略周期推进，是否在正确时刻重置 |

线速度命令的默认缩放为 2，关节角速度缩放为 0.05。假设送入观测构造器的前向命令为 0.3 m/s，膝关节速度为 4 rad/s，则相应通道在加噪声前是 0.6 和 0.2。若日志记录的是缩放后的 0.6，须先还原为 0.3 m/s。直接与实际速度 0.1 m/s 相减，会将 0.2 m/s 的跟踪误差误计为 0.5 m/s。[观测尺度](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot_config.py#L116-L134)

**逐层核对。** 按时间戳对齐请求命令、进入控制器的物理命令、网络输入和实际速度。若前两者产生偏差，先检查输入处理；若物理命令与网络输入换算相符，而实际速度偏低，再检查策略和执行器。实际速度用于奖励计算，但未直接进入该版本的 Actor 输入。

**本仓库仿真记录的适用范围。** [既有 G1 验证](../validation/humanoid.md)记载，默认策略连续运行 10 秒，平面位移约 2.36 m。直接用 2.36 除以 10 得到 0.236 m/s，这是净位移长度与全程用时之比。[本地控制器](../../src/robotics_lab/humanoid.py)启动时平滑改变速度命令，并用一秒从站姿过渡到策略控制。全程位移与用时之比包含起步过程，也没有保留运动方向。评估 0.3 m/s 命令的稳态跟踪精度时，应截取命令稳定后的片段，逐帧比较同坐标系下的前向速度。原记录没有给出这段误差，不能据此断定策略稳态偏慢。

## 2 · 不同物理步长下的 50 Hz 策略周期

**对应 02、11、14、28 课。** `decimation` 表示一个策略动作覆盖多少物理步。下表来自[训练基础配置](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot_config.py#L141-L145)、[G1 的控制配置](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_config.py#L33-L52)及[官方 MuJoCo 回放配置](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_mujoco/configs/g1.yaml)。

| 环境 | 物理步长 | 动作保持步数 | 策略周期 |
|---|---:|---:|---:|
| Isaac Gym 训练配置 | 5 ms | 4 | 20 ms |
| MuJoCo 回放配置 | 2 ms | 10 | 20 ms |
| 错配算例：只复制训练步数 | 2 ms | 4 | 8 ms |

```python
# 时间统一换成秒。相同的策略频率可以对应不同物理积分步数。
policy_dt = sim_dt * decimation
policy_hz = 1 / policy_dt
phase = (step_count * policy_dt % gait_period) / gait_period
```

前两行都每秒决策 50 次。但训练端[每个物理步都重算 PD 力矩](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot.py#L50-L67)，积分和反馈更新间隔仍不同。第三行已变成 125 Hz。若相位发生器仍按每步 20 ms 推进，[源码中 0.8 秒的相位周期](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_env.py#L49-L58)只需实际 0.32 秒就会走完；若使用正确时间戳，相位周期仍是 0.8 秒，但每周期输入网络的次数改变了。

**对训练的另一层影响**：要让相同物理时间后的奖励保留同样权重，改变策略周期时，折扣要按时间换算：

$$
\gamma_{\rm new}=\gamma_{\rm old}^{\,\Delta t_{\pi,\rm new}/\Delta t_{\pi,\rm old}}
$$

从 20 ms 改为 8 ms，原折扣 0.99 对应约 0.996。这个换算只保持折扣时间尺度，不会自动修正控制带宽、动作平滑代价、采样时间窗或策略历史。

## 3 · 从策略动作 0.4 到膝关节力矩

**对应 04、14、23 课。** 在这一版本的 G1 位置控制方案中，膝关节默认角为 0.3 rad，`action_scale=0.25`，膝关节 $K_p=150$、$K_d=4$。动作是相对默认姿态的偏移系数，每次从默认角重新映射，不逐拍累加。[关节配置](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_config.py#L4-L52) · [训练端力矩计算](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot.py#L291-L301)

```python
# 训练仿真的一个关节；action 是已经过动作裁剪的值。
q_target = default_angle + action_scale * action
tau_raw = kp * (q_target - q) - kd * dq
tau = max(-tau_limit, min(tau_raw, tau_limit))
```

假设动作 0.4，实角 0.35 rad、角速度 +1 rad/s。目标为 0.4 rad，比例项提供 7.5 N·m，阻尼项扣去 4 N·m，限幅前为 3.5 N·m。若速度方向相反，则为 11.5 N·m。**同一动作在不同物理状态下产生不同力矩。**

动作缩放和比例增益都能放大动作引起的力矩变化，但 $K_p$ 还改变关节偏离参考位置时的反馈刚度。若力矩长时间达到上限，应先比较限幅前后力矩、实际速度和关节误差。同时提高动作缩放和比例增益，难以区分动作幅度不足和执行器饱和的影响。

[该版实机示例](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_real/deploy_real.py#L170-L192)下发关节目标位置与增益，并把前馈力矩字段设为零。该字段为零不表示电机没有输出力矩。上面的仿真算例也不能直接当作驱动器内部的实测力矩。

## 4 · 速度误差、跟踪奖励与总回报

**对应 03、24、27 课。** 该版训练程序直接比较平面速度命令与机身系实际线速度。参数 `tracking_sigma` 在分母直接使用，配置值为 0.25；第 24 课用的是尺度的平方，两处参数的数值不能直接互换。[奖励实现](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot.py#L631-L639) · [基础配置](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot_config.py#L109-L115)

$$
r_{\rm track}=\exp\left(-\frac{\|v_{\rm cmd,xy}-v_{\rm body,xy}\|^2}{0.25}\right)
$$

假设没有侧向误差，命令恒为 0.3 m/s：

| 实际前向速度 | 跟踪原始值 | 距离满分还差多少 |
|---:|---:|---:|
| 0 m/s | 0.698 | 0.302 |
| 0.1 m/s | 0.852 | 0.148 |
| 0.3 m/s | 1.000 | 0 |

从 0.1 m/s 提速到 0.3 m/s，跟踪原始值最多增加约 0.148。若提速同时增大姿态偏差、足端滑移和动作代价，慢速轨迹的累计回报可能更高。可通过比较相同时间窗内的加权分项检验这一假设。

从原始跟踪值到最终奖励，需要核对三处计算：

1. [G1 分项系数](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_config.py#L62-L82)中 `tracking_lin_vel=1.0`，但[非零系数还会乘策略周期](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot.py#L443-L453)。0.852 对应的一步贡献约为 0.0170。
2. [`action_rate`](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot.py#L607-L609)求动作差的平方和，没有除以时间。若保持同一条平滑动作曲线并把采样周期减半，单步差分近似减半，平方项约为原来的四分之一。该实现再乘步长累加，同样时长的这项总代价也约为四分之一。
3. [奖励汇总](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot.py#L153-L165)先累计普通分项，默认把负总和裁到零，最后再加已启用的终止项。因此分项日志之和可能不同于学习器收到的奖励。若多个动作对应的总奖励均被裁剪为零，继续增加某项惩罚可能不会改变它们的即时奖励差异。

**速度偏低的诊断顺序**：先只筛选稳定的非零命令段，比较实际速度、支撑足滑移、分项和被裁成零的比例。再固定其余条件，改变跟踪尺度或某一项权重，分别看旧轨迹重新计分和重新训练后的行为。前者检查激励，后者检查学习结果。

## 5 · PPO 的并行样本量与单环境采样时长

**对应 11–13、25–26 课。** 依据[基础环境并行数](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot_config.py#L1-L10)、[PPO 基类默认值](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot_config.py#L171-L198)和 [G1 覆盖项](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_config.py#L83-L100)，假设不额外覆盖配置：

| 配置或推导量 | 数值 | 实际含义 |
|---|---:|---|
| `num_envs × num_steps_per_env` | 4096 × 24 | 每轮采集 98,304 条转移 |
| 单环境采样时长 | 24 × 0.02 = 0.48 s | 一段样本只覆盖 0.8 s 相位周期的 60%，若中途重置，同回合片段更短 |
| `num_learning_epochs × num_mini_batches` | 5 × 4 | 正常遍历全部批次时，一轮共 20 次小批优化，并未新增交互 |
| `gamma`、`lam` | 0.99、0.95 | GAE 中第 20 步后 TD 误差的系数约为 0.293，前提是片段足够长且未重置 |
| `clip_param`、`desired_kl` | 0.2、0.01 | 前者用于概率比的裁剪目标；后者是自适应更新的参考值，不是关节幅度限制 |

**不能把并行总量当成单条长轨迹。** 更多并行环境有助于覆盖不同初态，但无法延长单环境的 0.48 秒采样窗口。若制动过程超过该时长，批内单条轨迹只能覆盖其中一部分。批尾可通过后继价值估计更远的后果；若估计恰在换步时偏差很大，就要按步态相位查看价值误差。该配置使用 LSTM，采样窗口结束和回合结束也要区分，不能默认每 24 步清空策略记忆。

## 6 · 扰动模型：直接设置速度与施加外力

[这版训练代码的 `_push_robots`](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot.py#L338-L351)给选中环境的基座水平速度**赋一个随机新值**，配置中的 `max_push_vel_xy` 是速度范围参数。若原来前进 0.7 m/s，新值为 0.2 m/s，速度改变量是 −0.5 m/s。不能把 0.2 当成增加量，更不能解释成 0.2 N。

[本平台 G1 扰动课](humanoid.md)使用的是一段有持续时间的外力波形。两者都能研究恢复，但若把结果放在同一张图上，应先对齐受扰前状态、步态阶段、扰动后的实际速度变化及恢复定义。参数名 `push` 相同，实际施加的物理量和单位不同。
