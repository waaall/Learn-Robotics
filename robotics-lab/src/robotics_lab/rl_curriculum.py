"""强化学习课程：从离散决策、膝关节反馈控制过渡到状态表示。"""

from textwrap import dedent

INTRO = {"title": "OpenAI Spinning Up · 状态、策略、回报和 MDP",
         "url": "https://spinningup.openai.com/en/latest/spinningup/rl_intro.html"}
LIMITS = {"title": "Gymnasium · 终止与时间截断",
          "url": "https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/"}
Q_LEARNING = {"title": "Watkins 与 Dayan · Q-learning（1992）",
              "url": "https://link.springer.com/article/10.1007/BF00992698"}
G1_ROOT = ("https://github.com/unitreerobotics/unitree_rl_gym/blob/"
           "276801e46c5d433564f24658bac64f254b7d2d4b/")
G1_SOURCE = G1_ROOT + "legged_gym/envs/"


def lesson(mode, title, question, summary, concepts, steps, observations, exercise, *,
           adapter, sources, examples=None):
    # 保留已有课时地址；实验对象由适配器决定，不能由旧地址推断。
    identifier = f"rl-{mode}"
    item = dict(id=identifier, experiment_id=identifier, adapter=adapter, runtime="browser",
                mode=mode, status="available", title=title, question=question, summary=summary,
                concepts=[dict(title=name, text=text, formula=formula) for name, text, formula in concepts],
                steps=steps, observations=observations, exercise=exercise, sources=sources)
    if examples:
        item["examples"] = examples
    return item


def example(index, title, code, note):
    """示例只说明公式与变量的对应关系，不参与仿真或训练。"""
    return dict(conceptIndex=index, title=title, code=dedent(code).strip(), note=note)


def introduction():
    """五段实验串联驾驶、计分、策略比较、价值回传和自主学习。"""
    return lesson(
        "loop", "什么是强化学习？", "只规定任务目标，不给出每一步的标准动作，机器人怎样学会行走？",
        "强化学习是一种通过尝试来改进决策的方法。控制程序采取动作，观察结果，再用奖励反馈调整以后的选择，目标是让整段任务的平均回报尽可能高。",
        [("谁做决定？谁计算结果？",
          "负责选动作的决策者叫智能体，第一轮由你担任。小车、轨道和运动规则属于环境。每按一次按钮，时间前进一步。第 t 步的位置 x 和速度 v 合起来叫状态 s；你选的推力指令叫动作 a。这里你能看到完整状态。",
          r"s_t=(x_t,v_t),\qquad a_t\in\{-1,0,+1\}"),
         ("怎样把任务要求变成分数？",
          "奖励是环境在一次动作之后返回的评分。下标 t+1 表示这次反馈发生在第 t 步动作之后。到达目标才有奖金；每一步付出时间成本，施加推力还要付出额外代价。数值由任务设计者设定，推力代价只是教学用的简化指标。",
          r"r_{t+1}=B_{t+1}-c-e|a_t|"),
         ("第一步扣分，为什么还要出发？",
          "策略 π 是选择动作的规则。例如：从静止开始右推，之后一直滑行。用同一起点比较不同规则时，要把从第一步到结束的奖励都算进去。这个总分叫回报 G₀；T 是这次实际走过的步数，本课每一步权重相同。",
          r"a_t=\pi(s_t),\qquad G_0=\sum_{t=0}^{T-1}r_{t+1}"),
         ("终点的奖励怎样影响第一步？",
          "奖励 r 是环境对刚才那一步的评分。动作价值 Q 是程序对长期收益的估计：在状态 s 先选动作 a，以后尽量选得好，总共能得多少分？给每个状态的左推、滑行、右推各留一格，初始都填 0。现在沿一条已经走完的轨迹，逐格修改这张表。",
          r"Q(s,a)\leftarrow r+\underbrace{\max_{a'}Q(s',a')}_{\text{下一状态的最高估计分}}"),
         ("没有现成的成功轨迹，程序怎样学习？",
          "现在清空示范用的表，让程序独立尝试。从起点开始，每走一步就用刚才的公式更新一次。训练时程序通常选估计分最高的动作，并列时随机选，有时也会随机探索。它要反复访问同一状态，才有机会用后来获得的信息修正早先的判断。",
          r"\pi^*=\arg\max_{\pi}\;\mathbb E_{\pi}[G_0]")],
        ["先右推一次，再滑行一次。第二次没有推力，为什么位置还在变？",
         "比较从静止出发时右推和滑行的评分。只看第一步，你会选哪个？",
         "先猜哪条规则得分最高，再从同一起点运行三种策略。对比步数、推力次数和回报。",
         "只给终点奖金时，第一步的即时奖励变过吗？加回过程成本后，为什么右推的估计分从 12 变成了 6？",
         "先看未训练的表现，再训练 1 轮、100 轮和更多轮。第一步的选择和整轮回报发生了什么变化？"],
        ["观察一次动作如何改变位置、速度与奖励。", "对照手写规则与学习策略的完整轨迹，区分即时奖励和长期回报。"],
        "如果每次右推都扣分，为什么学到的策略仍可能选择右推？用一条轨迹中的第一步和最后一步解释。",
        adapter="line-cart", sources=[INTRO, Q_LEARNING])


def dynamics():
    """第 02 课：从真实物理量区分状态、观测与动作。"""
    return lesson(
        "observation", "膝关节动力学、观测与力矩动作",
        "相同的关节角度下，哪些物理量决定下一步运动？",
        "固定大腿，模拟小腿与足部绕膝轴转动。比较初始角速度和驱动力矩对关节运动的影响，分析保持 30° 所需的力矩。",
        [
            ("净力矩与角加速度",
             "将小腿和足部视为一个刚体。质心竖直向下时角度 q 为零，正力矩使 q 增大。驱动力矩与外力矩之和，"
             "减去重力项和黏性阻尼项，得到净力矩。净力矩除以绕膝轴的转动惯量 I，得到角加速度。本课外力矩为零，阻尼系数 b 为 0.08 N·m·s/rad。",
             r"I\ddot q=\tau_{\rm act}+\tau_{\rm ext}-mgl_c\sin q-b\dot q"),
            ("到达目标与保持静止",
             "教学模型质量 m 为 2 kg，质心距膝轴 0.20 m，惯量为 0.12 kg·m²。静止在 30° 时，抵消重力需要 1.962 N·m。"
             "若此时撤去驱动力矩，初始角加速度为 −16.35 rad/s²；施加 2 N·m 时仍有约 +0.317 rad/s²。",
             r"\tau_{\rm hold}=mgl_c\sin q^*=2\times9.81\times0.20\times\sin(\pi/6)"),
            ("从物理状态构造策略观测",
             "关节在目标角下方时，正角速度可能使其接近目标，负角速度则使其远离。仅凭角度无法区分这两种运动。"
             "策略观测还需要反映任务：目标可变时要提供目标角；若惩罚动作变化，还需记录上一动作。",
             r"o_t=[q_t,\dot q_t,q^*,a_{t-1}]"),
            ("决策周期与物理步长",
             "驱动力矩在一次决策内保持不变，但重力矩和阻尼随关节运动变化。每隔 2 ms 积分一次，连续 10 次才完成一次 20 ms 的决策。"
             "减小物理步长时要同步增加积分次数，否则数值精度和控制频率会同时改变。",
             r"\Delta t_{\pi}=N\Delta t_{\rm phys},\qquad f_{\pi}=1/\Delta t_\pi=50\ \mathrm{Hz}"),
            ("工程对照：G1 训练与回放的策略频率",
             "Unitree RL Gym 的 G1 双腿训练配置每 4 个物理步计算一次策略动作，MuJoCo 回放配置则为 10 步。"
             "训练步长为 5 ms，回放步长为 2 ms，两者的策略周期均为 20 ms。若只复制训练配置的步数，回放的策略频率将变为 125 Hz。",
             r"4\times5\,{\rm ms}=10\times2\,{\rm ms}=20\,{\rm ms}"),
        ],
        [
            "从目标角、零角速度开始，分别施加 0 和 2 N·m。对照初始净力矩与第一个控制周期末的运动方向。",
            "选择略低于目标的角度，保持驱动力矩不变。比较大小相等、方向相反的初始角速度对应的角度轨迹。",
            "在积分精度对照中比较 2 ms 和 1 ms 两组结果。核对两组决策周期，再比较同一时刻的关节角度差。",
        ],
        [
            "角度误差为零时，关节仍可能高速经过目标。保持静止还要求角速度和净力矩同时为零。",
            "给定状态与动作后，若更早的历史仍影响下一状态或奖励的条件分布，当前状态表示就不满足马尔可夫假设。"
            "例如，存在两步指令延迟时，还需考虑未生效的指令队列。",
        ],
        "若将物理步长缩短到 1 ms，分别采用 10 步和 20 步积分，计算两组策略频率。说明哪组对照更适合单独评估积分精度。",
        adapter="knee-joint",
        examples=[
            example(0, "从动作编号换算瞬时角加速度", """
                # 角度使用弧度，力矩单位为 N·m。
                tau = torque_levels[action_id]
                gravity_torque = mass * g * com_distance * sin(q)
                ddq = (tau + external - gravity_torque - damping * dq) / inertia
            """, "q、dq、ddq 分别表示角度、角速度和角加速度。动作编号只用于查表，不能直接代入力矩方程。"),
            example(3, "在一次决策内推进多个物理步", """
                # 保持驱动力矩，按最新角度和速度重算角加速度。
                for _ in range(substeps):
                    ddq = acceleration(q, dq, tau, external)
                    dq += ddq * dt
                    q += dq * dt
            """, "dt 为物理步长。半隐式欧拉法先更新速度，再用新速度更新位置。上述循环结束后才产生下一次策略观测。"),
        ],
        sources=[
            {"title": "MIT Underactuated Robotics · 重力、阻尼与力矩受限的摆",
             "url": "https://underactuated.mit.edu/pend.html"},
            INTRO,
            {"title": "Unitree RL Gym · 训练物理步长", "url": G1_SOURCE + "base/legged_robot_config.py#L141-L145"},
            {"title": "Unitree RL Gym · G1 动作保持步数", "url": G1_SOURCE + "g1/g1_config.py#L49-L52"},
            {"title": "Unitree RL Gym · G1 回放时序", "url": G1_ROOT + "deploy/deploy_mujoco/configs/g1.yaml#L5-L8"},
        ])


def returns():
    """第 03 课：在相同轨迹上隔离奖励权重与折扣的影响。"""
    return lesson(
        "return", "奖励设计与折扣回报",
        "首次到达目标更快的轨迹，在什么条件下累计回报更低？",
        "固定关节运动轨迹，分别调整位置、速度、力矩和动作变化的权重。比较首次到达、持续停稳与控制代价。",
        [
            ("对照轨迹的生成与评价",
             "比例微分控制（PD）根据位置误差和角速度计算驱动力矩。比例项使关节接近目标，微分项抑制速度。"
             "计算结果限幅至 ±8 N·m。阻尼不足时，关节可能较早经过目标却反复振荡。若无额外重力补偿，保持非零力矩还需要一定的位置误差。",
             r"\tau_{\rm raw}=K_p(q^*-q_t)-K_d\dot q_t"),
            ("从物理量计算单步奖励",
             "一次动作执行后，用新的位置误差 e 和角速度衡量跟踪效果，用本步力矩和相邻动作差衡量控制代价。"
             "a 是力矩除以 8 N·m 得到的归一化动作。四项代价均为非负值，取负后相加；在没有越界的情况下，奖励越接近零，总代价越低。",
             r"\begin{aligned}r_{t+1}={}&-w_e(e_{t+1}/e_s)^2-w_v(\dot q_{t+1}/v_s)^2\\"
             r"&-w_\tau a_t^2-w_\Delta(a_t-a_{t-1})^2\end{aligned}"),
            ("权重与参考尺度共同决定相对代价",
             "位置与速度的参考尺度分别为 0.2 rad 和 2 rad/s。举例：误差 0.1 rad、位置权重 1 时，位置代价为 0.25；"
             "力矩 2 N·m、力矩权重 0.1 时，力矩代价仅为 0.00625。参考尺度减半与对应权重增至四倍，对该项的作用相同。",
             r"w_e(e/e_s)^2=\frac{w_e}{e_s^2}e^2"),
            ("折扣因子与时间跨度",
             "将记录窗口内的每一笔奖励按时间加权，第一步的权重为 1。折扣因子 γ 越小，后续振荡对起点回报的影响越小。"
             "在 50 Hz 下，γ 为 0.99 时，1 秒后奖励的权重约为 0.605；频率改为 100 Hz 且 γ 不变时，仅为 0.366。",
             r"G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k+1}=r_{t+1}+\gamma G_{t+1}"),
            ("工程对照：G1 的速度跟踪奖励",
             "Unitree RL Gym 的 G1 训练配置使用指数形式的平面速度跟踪项。设前向命令为 0.3 m/s、实际为 0.1 m/s，侧向误差为零。"
             "参数 tracking_sigma 为 0.25，直接作为分母，得到原始值约 0.852。再乘跟踪权重 1 和策略周期 0.02 s，单步贡献约 0.0170。",
             r"r_{\rm track}=\Delta t_\pi w_{\rm track}\exp\!\left(-\frac{\|v_{\rm cmd}-v_{\rm body}\|^2}{0.25}\right)"),
        ],
        [
            "固定一条轨迹，选择一个决策步，根据该步之后的角度、角速度和当前力矩复算各项代价。",
            "先仅保留位置项，再分别提高速度和动作变化的权重。比较不同轨迹的回报排序以及角度曲线。",
            "固定权重，降低折扣因子。比较早期误差与后期振荡对起点回报的贡献。",
        ],
        [
            "改变权重可以改变既有轨迹的评分和排序，但不会改变轨迹本身。验证奖励调整能否改善控制，需要在相同条件下重新训练。",
            "若力矩或动作变化代价过大，保持静止可能比接近目标具有更高回报。应同时报告位置误差和停稳表现。",
            "力矩平方只能作为控制代价的代理量。机械功率是力矩与角速度的乘积；估计电耗还需要驱动效率等信息。",
        ],
        "假设制动使第一步奖励减少 0.2，但在 50 步后使奖励增加 0.4，其余各步不变。比较 γ 为 0.99 和 0.95 时起点回报的变化。",
        adapter="knee-joint",
        examples=[
            example(1, "由动作后的状态和相邻力矩计算奖励", """
                # 在同一决策步核对位置、速度、力矩与动作变化。
                a, prev_a = tau / tau_limit, prev_tau / tau_limit
                position = w_pos * ((goal - q_next) / angle_scale) ** 2
                speed = w_vel * (dq_next / speed_scale) ** 2
                effort = w_tau * a ** 2
                change = w_change * (a - prev_a) ** 2
                reward = -(position + speed + effort + change)
            """, "这里仅计算过程奖励。动作差使用归一化力矩，不使用档位编号。改变参考尺度时应同步核对各分项的量级。"),
            example(3, "从窗口末尾向起点递推", """
                # 只统计记录窗口内的奖励，不估计窗口以后的收益。
                total = 0.0
                for reward in reversed(rewards):
                    total = reward + gamma * total
            """, "例如，三笔奖励依次为 −1、−0.4、−0.2，γ 取 0.9，反向递推得到 −0.2、−0.58、−1.522。"
                 "第 04 课估计持续控制的长期价值时，还要处理截断后的收益。"),
        ],
        sources=[
            INTRO,
            {"title": "Hwangbo 等 · ANYmal 力矩、关节速度与平滑代价（Science Robotics，2019）",
             "url": "https://arxiv.org/pdf/1901.08652#page=15"},
            {"title": "Unitree RL Gym · G1 奖励权重", "url": G1_SOURCE + "g1/g1_config.py#L62-L82"},
            {"title": "Unitree RL Gym · 跟踪尺度", "url": G1_SOURCE + "base/legged_robot_config.py#L109-L115"},
            {"title": "Unitree RL Gym · 速度跟踪计算", "url": G1_SOURCE + "base/legged_robot.py#L631-L639"},
            {"title": "Unitree RL Gym · 权重与周期换算", "url": G1_SOURCE + "base/legged_robot.py#L443-L453"},
        ])


def learning():
    """第 04 课：从一次在线更新过渡到冻结策略对照。"""
    return lesson(
        "mdp", "从零训练膝关节：Q-learning",
        "一次力矩选择怎样改变后续决策，如何验证训练改善了关节控制？",
        "从全零 Q 表开始，通过仿真采样和奖励更新动作价值。冻结策略后，在相同初态下比较训练前后与 PD 控制的表现。",
        [
            ("将连续关节状态映射到表格",
             "将角度相对目标的偏差分为 17 个区间、角速度分为 13 个区间，在目标角与零速附近加密。区间编号与上一力矩档位共同确定一行。"
             "该行九列对应 −8 到 +8 N·m 的九档力矩。Q(s,a) 估计先执行动作 a、之后按最优策略继续时的期望折扣回报。",
             r"s_t=\big(\operatorname{bin}(q_t-q^*),\,\operatorname{bin}(\dot q_t),\,i_{t-1}\big)"),
            ("探索率与动作选择",
             "以概率 ε 在九档力矩中均匀抽样，其余时间选择估值最高的动作，称为贪心选择。并列时随机选择。若最大值唯一、ε 为 0.1，"
             "估值最高的动作被选中的概率约为 91.1%。过程奖励均非正，未访问的零值可能高于已更新的负值，应结合访问次数判断。",
             r"P(a_{\rm greedy}\mid s)=1-\epsilon+\frac{\epsilon}{9}"),
            ("贝尔曼目标与时序差分",
             "将下一状态的最大估值乘以折扣因子 γ，再加上当前奖励，得到单步目标 y。目标与原估值之差称为时序差分误差 δ。"
             "学习率 α 决定本次修正比例。即使下一步实际选择了随机动作，本次目标仍使用下一行最大值。只有真正终止时 d 才为 1。",
             r"\begin{aligned}y&=r+\gamma(1-d)\max_{a'}Q(s',a')\\"
             r"\delta&=y-Q(s,a)\\ Q(s,a)&\leftarrow Q(s,a)+\alpha\delta\end{aligned}"),
            ("区分任务终止与采样截断",
             "目标是持续保持关节角度，首次到达不结束任务。若决策步末角度低于 −60° 或高于 90°，本次尝试失败，奖励额外减去 200，并停止估计后续收益。"
             "外部记录达到 2 秒属于截断，仍需依据重置前的末状态估计后续收益。使用下一轮的初态会混入另一条轨迹的信息。",
             r"y_{\rm term}=r,\qquad y_{\rm trunc}=r+\gamma\max_{a'}Q(s',a')"),
            ("冻结评估与离散力矩误差",
             "评估时固定 Q 表，关闭探索，保留并列时的随机选择。对照相同力矩档位的 PD。若动作长期保持 2 N·m，静态平衡角比目标约高 0.0112 rad。"
             "此时加密状态分箱无法消除力矩量化误差。连续力矩 PD 可作为额外对照，估计动作分辨率的影响。",
             r"q_{\rm eq}=\arcsin(2/3.924)\approx0.5348\ {\rm rad}"),
            ("工程对照：G1 的动作接口与参数更新",
             "本课动作直接指定力矩。Unitree RL Gym 的 G1 示例用近端策略优化（PPO）分批更新网络权重。策略根据机身与关节状态、命令、上一动作和相位输出 12 个位置偏移系数。"
             "膝关节动作 0.4 对应参考角 0.4 rad。PD 控制器根据位置误差和角速度计算力矩，再限幅。",
             r"q_d=0.3+0.25a,\qquad \tau_{\rm raw}=150(q_d-q)-4\dot q"),
        ],
        [
            "记录全零 Q 表的冻结评估结果。执行一次学习更新，按当前奖励、后继最大估值、折扣因子和学习率复算新值。",
            "增加训练轮数，比较同一初态下的角度、角速度和力矩轨迹。对照训练前后及 PD 基线的末段停稳表现。",
            "每次从零开始，单独改变学习率、探索率或折扣因子。控制训练预算，比较冻结策略的跟踪误差与失败率。",
        ],
        [
            "首轮从竖直下垂、静止开始。之后在 0 至 0.9 rad 和 −1 至 1 rad/s 的范围内随机抽取初态，上一力矩归零。随机初态影响状态覆盖，探索率影响各状态下的动作覆盖。",
            "学习率过大时，同一格的估值可能反复波动；探索不足时，某些档位的访问次数可能接近零。估值稳定不代表动作覆盖充分。",
            "末尾连续 0.3 秒保持角度误差不超过 0.03 rad、角速度大小不超过 0.1 rad/s，才计为停稳。失败轨迹应单列，避免提前结束造成误判。",
            "本实验只训练一个目标角。即使多个初态均能停稳，也不足以证明策略能跟踪新目标、控制多关节或直接用于实机。",
        ],
        "在 G1 算例中保持动作 0.4、实测角度 0.35 rad 不变，分别代入 +1 和 −1 rad/s 的角速度。计算限幅前力矩，说明两者差异来自哪一项。",
        adapter="knee-joint",
        examples=[
            example(1, "根据当前状态选择力矩档位", """
                # 并列最大值等概率选取，避免全零表总是选中第一列。
                row = Q[s]
                best = np.flatnonzero(row == row.max())
                explore = rng.random() < epsilon
                action = rng.integers(len(row)) if explore else rng.choice(best)
                torque = torque_levels[action]
            """, "Q 表只提供动作估值。驱动力矩由选中档位确定，下一状态由第 02 课的动力学计算，奖励按第 03 课的分项计算。"),
            example(2, "用一条仿真转移更新一格 Q 值", """
                # s_next 取重置前的状态，只有真实终止才去掉后继价值。
                future = 0.0 if terminated else Q[s_next].max()
                target = reward + gamma * future
                delta = target - Q[s, action]
                Q[s, action] += alpha * delta
            """, "算例：原值 −1，奖励 −0.2，后继最大值 −0.5，γ 为 0.9，α 为 0.2。目标为 −0.65，误差为 +0.35，"
                 "新值为 −0.93。即时奖励为负，但目标高于原估值，因此动作价值上升。"),
        ],
        sources=[
            Q_LEARNING, LIMITS,
            {"title": "Schulman 等 · PPO 的采样与分批更新", "url": "https://arxiv.org/abs/1707.06347"},
            {"title": "Unitree RL Gym · G1 策略观测", "url": G1_SOURCE + "g1/g1_env.py#L61-L88"},
            {"title": "Unitree RL Gym · G1 关节配置与 PPO", "url": G1_SOURCE + "g1/g1_config.py#L4-L100"},
            {"title": "Unitree RL Gym · 训练端力矩计算", "url": G1_SOURCE + "base/legged_robot.py#L291-L302"},
        ])


def coverage():
    """用相同回放对照状态表示，再用固定转移预算比较独立训练的策略。"""
    return lesson(
        "coverage", "状态分箱、样本覆盖率与控制精度",
        "回放中存在方向相反的制动动作。如何区分分箱合并、样本不足与力矩档位的影响？",
        "从第 04 课末段振荡的记录出发，将同一批样本映射到不同分箱，再按相同采样预算重新训练，比较停稳率和角度误差。",
        [
            ("同一状态行中的动作冲突",
             "默认 10,000 回合的零位回放中，第 87 和 89 步的上一力矩都是 2 N·m。两步角度相近，角速度却分别约为 +0.150 和 −0.182 rad/s。"
             "原策略分别输出 0 和 4 N·m。比较时应取动作前的状态；动作后的角速度已包含本次驱动力矩的影响。",
             r"b_t=\big[B_q(q_t-q^*),\,B_v(\dot q_t),\,i_{t-1}\big],\quad a_t=\arg\max_j Q(b_t,j)"),
            ("中心箱宽度与制动方向",
             "粗分箱将绝对值不超过 0.35 rad/s 的角速度归入同一箱，原表的阈值为 0.10 rad/s。两条记录在粗表中合并，"
             "仅依赖行号的策略不能根据速度方向分别选动作。即使随机选取不同动作，条件分布仍然相同。原表已经区分这两步，"
             "因此原策略的振荡不能归因于这两步被合并。",
             r"B_v(v)=m+\operatorname{sgn}(v)\sum_{j=1}^{m}\mathbf1[|v|>d_j]"),
            ("表容量与动作覆盖率",
             "设两轴分别有 n 个角度箱和 m 个角速度箱。每种上一力矩都需要独立的状态行，每行又有九个动作。"
             "原表完整容量为 17 × 13 × 9 × 9 = 17,901。图中固定上一力矩，仅剩 1,989 个状态动作组合。"
             "同一组合重复 100 次会增加样本数，但覆盖率的分子只增加一次。",
             r"M=n\,m\,K_{\rm prev}K_{\rm act},\qquad C=\frac{\sum_{b,a}\mathbf1[N(b,a)>0]}{M}"),
            ("训练访问与评估回放",
             "热图颜色表示进入一个状态箱的次数，覆盖率还区分当前动作。训练时随机探索会增加动作种类；冻结回放通常集中在估值较高的动作。"
             "比较同一行的两套计数，若某档在训练中更新过、在回放中没有出现，只能说明这一批回放没有选中该档。",
             r"N(b,a)=\sum_t\mathbf1[b_t=b,\ a_t=a],\qquad N(b)=\sum_a N(b,a)"),
            ("固定采样量下的重新训练",
             "全域加密在两轴各有限区间增加中点；低速加密仅在靠近零速的两个正负对称区间增加中点。"
             "分箱越细，同一格内的状态差异可能越小，每格可得到的样本也可能越少。平均次数包含未访问组合，无法反映局部稀疏性。"
             "同一批回放重新分箱只能展示信息损失。策略表现必须由新表独立训练后评估。",
             r"\bar N=T/M,\qquad E_q=\sqrt{\frac1L\sum_{t=1}^L(q_t-q^*)^2}"),
            ("从查表到共享特征：Cassie 的历史观测",
             "若在原表中再增加一个九档历史动作，容量将扩大九倍。Li 等的 Cassie 控制器采用另一种表示：一维卷积网络编码 2 秒的输入输出历史，"
             "多层感知机同时处理短期历史、参考动作与命令。33 Hz 策略输出 10 个电机位置目标，低通滤波后由 2 kHz 的 PD 环计算力矩。"
             "该系统直接输出位置参考。下一课先保留九档力矩，用共享网络估计各档动作价值。",
             r"M_{\rm new}=9M,\qquad Q_\theta(x_t,\cdot)\in\mathbb R^9\quad\text{（第 06 课）}"),
        ],
        [
            "选择默认 10,000 回合、零位静止初态。在粗分箱和原表中定位第 87、89 步，核对上一力矩、角速度和行号。",
            "保持所选步不变，切换低速与全域加密。核对两图的样本总数、已访问组合和分母，再检查原表的训练访问次数。",
            "在 10 万与 50 万步预算下分别重训。比较相同种子的训练覆盖率、均方根误差、停稳率和越界率，再比较种子之间的差异。",
        ],
        [
            "覆盖率的分母包含当前任务可能无法到达的组合，较低的全局覆盖率不能单独证明目标附近缺少样本。",
            "细化分箱不改变可选力矩。如果同一行已充分访问，仍需核对相邻档位的估值差、动作切换和实际保持力矩。",
            "启用三个种子时，每行独立训练。八组固定初态只用于课堂对照，不代表未见工况或实机性能。",
        ],
        "若粗表覆盖率较高、角度误差较小，停稳率却较低，结合末段速度和动作记录提出一个可验证的解释，并给出一项对照。",
        adapter="knee-joint",
        examples=[
            example(1, "按绝对值阈值和符号计算角速度箱号", """
                # edges 是从小到大排列的正阈值，恰好落在阈值时归入内侧。
                inner = sum(abs(dq) > edge for edge in edges)
                speed_bin = len(edges) + (inner if dq >= 0 else -inner)
            """, "中心箱的编号为正阈值个数。原表有 6 个正阈值，约 +0.150 和 −0.182 rad/s 分别对应 7 号与 5 号箱。"),
            example(3, "在同一上一力矩切片内累计每档动作", """
                # 各输入数组按同一批回放转移排列，索引来自动作前状态。
                keep = previous_index == selected_index
                counts = np.zeros((n_angle, n_speed, n_actions), dtype=int)
                np.add.at(counts, (q_bin[keep], v_bin[keep], action[keep]), 1)
                heatmap = counts.sum(axis=-1)
                coverage = np.count_nonzero(counts) / counts.size
            """, "热图对当前动作求和，覆盖率在求和之前计算。若先把动作合并，结果只反映状态覆盖率。"),
        ],
        sources=[
            Q_LEARNING,
            {"title": "Li 等 · Cassie 的双历史控制器，图 3", "url": "https://arxiv.org/html/2401.16889v1#S5"},
            {"title": "Cassie 行走控制研究 · IJRR", "url": "https://doi.org/10.1177/02783649241285161"},
        ])


def reinforcement_course():
    lessons = [introduction(), dynamics(), returns(), learning(), coverage()]
    for i, item in enumerate(lessons):
        item["prerequisites"] = lessons[i - 1]["title"] if i else "基础代数，无需强化学习经验"
    return dict(id="reinforcement-learning", title="强化学习与人形机器人运动控制",
                subtitle="从决策到单关节控制与状态表示", level="入门", robot="小车与单自由度膝关节",
                description="从离散决策过渡到关节仿真，分析运动、奖励与策略更新的关系。", lessons=lessons)
