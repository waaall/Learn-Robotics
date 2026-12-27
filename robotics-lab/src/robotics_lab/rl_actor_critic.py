"""第 10 课：从同状态的配对仿真推导价值、优势和两条参数更新路径。"""

from .rl_lesson import example, lesson


def actor_critic(limits_source, g1_source):
    return lesson(
        "actor-critic", "Actor-Critic、状态价值与时序差分",
        "第 09 课首批第 8 步的相对评分为 +44.15。从同一角度、速度和上一力矩出发，固定这次动作后，平均回报如何变化？",
        "用配对仿真区分单次回报与动作优势。冻结策略单独拟合价值网络，再比较留一基线、蒙特卡洛价值基线与一步 TD 的实际更新和闭环表现。",
        [
            ("从同一起点到不同的动作前状态",
             "实验 01 复现第 09 课种子 42 的首批。第 1 组四条轨迹起点相同，但第 8 步前的速度分别约为 0.718、−0.307、−1.779、−1.295 rad/s。"
             "轨迹 1 施加 −4.233 N·m，速度降到 −0.143 rad/s。其回报高于其余三条的均值。这一比较同时包含前七步造成的状态差异和后续随机动作的影响。",
             r"b_7=-106.8249,\qquad G_7-b_7=-62.6733-(-106.8249)=44.1516"),
            ("回报的时间起点与剩余步数",
             "公式从 t = 0 计时，页面第 8 步对应 t = 7。G 从本步奖励开始累加，下一步奖励乘一次 γ。T 是实际执行步数，越界可使 T 小于 100。"
             "令 s 包含当前角度、速度、上一力矩和剩余步数。即使前三项相同，还剩 93 步与只剩 1 步的期望回报也可能不同。原 Actor 沿用前三项，Critic 额外读取时间。",
             r"G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k+1},\qquad s_t=(q_t,\dot q_t,\tau_{t-1},100-t),\quad \gamma=0.92"),
            ("从加权平均到条件期望",
             "假设某状态下有两种后续结果，回报 −2 和 −8 的概率分别为 3/4 和 1/4，长期平均为 −3.5。竖线右侧写固定的条件，左侧写需要平均的随机量。"
             "真实膝关节策略有连续动作，无法逐个枚举所有序列。固定当前状态，让策略重新采样，按实际出现的频率估计平均回报。这类用随机样本求平均的方法称为蒙特卡洛法（MC）。",
             r"\mathbb E[G\mid s]=\sum_i p_i(s)g_i,\qquad \tfrac34(-2)+\tfrac14(-8)=-3.5"),
            ("状态价值 V 与动作价值 Q",
             "V 表示给定状态、从现在起都按当前策略 π 采样的平均回报。Q 还指定当前动作 a，下一步起再按 π 采样。这里 a 是压缩后的归一化动作，对应 8a N·m。"
             "实验 02 从完全相同的动作前状态分出两组。固定首步直接向模拟器传入力矩，后续都按各自的新状态计算分布。第 08 课 DQN 的最大化目标与这里按策略求平均不同。",
             r"V^\pi(s)=\mathbb E_\pi[G_t\mid s_t=s],\qquad Q^\pi(s,a)=\mathbb E_\pi[G_t\mid s_t=s,a_t=a]"),
            ("从动作平均到优势函数",
             "先按首步动作分组，每组均值为 Q，再按该动作的概率加权就得到 V。对连续动作把求和换为积分。"
             "优势 A 比较指定首步与按策略随机选择首步的期望回报。把所有动作的优势再按策略平均，V 是固定量，结果为零。力矩扫描的九个点没有按策略密度加权，不能直接取算术平均来验证。",
             r"V^\pi(s)=\int_{-1}^{1}\pi(a\mid s)Q^\pi(s,a)\,da,\quad A^\pi=Q^\pi-V^\pi,\quad \mathbb E_{a\sim\pi}[A^\pi(s,a)]=0"),
            ("第 8 步：三种差值的含义",
             "分支种子 17393，取 4096 对。首步随机的均值约 −42.1871，首步固定为原动作的均值约 −51.8908。"
             "原轨迹与同状态均值之差为 −20.4862，仍包含这一次后续采样的波动。配对均值之差约 −9.7037。回到第 4 步，即时奖励 −2.7074，估计优势却为 +13.1392：与策略平均相比，未来总损失减少。",
             r"\widehat A=\widehat Q-\widehat V\approx-9.7037,\qquad G_7-\widehat V\approx-20.4862,\qquad G_7-b_7\approx44.1516"),
            ("配对差值与抽样误差",
             "每对分支从第二步起共用标准噪声，动作仍由各自的状态决定。每对得到一个回报差 D。各对独立抽样时，均值方差是单对方差的 1/N。"
             "先减去样本均值，将偏差平方求和，除以 N−1 得到样本方差，再除以 N 并开平方，得到均值的估计标准误。第 8 步约为 0.0955。只有一对时无法估计；配对形成的相关性不能忽略。",
             r"D_i=G_i^{\rm fixed}-G_i^{\rm policy},\quad \bar D=\frac1N\sum_iD_i,\quad {\rm SE}(\bar D)=\sqrt{\frac{\sum_i(D_i-\bar D)^2}{N(N-1)}}"),
            ("用一个函数近似状态价值",
             "对每一步都做数千次分支仿真代价很高。实验 03 固定策略，用一批状态和后续回报拟合函数 Vφ，φ 表示所有价值参数。"
             "同状态的回报可能不同。令 μ 为这些回报的均值，在 G−v 中加减 μ，展开平方。交叉项含有 G−μ 的平均值，等于零。第一项与预测 v 无关，因此平方误差在 v = μ 时最小。",
             r"\mathbb E[(G-v)^2\mid s]=\underbrace{\mathbb E[(G-\mu)^2\mid s]}_{\text{回报方差}}+(\mu-v)^2,\quad \mu=V^\pi(s)"),
            ("从四个输入到一个预测值",
             "角差除以 0.2 rad，速度除以 2 rad/s，上一力矩除以 8 N·m，剩余步数除以 100。第 8 步得到 (−1.46679, 0.35909, 0.21195, 0.93)。"
             "每个隐藏单元将输入乘权重、求和、加偏置，再把负值置零。32 个单元的输出加权求和并加输出偏置 c。最后一层不使用 ReLU，因为回报可为负。初值约 +0.11266，尚未拟合。",
             r"z_j=b_j+\sum_{i=1}^{4} W_{ji}x_i,\quad h_j=\max(0,z_j),\quad V_\phi=c+\sum_{j=1}^{32}v_jh_j"),
            ("从预测误差到输出层梯度",
             "把目标 y 暂时当常数。预测偏高时 e 为正，梯度下降会减小输出偏置。误差平方乘 1/2，求导时系数 2 正好消去。"
             "输出权重 vⱼ 增加一点，预测变化量就是该增量乘 hⱼ。按链式法则，损失对 vⱼ 的导数为 e hⱼ。默认未训练的第一个单元 h₁ ≈ 0.18447，用原回报作目标时 e ≈ 62.78598，乘积约 11.58192。",
             r"e=V_\phi-y,\quad \ell_V=\tfrac12e^2,\quad \frac{\partial\ell_V}{\partial c}=e,\quad \frac{\partial\ell_V}{\partial v_j}=e\,h_j"),
            ("反传到隐藏层并用差分检验",
             "从输出向前依次乘以 vⱼ、ReLU 斜率和输入 xᵢ。第一个单元的输出权重为 −0.02499，角差输入为 −1.46679，两者均为负，所得梯度约 +2.30126。"
             "只移动待测参数，在正负两侧重算损失，目标始终固定。切换至未激活单元观察零梯度。折点处本实验取零，差分跨过折点时可能不一致。",
             r"\frac{\partial\ell_V}{\partial W_{ji}}=e\,v_j{\bf1}_{z_j>0}x_i,\qquad \ell'(w)\approx\frac{\ell(w+\epsilon)-\ell(w-\epsilon)}{2\epsilon}"),
            ("独立拟合与验证集读数",
             "两份 Critic 从相同参数开始，在另采的固定训练集上迭代；一份用 G，另一份用下文的一步目标。第 09 课首批作为验证集，不参与单训更新。"
             "对每个验证步计算预测与 G 的差，平方求平均再开方，单位与回报相同。MC 单训 100 轮后，该值从 95.468 降至 27.560。第 8 步预测 −47.7534，与分支均值仍有差距。此时策略从未更新。",
             r"{\rm RMSE}_G=\sqrt{\frac1M\sum_{i=1}^M(V_\phi(s_i)-G_i)^2}"),
            ("将回报拆成一步奖励与后续回报",
             "在 G 的展开式里单独取出第一项，其余各项都含 γ。提出一个 γ 后，括号里恰好是从下一时刻开始的回报。"
             "有任务内后继时 m = 1；越界或完成本课规定的 100 步时 m = 0，仍保留当步奖励。仿真记录用 truncated 标记时间窗到达；若任务仍在继续、仅采集器提前切段，应保留后继估值。",
             r"G_t=r_{t+1}+\gamma(r_{t+2}+\gamma r_{t+3}+\cdots)=r_{t+1}+\gamma m_tG_{t+1}"),
            ("条件平均得到 Bellman 关系",
             "固定当前状态与动作，对上式两边取平均。已知下一状态后，后续按 π 执行；状态包含预测未来所需的信息，因此后续回报的条件均值是下一状态的 V。"
             "把这一均值代回外层平均就得到 Q。再对本步动作求平均得到 V 的递推关系。本仿真中给定状态和动作后转移确定，若转移随机，还需对奖励与后继状态的分布取平均。",
             r"Q^\pi(s,a)=\mathbb E[r+\gamma mV^\pi(s')\mid s,a],\qquad V^\pi(s)=\mathbb E_\pi[r+\gamma mV^\pi(s')\mid s]"),
            ("一步自举、TD 误差与优势",
             "用采集时的下一状态预测代替未知的后续均值，称为自举。用新目标减去原预测，得到时间差分（TD）误差 δ。若预测准确，上一式减去当前 V 后，δ 在固定状态与动作下的期望正是优势。"
             "实验 04 初始读数为 −2.13651 + 0.92 × 0.17689 − 0.11266 ≈ −2.08644。将后继估值提高 3，δ 增加 2.76，评分变正，当步奖励保持不变。",
             r"y_t=r_{t+1}+\gamma m_tV_{\rm old}(s_{t+1}),\quad \delta_t=y_t-V_{\rm old}(s_t),\quad \mathbb E[\delta^{V^\pi}\mid s,a]=A^\pi(s,a)"),
            ("近似价值引入的误差",
             "把旧网络写成真实价值加预测误差 η，代入 TD 式并合并同类项。当前估值偏高使评分降低，后继估值偏高使评分上升。不同动作可到达误差不同的后继状态。"
             "MC 使用完整后续采样，波动可能较大；TD 减少对远期随机动作的直接依赖，但后继估值不准会引入偏差。每步少采后续样本也不保证训练更稳定。",
             r"\eta=V_{\rm old}-V^\pi,\qquad \delta^{V_{\rm old}}-\delta^{V^\pi}=\gamma m\eta(s')-\eta(s)"),
            ("状态基线为何保留期望策略梯度",
             "回到第 09 课。固定动作前状态，将与当前动作无关的基线 b 提到积分外。概率密度乘对数密度的导数等于密度的导数；密度积分恒为 1，其导数为 0。"
             "因此减去冻结的状态基线不改变期望梯度，即使它还不准确。留一基线给定起点和历史后也独立于本条当前抽样。一次评分符号不同不能据此判定梯度有偏。后继估值依赖动作，不能套用这一消去过程。",
             r"\mathbb E_{a\sim\pi_\theta}[b(s)\nabla_\theta\log\pi_\theta(a\mid s)]=b(s)\nabla_\theta\int\pi_\theta(a\mid s)\,da=0"),
            ("三种方案保留相同的策略目标",
             "优化从起点算起的期望折扣回报。第 09 课将轨迹概率分解为各步策略密度的乘积，取对数后变成和；动作之前的奖励对该步得分函数的期望贡献为零。"
             "从起点折扣到本步仍需乘 γ 的 t 次方。实验 05 依次采用 G 减留一均值、G 减旧 V、一步 TD 误差。首批第 8 步乘上 0.92 的 7 次方，三种权重分别为 +24.62981、−35.02494、−1.16391。",
             r"\nabla_\theta J=\mathbb E_\pi\!\left[\sum_t\gamma^tG_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right],\quad w_t=\gamma^t\widehat A_t"),
            ("Actor：沿对数密度求导",
             "最小化损失时加负号，使更新方向对应回报上升。sg 表示只取数值，反传时导数为零。固定采到的 u，tanh 的密度换算项与均值参数无关。"
             "对高斯指数中的负平方项求导，得到 (u−μ)/σ²；均值偏置的导数为 1。单条轨迹内先求和，再对 B = 32 条轨迹平均。可切换参数，用差分复算第 09 课的两行梯度。",
             r"L_\pi=-\frac1B\sum_{i,t}{\rm sg}(w_{it})\log\pi_\theta(a_{it}\mid s_{it}),\quad \partial_{b_\mu}\ell_\pi=-w_t\frac{u_t-\mu_t}{\sigma_t^2}"),
            ("Critic：固定目标的半梯度",
             "MC 目标为 G。TD 目标中的后继估值来自同一网络的旧快照，只沿当前状态的预测求导，这称为半梯度。若目标也反传，导数还会含有后继网络路径，更新规则会改变。"
             "价值损失按有效步数 M 平均。TD 的输出偏置梯度为 −δ；Actor 的权重则是 γ 的 t 次方乘 δ。两个优化器不共享参数、梯度或历史矩，也不对仿真器求导。",
             r"L_V=\frac1{2M}\sum_{i,t}\left[V_\phi(s_{it})-{\rm sg}(y_{it})\right]^2,\quad \nabla_\phi\ell_V=(V_\phi-y)\nabla_\phi V_\phi"),
            ("从整批梯度到参数更新",
             "第 07 课的 Adam 对梯度和梯度平方分别取指数移动平均，再校正初始化的影响。首轮校正后两项为 g 与 g²。"
             "默认 MC 方案首轮的均值偏置整批梯度约 −261.266，价值输出偏置梯度约 +78.665。学习率分别为 0.03、0.035，更新后从零变为约 +0.03、−0.035。后续按新策略重新采样。",
             r"p_{k+1}=p_k-\alpha\frac{\widehat m_k}{\sqrt{\widehat v_k}+10^{-8}},\quad \widehat m_k=\frac{m_k}{1-0.9^k},\quad\widehat v_k=\frac{v_k}{1-0.999^k}"),
            ("冻结控制与机器人接口",
             "实验 06 关闭探索时只用 Actor 的均值输出直接产生力矩，模拟器推进膝关节。Critic 与奖励不参与控制。相同初态下检查末 15 步的角差、速度与扰动恢复，再更换训练种子。"
             "工程对照：RSL-RL v1.0.2 的 act_inference 只运行 Actor，evaluate 单独调用 Critic。Unitree RL Gym 的 G1 示例在特权观测中额外加入机身线速度，策略输出位置偏移，经关节反馈生成力矩。本课没有复现整机训练。",
             r"\tau_{\rm eval}=8\tanh\mu_\theta\ {\rm N\,m},\quad |q-q^*|\le0.03\ {\rm rad},\quad|\dot q|\le0.1\ {\rm rad/s}"),
        ],
        [
            "选择第 1 组轨迹 1，先看第 1 步与第 8 步。逐列核对动作前状态、原回报与留一基线。",
            "把分支对数从 1 增至 4096，记录均值、配对标准误与第 4、8 步的符号。扫描首步力矩，再恢复原动作。",
            "切回第 8 步，单训前检查第 1 个隐藏单元，再单训至 100 轮。区分原回报、分支均值和两份预测。",
            "改变后继估值偏移，核算 TD 误差的过零点。选择末步，检查后继项与两种目标。",
            "三组更新 1 轮，分别检查第 8 步的评分、整批梯度和两个偏置。再训练至 100 轮，对照第 10、25、100 轮。",
            "切换探索、扰动和初态。重置对照后换种子复训，保留每种方法的实际步数和停稳数。",
        ],
        [
            "分支试验估计固定初始策略下的条件均值，采样标准误不包含模型误差。单独拟合只改变价值参数。",
            "联合训练只保证相同初始化、起点序列与首批采样。策略改变后轨迹会分离，提前越界还会改变噪声消耗量。",
            "两种 Critic 的训练目标不同，损失数值不能直接比较。用同一验证集回报误差或同一批冻结初态的控制指标作对照。",
            "100 轮后，种子 42 的 TD 策略停稳 0/8，种子 43 为 8/8。仅凭一次结果无法判定算法优劣或失败原因。",
        ],
        "在第 8 步分别记录单训前后 MC 网络的 V、后继 V 和 δ。求出两次使 δ 变号所需的最小正偏移，再解释末步为何不能通过这一操作变号。",
        adapter="knee-joint", examples=_examples(),
        sources=[
            {"title": "OpenAI Spinning Up · 策略梯度与状态基线", "url": "https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html"},
            {"title": "Konda 与 Tsitsiklis · Actor-Critic Algorithms（1999）",
             "url": "https://proceedings.neurips.cc/paper_files/paper/1999/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf"},
            {"title": "Schulman 等 · 一步 TD 误差与优势，式 9–10", "url": "https://arxiv.org/pdf/1506.02438#page=4"},
            limits_source,
            {"title": "RSL-RL v1.0.2 · 动作采样、推理与价值估计",
             "url": "https://github.com/leggedrobotics/rsl_rl/blob/v1.0.2/rsl_rl/modules/actor_critic.py#L113-L126"},
            {"title": "Unitree RL Gym · G1 普通与特权观测", "url": g1_source + "g1/g1_env.py#L60-L88"},
            {"title": "Unitree RL Gym · 关节位置目标与 PD 力矩", "url": g1_source + "base/legged_robot.py"},
        ])


def _examples():
    """对应分支采样、价值拟合与真实整批更新的阅读示例。"""
    return [
        example(6, "复用后续噪声，按对计算差值", """
            # run 从同一时刻、同一完整状态出发。只覆盖指定的第一步。
            diffs = []
            for _ in range(n):
                z = rng.standard_normal(remaining)
                v = run(state, actor, z)
                q = run(state, actor, z, first_torque=tau)
                diffs.append(q - v)
            advantage = np.mean(diffs)
            se = np.std(diffs, ddof=1) / np.sqrt(n) if n > 1 else None
        """, "每一对用新噪声；同对的后续力矩由各自状态计算。种子相同也需随机数算法一致才能逐项复现。"),
        example(8, "将剩余时间只送入 Critic", """
            # obs 为已缩放的三个物理输入。step 从 1 开始。
            remaining = (horizon - step + 1) / horizon
            x = torch.cat((obs, remaining[:, None]), dim=1)
            h = torch.relu(x @ W.T + b)
            value = h @ v + c
        """, "W 为 32 行 4 列，v 为长度 32 的向量，输出每个有效步的标量价值。Actor 的输入仍为 obs。"),
        example(10, "固定标签检验单样本反传", """
            # 各量取自同一条记录，value_at 只改动选中的一个权重。
            error = value - target
            grad_v = error * h[j]
            grad_W = error * v[j] * (z[j] > 0) * x[i]
            def loss(w):
                return 0.5 * (value_at(w) - target) ** 2
            numerical = (loss(w + eps) - loss(w - eps)) / (2 * eps)
        """, "验证集试算不执行优化。训练时累加所有有效记录的梯度，再除以实际步数。"),
        example(14, "区分任务结束与采样切段", """
            # 使用任务剩余步数判断是否已结束。next_x 是重置前的后继。
            with torch.no_grad():
                active = ~(terminated | (remaining_steps == 1))
                old_v = critic(x).squeeze(-1)
                next_v = torch.zeros_like(old_v)
                next_v[active] = critic(next_x[active]).squeeze(-1)
                td_target = reward + gamma * next_v
                delta = td_target - old_v
        """, "本课的完整窗口就是任务时长。若另设采样长度，单独到达采样上限不清除后继价值。"),
        example(17, "同一批记录的三种评分", """
            # 均为有效步的一维向量，t 从 0 开始，loo 为第 09 课留一基线。
            target = None
            if mode == "reinforce":
                score = G - loo
            elif mode == "mc":
                target = G
                score = target - old_v
            else:
                target = td_target
                score = delta
            weight = (gamma ** t * score).detach()
        """, "可用同一批次核对三种评分。实际联合对照从第二轮起分别用各自策略采集新数据。"),
        example(19, "独立优化器与两种分母", """
            # log_p 对当前 Actor 可导，计算时固定采集到的 u。所有向量只保留有效步。
            actor_loss = -(weight * log_p).sum() / trajectory_count
            actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            actor_opt.step()
            if target is not None:
                value = critic(x).squeeze(-1)
                assert value.shape == target.shape
                critic_loss = 0.5 * (value - target.detach()).square().mean()
                critic_opt.zero_grad(set_to_none=True)
                critic_loss.backward()
                critic_opt.step()
        """, "两套参数互不共享。评分和目标在任何优化之前就已冻结，交换两套优化器的执行次序不会改变结果。"),
    ]
