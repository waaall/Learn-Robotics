"""第 12 课：从旧样本上的期望推导动作密度比、裁剪梯度与 KL 诊断。"""

from .rl_lesson import example, lesson


def ppo(g1_source):
    return lesson(
        "ppo", "PPO 裁剪与优化",
        "同一批动作重复更新，首次更新后有 277 条密度比超出区间，只有 152 条进入平坦区。其余 125 条如何参与下一次更新？",
        "从一条膝关节力矩记录出发，用三个离散动作推导重要性采样，再换成连续密度。分正负优势推导 PPO-Clip，复算梯度和 KL 散度，比较六种固定批次优化与五种重新采集训练。",
        _sampling() + _clipping() + _divergence(),
        [
            "01　从种子 42 首批第 2 行、环境 0 开始，把更新次数从 1 调回 0，再逐次增加。记录原动作、两个对数密度和比值。",
            "02　先手算三个动作的期望。切到稀有动作 C，比对 10 次和 4096 次抽样的估计与重复试验标准差。",
            "03　只改变当前均值与标准差。用压缩前后的两组对数密度分别算比值，再恢复检查点。",
            "04　逐项核对第 11 课和 PPO 的首步梯度与 Adam 更新。在实验 01 切换到第 10 批，保留前九批的历史矩再核对。",
            "05　代入实验 01，优势反号。依次选择两个折点，比较无裁剪、直接裁剪与取小值的斜率。",
            "06　定位第 10 批的四类越界记录。选定参数，核对中央差分，比较单项、整批与两种优化器的下一步。",
            "07　先将分布重合，再做同点等密度实验。比较均值移动和标准差变化时两种方向的解析 KL 与抽样估计。",
            "08　固定首批推进 1、4、8、16 次。查看六组的直方图、参数位移、KL 和冻结回报，再换到第 10 批。",
            "09　五组重新采集训练至 100 轮，保留摘要。重置后换种子 43、44，按同一轮数比较。",
            "10　选择早期和末轮检查点，先关闭探索，再分别打开策略采样与外力矩。用相同初态比较末段速度与停稳。",
        ],
        [
            "实验 01、03、04 共用批次；03、07 在所选动作上独立试算。实验 05 只在点击代入时复制读数。其余实验独立运行。",
            "首批全部优势为负。第 10 批更新两次后有四类越界记录。批内行号从 1 开始，环境从 0 编号，任务时刻跨批延续。",
            "区分单项目标的斜率、单项损失对参数的梯度、整批梯度与实际参数位移。单项平坦时仍可出现位移。",
            "区分动作比值越界和关节越界。KL 按旧状态逐项平均；真实回报和停稳率需另跑闭环评估。",
        ],
        "取第 10 批第 8 行环境 14，记录第 2、3 次更新的比值。用四条分叉解释平坦区内比值仍变化的原因。"
        "再比较种子 42、43 的无裁剪与 PPO 0.2：在采样步数一致时，回报、停稳率和策略变化量分别支持哪些结论？",
        adapter="knee-joint", examples=_examples(), sources=_sources(g1_source))


def _sampling():
    """实验 01–04：从一条记录到第 11 课的梯度。"""
    return [
        ("同一条记录的两次密度计算",
         "第 11 课按 32 个环境各采 24 步，用 Critic 和奖励计算 GAE。本课沿用 γ = 0.92、λ = 0.95。"
         "实验 01 首批第 2 行环境 0 的动作是 +4.26349 N·m，优势约 −37.93292。采集时的策略称为旧策略。"
         "更新参数后，在原观测上计算原动作的密度。比值 1.44943 表示该动作附近很窄的等宽区间内，概率约为原来的 1.45 倍。",
         r"a=\tanh u,\quad \tau=8a\ {\rm N\,m},\qquad \rho=\frac{\pi_\theta(a\mid s)}{\pi_{\rm old}(a\mid s)}"),
        ("保存旧样本，分离两条计算路径",
         "旧策略固定一批，只在下一批采集时更换。按环境逐列逆推，再将 24 行与 32 列展开成 768 条。"
         "每条保存动作前观测、压缩前样本 u、旧对数密度、旧分布参数、任务时刻 t、优势和价值目标。"
         "重复优化时只有当前 Actor 的输出参与策略求导。若每一步都将旧密度覆盖成当前值，无法衡量相对采集策略的累计变化。",
         r"\hat R_t=V_{\rm old}(s_t)+\hat A_t,\quad \ell_0=\ln\pi_{\rm old}(a_t\mid s_t),\quad \ell_\theta=\ln\pi_\theta(a_t\mid s_t)"),
        ("三个动作的加权平均",
         "先固定一个状态。旧分布 p 选择 A、B、C 的概率为 0.5、0.3、0.2；新分布 q 为 0.2、0.3、0.5。"
         "三个动作的评价 f 依次为 2、5、8。期望是每个值乘出现概率后相加。若仍按旧分布抽样，直接平均的期望为 4.1；目标是新分布的 5.9。",
         r"\begin{aligned}\mathbb E_p[f]&=0.5(2)+0.3(5)+0.2(8)=4.1\\\mathbb E_q[f]&=0.2(2)+0.3(5)+0.5(8)=5.9\end{aligned}"),
        ("重要性采样：在每一项插入旧概率",
         "新期望的每一项同时乘、除以对应的旧概率。把乘上的旧概率提到外面，剩下的 q/p 就是该动作的权重。"
         "A 的权重为 0.4，B 为 1，C 为 2.5。假设十次旧抽样恰有 5、3、2 次，重加权后为 (5×0.8 + 3×5 + 2×20)/10 = 5.9。",
         r"\begin{aligned}\sum_i q_i f_i&=\sum_{i:p_i>0}p_i\frac{q_i}{p_i}f_i=\mathbb E_p[\rho f]\\\hat F_n&=\frac1n\sum_{j=1}^n\rho(a_j)f(a_j),\quad a_j\sim p\end{aligned}"),
        ("覆盖条件与稀有动作",
         "只要新分布可能选到某个动作，旧分布就要有正概率选到它。否则上一式会漏项。固定 p、q、f 且独立抽样时，每项的期望相同，样本均值无偏。"
         "令 Y = ρf，独立样本的方差相加，再除以 n²。若 C 的旧概率降为 0.01，抽中一次的 Y 为 50×8 = 400。十次都没抽中的概率约 90.4%。",
         r"\Pr(N_C=0)=0.99^{10},\qquad \operatorname{Var}(\hat F_n)=\frac1n\left(\sum_{i:p_i>0}\frac{q_i^2f_i^2}{p_i}-(\mathbb E_q f)^2\right)"),
        ("从动作区间过渡到密度",
         "连续分布中一个精确点的概率为零。把动作轴切成宽度 Δa 的小段，每段的概率约为密度乘宽度。"
         "同一小段内的新旧概率相除，宽度消去。令宽度趋近于零，求和变成积分。密度可以大于 1，概率由区间上的积分给出。",
         r"\int q(a\mid s)f(s,a)\,da=\int p(a\mid s)\frac{q(a\mid s)}{p(a\mid s)}f(s,a)\,da"),
        ("单步重加权与整条轨迹的差别",
         "上式固定了状态。若改用新策略走完整条轨迹，前面的动作会改变后面的状态。相同初态分布和相同转移动力学下，"
         "整条轨迹的密度比由每一步动作比相乘得到。例如连续两步比值 1.5 和 0.6，乘积为 0.9。"
         "PPO 保留旧状态和旧优势，只用当前一步的比值构造局部代理目标。它不能精确恢复新策略下整条轨迹的期望回报。",
         r"\frac{P_\theta(\xi)}{P_{\rm old}(\xi)}=\prod_t\rho_t,\qquad L^{\rm ratio}_t=\rho_t\hat A_t"),
        ("固定原始动作计算高斯对数密度",
         "第 09 课的 Actor 输入为偏置、归一化角差、角速度和上一力矩，输出均值和对数标准差原值。"
         "在实验 03 中固定 u = 0.59424。旧均值约 0.04240、标准差 0.35；更新一次后的均值约 0.11791、标准差 0.37745。"
         "对高斯密度取自然对数，指数项变成平方项。若固定噪声再生成 u，比较的动作就会改变。",
         r"z=\frac{u-\mu}{\sigma},\qquad \ln p(u)=-\frac{z^2}{2}-\ln\sigma-\tfrac12\ln(2\pi)"),
        ("压缩前后相同的密度比",
         "区间概率守恒给出 π(a) da = p(u) du。由 tanh 的导数得 da/du = 1−a²，因此动作对数密度要减去对数雅可比。"
         "同一个 u 在两边有相同修正项，作差后抵消。换算成力矩密度时还要各减 ln 8，也会抵消。这个结论要求两侧采用相同的可逆变换。",
         r"\begin{aligned}\ell&=\ln p(u)-\ln(1-\tanh^2u)\\\rho&=e^{\ell_\theta-\ell_0}\approx e^{-0.40679-(-0.77796)}=1.44943\end{aligned}"),
        ("多维动作先求联合密度",
         "若给定观测后各维独立，联合密度为各维密度的乘积。因此先把同一动作各维的对数密度差相加，再取一次指数。"
         "例如两维比值分别为 1.1 和 1.1，联合比为 1.21，已超过 1.2。逐关节裁剪再相乘会改变目标。单膝实验的维数为 1。",
         r"\rho_t=\prod_{j=1}^d\rho_{tj}=\exp\left(\sum_{j=1}^d(\ell_{\theta,tj}-\ell_{0,tj})\right)"),
        ("从比值的导数回到策略梯度",
         "求导时旧密度与优势固定。指数函数的导数仍为自身，按链式法则乘当前对数密度的导数。"
         "本批首次更新前参数与采集时相同，每项比值为 1，裁剪尚未生效。此时代理目标与第 11 课对数密度目标的函数值不同，但梯度逐项相同。",
         r"\nabla_\theta(\rho_t\hat A_t)=\hat A_t\rho_t\nabla_\theta\ell_{\theta,t}\ \xrightarrow{\theta=\theta_{\rm old}}\ \hat A_t\nabla_\theta\ell_{\theta,t}"),
        ("整批损失与 Adam 首次更新",
         "把要最大化的目标 L 加负号作为损失。沿用第 11 课的外层折扣与分母，t 从各自任务起点计数，跨批不归零。"
         "首批均值偏置的梯度为 −125.99402，Adam 从 0 更新到约 +0.03。实验 04 同时核对八个参数；第 10 批还要复制前九次更新的历史矩。",
         r"\mathcal L_{\rm actor}=-\frac1{32}\sum_{i=1}^{768}\gamma^{t_i}L_i,\qquad \gamma=0.92"),
    ]


def _clipping():
    """实验 05–06：按优势符号推导分段函数，再对选定参数求导。"""
    return [
        ("从原目标到保守的单项改进",
         "若优势为正，提高动作密度会提高原目标；若优势为负，降低密度会提高原目标。重复使用带有估计误差的同一批优势时，"
         "可以限制每一项继续改善所能增加的目标值。先把比值截到区间，再乘优势得到候选值。设 ε = 0.2，区间为 [0.8, 1.2]。",
         r"l=1-\epsilon,\quad h=1+\epsilon,\qquad c(\rho)=\max(l,\min(\rho,h))"),
        ("取较小值保留不利方向的变化",
         "直接使用裁剪候选值会使上下两侧都变平。若正优势动作的密度已经过低，仍需保留提高密度的梯度。"
         "PPO-Clip 选择两个目标中较小的一项，使裁剪后的单项得分不会高于原目标。取负号改成最小化损失时，min 相应变为 max。"
         "这是对代理目标的设计选择，重要性采样恒等式本身没有裁剪。",
         r"L=\min(\rho\hat A,c(\rho)\hat A),\qquad -L=\max(-\rho\hat A,-c(\rho)\hat A)"),
        ("正优势：上端变平，下端保留斜率",
         "乘正数保持大小次序，可把优势提出 min。低于下限时原比值更小，区间内两项相等，高于上限时上限更小。"
         "取优势 +2，比值 1.4 时选 min(2.8, 2.4) = 2.4；比值 0.6 时选 min(1.2, 1.6) = 1.2，斜率仍为 2。",
         r"\hat A>0:\quad L=\hat A\min(\rho,c(\rho))=\hat A\min(\rho,h)"),
        ("负优势：下端变平，上端保留斜率",
         "乘负数会反转大小次序，提取负优势后 min 变为 max。优势 −2，比值 0.6 时选 min(−1.2, −1.6) = −1.6；"
         "比值 1.4 时选 min(−2.8, −2.4) = −2.8。实验 01 首条示例的两个候选是 −54.98111 和 −45.51950，保留原目标。",
         r"\hat A<0:\quad L=\hat A\max(\rho,c(\rho))=\hat A\max(\rho,l)"),
        ("密度比越界与平坦区的计数",
         "常数段斜率为零，直线段斜率为优势。首批更新一次后，277 条越界，152 条处于平坦区，125 条保留修正梯度。"
         "若优势为零，两项都恒为零，不计入因裁剪而变平的条数。实验 05 分别检查左右斜率；在不可导折点处，本课约定取原分支斜率。",
         r"\frac{\partial L}{\partial\rho}=\begin{cases}0&\hat A>0,\ \rho>h\\0&\hat A<0,\ \rho<l\\\hat A&\text{otherwise}\end{cases}"),
        ("沿高斯参数反向传播",
         "对 −(u−μ)²/(2σ²) 求均值导数得到 (u−μ)/σ²。令 b = ln σ，平方项改写为 −(u−μ)² exp(−2b)/2，"
         "对 b 求导得 z²；另有 −b 贡献 −1。仿射输出对某个权重的导数就是该输入特征 x。尺度原值在限幅区间外及端点按零导数处理。",
         r"\partial_\mu\ell=\frac{z}{\sigma},\quad\partial_b\ell=z^2-1,\quad \partial_{\theta_j}\ell=x_j\,\partial_{\rm output}\ell"),
        ("从一项损失检查八个参数",
         "记未除环境数的单项损失为 D。依次乘外层折扣和负号、目标斜率、指数函数导数、对数密度梯度。"
         "实验 06 对所选参数分别加减 0.00001，用两次损失之差除以两点距离。在光滑段核对解析导数；若扰动跨过折点，应分开读左右差分。",
         r"\partial_jD=-\gamma^t\frac{\partial L}{\partial\rho}\rho\,\partial_j\ell\ \approx\ \frac{D(\theta+h'e_j)-D(\theta-h'e_j)}{2h'}"),
        ("参数共享与优化器历史",
         "第 10 批第 8 行环境 14，优势约 3.37774。更新两次后比值 1.21284，第三次后约 1.34553。"
         "平坦区只消去该项对当前梯度的贡献。整批梯度还含其他记录；即使本次梯度为零，Adam 的一阶矩也可能非零。"
         "四条分叉都从相同参数出发，单项路径保留原分母，SGD 只用当前梯度。",
         r"g=\tfrac1{32}\sum_i\nabla D_i,\quad m_k=0.9m_{k-1}+0.1g,\quad v_k=0.999v_{k-1}+0.001g^2"),
        ("修正初始矩并计算位移",
         "矩从零初始化。以一阶矩为例，展开 k 步后梯度的权重和为 0.1×(1+0.9+⋯+0.9ᵏ⁻¹) = 1−0.9ᵏ。"
         "分别除以各自权重和，再用二阶矩平方根缩放步长。k 为优化器累计步数。分母的微小常数与 PPO 裁剪参数 ε 用途不同。",
         r"\hat m_k=\frac{m_k}{1-0.9^k},\quad\hat v_k=\frac{v_k}{1-0.999^k},\qquad\Delta\theta=-0.03\frac{\hat m_k}{\sqrt{\hat v_k}+10^{-8}}"),
    ]


def _divergence():
    """实验 07–10：区分分布诊断、旧批次优化与重新采集的闭环结果。"""
    return [
        ("从单点比值到 KL 散度",
         "若两个等宽高斯的均值分别为 0 和 1，标准差均为 1，在中点 0.5 处密度完全相同，其他位置仍有差异。"
         "用旧分布 p 给各位置分配权重，平均旧、新对数密度差，得到从 p 到 q 的 KL 散度。自然对数的单位记为 nat。"
         "实验 02 的三个动作给出 0.5 ln 2.5 + 0.3 ln 1 + 0.2 ln 0.4，约 0.27489。",
         r"D_{\rm KL}(p\Vert q)=\sum_i p_i\ln\frac{p_i}{q_i}=\mathbb E_p[-\ln\rho]\quad\longrightarrow\quad\int p(u)\ln\frac{p(u)}{q(u)}\,du"),
        ("非负性与方向",
         "对正数 x，函数 x−1−ln x 的导数为 1−1/x，在 1 左侧为负、右侧为正，最小值为零。"
         "令 x = q/p，对本课处处为正的高斯应用不等式。因为两个密度各自积分为 1，平均后下限为零。"
         "交换 p 和 q 还会改变平均时的权重，结果一般不同。若 p 为正而 q 在一片有正概率的区域为零，正向 KL 为无穷。",
         r"-\ln x\ge 1-x,\qquad D_{\rm KL}(p\Vert q)\ge\int p(u)\left(1-\frac{q(u)}{p(u)}\right)du=0"),
        ("把两个高斯的对数密度相减",
         "用下标 0 表示旧分布，1 表示当前分布。代入高斯对数密度，公共常数和相同动作变换的雅可比抵消。"
         "旧分布下，u−μ₀ 的平均为零，平方的平均就是方差 σ₀²。因此最后一项平均为 −1/2。",
         r"\ln\frac{p(u)}{q(u)}=\ln\frac{\sigma_1}{\sigma_0}+\frac{(u-\mu_1)^2}{2\sigma_1^2}-\frac{(u-\mu_0)^2}{2\sigma_0^2}"),
        ("展开平方得到解析 KL",
         "把 u−μ₁ 拆成 (u−μ₀)+(μ₀−μ₁)，平方后交叉项平均为零，留下旧方差和均值差平方。"
         "当标准差相同且均值右移一个旧标准差时，KL 为 0.5。若均值相同、标准差从 1 变成 2，正向约 0.31815，反向约 0.80685。",
         r"\begin{aligned}\mathbb E_p[(u-\mu_1)^2]&=\sigma_0^2+(\mu_0-\mu_1)^2\\D_{\rm KL}(p\Vert q)&=\ln\frac{\sigma_1}{\sigma_0}+\frac{\sigma_0^2+(\mu_0-\mu_1)^2}{2\sigma_1^2}-\frac12\end{aligned}"),
        ("解析积分与样本估计",
         "实验 07 固定一个状态，从旧分布反复独立抽样。单点对数差可以为负，有限样本平均也可能为负。"
         "实验 08 在每条旧观测上计算一次解析 KL 再平均，同时展示旧动作上的样本均值。当前参数也由这批数据优化得到，应把后者用作诊断。"
         "这里分母为记录数，未使用策略损失的外层折扣。",
         r"\bar D=\frac1M\sum_i D_{\rm KL}(p_i\Vert q_i),\qquad \hat D=\frac1M\sum_i(\ell_{0,i}-\ell_{\theta,i})"),
        ("六种固定批次优化",
         "实验 08 比较 GAE 单次、无裁剪重复优化、直接裁剪，以及 ε 为 0.1、0.2、0.3 的 PPO。"
         "第一次六组相同。首批推进到第 4 次，PPO 0.2 有 436 条越界、319 条平坦；直接裁剪 626 条越界，全部变平。"
         "这时两组参数已经不同。要隔离单个分支的作用，回到实验 05 比较同一比值和优势。",
         r"f_{\rm out}=\frac{\#\{i:|\rho_i-1|>\epsilon\}}{M},\qquad f_{\rm flat}=\frac{\#\{i:\text{clipped constant branch}\}}{M}"),
        ("五条训练路径与闭环检验",
         "实验 09 移除直接裁剪对照。每轮重新采集，GAE 更新 Actor 一次，其他四组各四次；Critic 均按冻结价值目标更新一次。"
         "相同的种子只保证相同初始条件和首批数据。种子 43 训练 100 轮时，无裁剪组和 PPO 0.1 均为 0/8 停稳，PPO 0.2 为 8/8。"
         "实验 10 只读取 Actor，对比连续 PD、采样策略和确定性策略的末段控制，单个种子不足以给出通用排名。",
         r"100\times32\times24=76\,800,\qquad K_{\rm actor}\in\{100,400\},\qquad K_{\rm critic}=100"),
        ("策略裁剪与机器人控制接口",
         "PPO-Clip 改变策略目标；动作限幅约束执行指令；梯度范数裁剪作用于整批梯度；价值裁剪作用于 Critic。"
         "本课只改变策略目标，不做 KL 早停、优势标准化、小批次划分或价值裁剪。Unitree 公开 G1 配置采用 12 个动作，"
         "策略根据机身角速度、重力方向、指令、关节反馈、上一动作与步态相位输出位置偏移，位置控制模式由 PD 计算力矩。这里仍由单膝策略直接给出力矩。"
         "公开训练配置不能说明其他版本或量产控制器的实现。",
         r"q^{\rm ref}=q^{\rm default}+c\,a,\qquad \tau_{\rm PD}=K_p(q^{\rm ref}-q)-K_d\dot q"),
    ]


def _examples():
    return [
        example(3, "从旧分布采样，用同一组索引计算两个平均", """
            import numpy as np
            p = np.array([0.5, 0.3, 0.2])
            q = np.array([0.2, 0.3, 0.5])
            f = np.array([2., 5., 8.])
            assert np.all(p[q > 0] > 0)
            rng = np.random.default_rng(42)
            i = rng.choice(len(p), size=100, p=p)
            plain = f[i].mean()
            weighted = (q[i] / p[i] * f[i]).mean()
            print(plain, weighted, q @ f)
        """, "分母为样本数。切换随机数生成器后单次结果会变化；比较可枚举的新期望和多次独立试验。"),
        example(8, "用同一份 u 计算两条路径的比值", """
            # 最后一轴是动作维。旧分布参数和样本不参与梯度计算。
            u = saved_u.detach()
            old = torch.distributions.Normal(mu0.detach(), sigma0.detach())
            current = torch.distributions.Normal(mu, sigma)
            log_j = 2 * (math.log(2) - u.abs() - torch.nn.functional.softplus(-2 * u.abs()))
            old_log = (old.log_prob(u) - log_j).sum(-1)
            log_p = (current.log_prob(u) - log_j).sum(-1)
            ratio = (log_p - old_log).exp()
            direct = (current.log_prob(u) - old.log_prob(u)).sum(-1).exp()
            torch.testing.assert_close(ratio, direct)
        """, "真实采集时已保存 old_log。这里重算一次，只为核对换元。不要对独立的环境或时间轴求和。"),
        example(11, "在相同参数上比较两个损失的梯度", """
            # 在本批首次更新之前，旧密度与当前密度数值相同。
            weight = (gamma ** task_time * adv).detach()
            assert weight.shape == ratio.shape == log_p.shape
            loss_11 = -(weight * log_p).sum() / env_count
            loss_12 = -(weight * ratio).sum() / env_count
            params = tuple(actor.parameters())
            g11 = torch.autograd.grad(loss_11, params, retain_graph=True)
            g12 = torch.autograd.grad(loss_12, params)
            for left, right in zip(g11, g12):
                torch.testing.assert_close(left, right)
        """, "检查时不更新参数。把当前密度也分离出计算图，会丢失策略梯度。"),
        example(16, "分别标记越界与裁剪平坦区", """
            a = adv.detach()
            lo, hi = 1 - eps, 1 + eps
            outside = (ratio < lo) | (ratio > hi)
            flat = ((a > 0) & (ratio > hi)) | ((a < 0) & (ratio < lo))
            # 折点采用原分支，区间外只在有利方向取常数。
            chosen = torch.where(flat, ratio.clamp(lo, hi) * a, ratio * a)
            loss = -(gamma ** task_time * chosen).sum() / env_count
            print(outside.sum(), flat.sum(), (outside & ~flat).sum())
        """, "直接裁剪对照把 flat 替换为 outside；无裁剪对照直接使用 ratio * a。"),
        example(18, "对单项损失做有限差分", """
            # loss_at 只对同一条旧动作重新计算当前策略损失。
            def check(loss_at, params, j, h=1e-5):
                offset = np.zeros_like(params)
                offset[j] = h
                left = loss_at(params - offset)
                center = loss_at(params)
                right = loss_at(params + offset)
                return (center-left)/h, (right-center)/h, (right-left)/(2*h)
        """, "试算时保持优化器、旧密度、优势和动作不变。若左右差分明显不同，先检查是否跨过折点。"),
        example(24, "逐状态计算旧策略到新策略的 KL", """
            # 使用 expm1(x) 计算 exp(x)-1，减少两个尺度接近时的舍入误差。
            d = (sigma0 / sigma).log()
            shift = (mu0 - mu) / sigma
            per_dim = 0.5 * (torch.expm1(2*d) - 2*d + shift.square())
            exact = per_dim.sum(-1).mean()
            sampled = (old_log - log_p).mean()
        """, "对独立动作维求和，对记录求平均。即使解析平均接近零，抽样平均也可能略小于零。"),
        example(27, "一次采集，多次更新 Actor，一次更新 Critic", """
            # 先完成环境交互和逐列 GAE，再冻结本批数据。
            with torch.no_grad():
                batch = collect_and_score(actor, critic, envs)
            for _ in range(passes):
                # 每次都从当前参数重算对数密度，分母始终留在采集时。
                log_p = actor.log_density(batch.obs, batch.u)
                ratio = (log_p - batch.old_log).exp()
                loss = clipped_loss(ratio, batch.adv, batch.task_time)
                actor_opt.zero_grad(set_to_none=True)
                loss.backward()
                actor_opt.step()
            error = critic(batch.obs).reshape_as(batch.target) - batch.target
            critic_opt.zero_grad(set_to_none=True)
            (0.5 * error.square().mean()).backward()
            critic_opt.step()
        """, "接口示意。Actor 与 Critic 不共享参数。下一轮用更新后的参数重新采集，不把旧批次长期放回训练。"),
    ]


def _sources(g1_source):
    return [
        {"title": "Schulman 等 · PPO 的密度比与裁剪目标，式 6–7", "url": "https://arxiv.org/pdf/1707.06347#page=3"},
        {"title": "Schulman 等 · TRPO 的旧状态近似与重要性采样", "url": "https://proceedings.mlr.press/v37/schulman15.html"},
        {"title": "Haarnoja 等 · 附录 C：tanh 变量替换", "url": "https://arxiv.org/pdf/1801.01290#page=12"},
        {"title": "Kullback 与 Leibler · On Information and Sufficiency（1951）", "url": "https://doi.org/10.1214/aoms/1177729694"},
        {"title": "Kingma 与 Ba · Adam 的矩估计与修正", "url": "https://arxiv.org/pdf/1412.6980#page=2"},
        {"title": "OpenAI Spinning Up · PPO-Clip 分段分析与 KL 早停", "url": "https://spinningup.openai.com/en/latest/algorithms/ppo.html"},
        {"title": "RSL-RL v3.1.0 · 策略损失与价值损失",
         "url": "https://github.com/leggedrobotics/rsl_rl/blob/v3.1.0/rsl_rl/algorithms/ppo.py#L270-L287"},
        {"title": "Unitree RL Gym 276801e · G1 观测", "url": g1_source + "g1/g1_env.py#L60-L88"},
        {"title": "Unitree RL Gym 276801e · G1 配置", "url": g1_source + "g1/g1_config.py"},
        {"title": "Unitree RL Gym 276801e · 位置偏移与 PD 力矩", "url": g1_source + "base/legged_robot.py#L291-L302"},
    ]
