# 从膝关节 Q 表到位置控制策略 · 第 05–14 课

[总纲](reinforcement-learning.md) · [前四课](rl-foundations.md) · [运动控制](rl-locomotion.md) · [G1 训练参数实读](rl-practice.md)

**课程规划。** 沿用第 04 课的人形膝关节仿真：大腿固定，小腿在重力下摆动。策略每 20 ms 决策一次，仿真每 2 ms 积分一次。关节角 $q$ 第一次经过目标 $q^*$ 时，若角速度 $\dot q$ 还很大，下一步就可能越过目标。以下分别从状态分辨率、力矩选择和策略决策间隔内的反馈控制分析超调原因。

第 05–08 课保留 $-8$ 到 $+8$ N·m 的九档力矩，研究动作价值估计。第 09–13 课改为同一范围内的连续力矩。第 14 课再让策略给出位置参考，由快速反馈环计算力矩。第 05、06 课已实现，后续课时为设计方案。代码节选只展示关键计算。

## 阶段二 · 从表格到神经网络

### 05 · 状态离散化与覆盖率

[打开实验](http://localhost:18320/#rl-coverage) · [分箱规则](../../frontend/src/knee/bins.ts) · [训练与评估记录](../validation/rl-coverage.md)

第 04 课默认训练 10,000 回合后，零位起步的轨迹在末段出现周期性的力矩切换。第 87、89 步的上一力矩均为 2 N·m。以动作前状态为输入，两步的角速度分别为 +0.1497 和 −0.1818 rad/s，动作分别为 0 和 4 N·m。先固定这些记录，观察分箱是否保留了速度方向；再比较从零重训的策略。

**目标附近的往复振荡。** 向前运动和向后运动可能需要相反的制动力矩。若角速度分箱跨过零点，查表策略可能把这两种状态写进同一格。此时即使增加训练次数，每档动作也只能留下一个综合估值。

设第 $i$ 维有 $n_i$ 个箱，力矩有 $K$ 档，$N(b,a)$ 是在格子 $b$ 选动作 $a$ 的次数。表容量与状态动作覆盖率分别为

$$
M=K\prod_i n_i,\qquad C=\frac{\sum_{b,a}\mathbf 1[N(b,a)>0]}{M}.
$$

```python
# 固定目标角和上一动作的切片；重复经过同一个格子，每次都累计。
visits = np.zeros((n_angle, n_speed, n_actions), dtype=int)
np.add.at(visits, (angle_bin, speed_bin, action_index), 1)
coverage = (visits > 0).mean()
```

**对照。** 固定目标角和上一动作，单看角度、角速度各 10 箱的切片，就有 900 个估值；两轴各加密一倍变成 3600 个。将同一批轨迹投到两张热图上，比较目标附近的速度符号、每格访问次数和未尝试档位。如果粗表在零速附近混淆方向，细表又有大量空格，可以只在低速区域加密。分母含不可达组合，整体覆盖率低不能单独解释振荡。

**网页中的实际分箱。** 沿用第 04 课的非均匀划分。原表有 17 个角度箱、13 个速度箱和 9 档上一力矩，每行估计 9 个当前动作。固定上一力矩后，切片的容量为 1,989，整张表为 17,901。热图显示各箱的样本数，覆盖率的分子还区分所执行的动作。冻结回放未选中某动作，不能证明训练时未访问该动作。

**重训检验。** 切换 10 万和 50 万步预算，比较每次只改变分箱规则时的训练覆盖率、角度均方根误差、停稳率和越界率。相同交互量下，加密后各行拥有独立估值，更新不会传递到邻格。第 06 课将分析共享网络权重如何改变这一性质。

### 06 · 从 Q 表到神经网络：膝关节动作价值估计

[打开实验](http://localhost:18320/#rl-network) · [标签生成](../../frontend/src/knee/valueSamples.ts) · [网络与优化器](../../frontend/src/knee/valueNet.ts) · [多种子验证记录](../validation/rl-network.md)

**从两个制动状态到连续输入。** 原表在速度方向上已经区分了第 87、89 步，但每格更新只影响该格。第 06 课将一组权重用于所有状态。角度偏差取实测减目标；三项输入分别按 0.2 rad、2 rad/s、8 N·m 缩放。缩放保留两个速度方向，也保留同一格内的数值差异。上一力矩仍取九档，网络输入不再使用箱号。

$$
x=\left[(q-q^*)/0.2,\ \dot q/2,\ \tau_{\rm prev}/8\right]^\top
$$

**一个单元的作用。** 以 $w=[1,2,0]$、$b=-0.1$ 为算例，$z=w^\top x+b$ 在两步约为 $0.1135$ 和 $-0.2397$。经过 ReLU 后得到 $0.1135$ 和 $0$。在某个单元由关闭转为激活的位置，输出曲线的斜率可能改变。若没有非线性激活，两次仿射变换可合并成一次。这组系数只用于手算，网页显示的是当前检查点的实际参数。[PyTorch 线性层](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Linear.html)与 [ReLU](https://docs.pytorch.org/docs/2.9/generated/torch.nn.ReLU.html) 给出了两项计算的定义。

$$
h=\max(0,W_1x+b_1),\qquad \hat Q_\theta(x,\cdot)=W_2h+b_2,\qquad
a=\arg\max_j \hat Q_\theta(x,j)
$$

隐藏层有 32 个单元，每个使用三个权重和一个偏置。输出层每档使用 32 个权重和一个偏置。共有 $32(3+1)+9(32+1)=425$ 个参数。各档共享隐藏层，改变一个单元可能同时影响多个状态和多个动作。输出层保留负值；估值的单位是折扣回报，只有最后选中的列才映射为力矩。

```python
# 一行对应一个动作前状态。center 和 scale 在训练、验证与闭环调用时保持一致。
x = (obs - center) / scale
hidden = torch.relu(x @ W1.T + b1)
scores = hidden @ W2.T + b2
torque = torque_levels[scores.argmax(dim=1)]
```

**动作价值的时间范围。** 先冻结原表，从同一个状态复制九个仿真分支。每个分支执行一种首步力矩，随后至多七步按原表选档。一个标签是该分支的折扣回报，越界时计入末步惩罚。第八步之后没有尾项，故这里拟合的是指定后续策略下的短期回报。第 89 步原表选 4 N·m，八步标签却以 2 N·m 最高，不能把原表动作、分支回报最高档与网络输出混作一个指标。

$$
y_a(s)=\sum_{k=0}^{H-1}\gamma^k r_{k+1},\quad H\leq 8,\quad \gamma=0.92,\quad a_0=a,\quad a_{k>0}=\pi_{\rm table}(s_k)
$$

**从单项误差到一轮更新。** 选择训练样本 1 和 0 N·m，展开逐项核算。该分支标签约为 $-0.09443$。先用所选单元的激活值乘以相应输出权重，再加上其余单元的贡献和输出偏置。预测值减标签即为该项残差。一次更新使用 32 个状态、每个状态九个标签。一轮共 32 次更新；点击训练 10 轮，优化器执行 320 次更新。

$$
L=\frac{1}{2BK}\sum_{i=1}^{B}\sum_{a=1}^{K}
\left(\frac{\hat Q_{ia}-y_{ia}}{c_i}\right)^2,\qquad B=32,\quad K=9
$$

默认 $c_i=1$。可选对照设 $c_i=1+|\sum_a y_{ia}/K|$，从而降低大幅负回报样本的权重。若某行的平均回报为 $-9$，该行对损失的贡献变为原来的 $1/100$。这会改变参数更新，跨配置比较时应使用未缩放的验证误差。优化器采用 [Adam 算法 1](https://arxiv.org/pdf/1412.6980)，默认学习率 0.005 是本实验参数。

```python
# 训练目标形状为 [批量, 档位]，每个状态的所有档位共用一个残差尺度。
scale = 1 + target.mean(dim=1, keepdim=True).abs() if weighted else 1
residual = (net(x) - target) / scale
loss = 0.5 * residual.square().mean()
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

默认种子下，训练样本 1 的零力矩残差从第 0 轮的 +0.74803 变为第 1 轮的 −1.17299，绝对值增大。同期训练损失从 98.0909 降到 69.2753。优化器每次使用整批样本，其他状态和其他力矩的误差也会影响共享参数。第 07 课将单独追踪其中一项的梯度。

**三个需要分别验证的问题。**

1. 留出状态的九个预测值是否接近仿真回报？用全部验证状态与动作计算 RMSE。若奖励均非正，正估值表示高估；即便选对最高档，也可能明显高估回报。
2. 最高档是否一致？第 87 步，0 与 2 N·m 的标签只相差约 0.0058。两档各向相反方向偏差 0.004 即可交换次序。扫描角度时，估值曲线连续，取最大值对应的力矩仍会跳档。
3. 反复执行能否停稳？每次决策会改变下一次观测。验证样本的分布、分支中的续行策略与网络闭环访问的状态都可能不同。对照末段速度和力矩，再改变网络种子、学习率或推理时的速度缩放，每次只改一项。

**后续接口。** [DQN 原始工作](https://arxiv.org/pdf/1312.5602)同样给每个离散动作一个输出。本课固定九个仿真标签，第 07 课缩小到单个动作的误差传播，第 08 课再引入后继估值构造的动态目标。[Cassie 双历史控制器图 3](https://arxiv.org/html/2401.16889v1#S5)中，策略处理命令、参考运动及长短期历史，同时输出十个电机位置目标，经低通滤波后由关节 PD 环计算力矩。迁移到这一接口时不能沿用九选一的取值规则。

### 07 · 损失函数与反向传播

**预测误差如何传递到网络参数。** 先把第 04 课已访问的表值当固定目标 $y_i$，暂时排除环境采样变化。每个样本只比较选中动作的估值与目标。均方损失前乘 $1/2$，求导后恰好留下预测误差。

$$
L=\frac{1}{2B}\sum_i(Q_\theta(x_i,a_i)-y_i)^2,\qquad
\theta'=\theta-\eta\nabla_\theta L.
$$

单样本预测为 $-1$、目标为 $-3$，损失对该输出的导数为 2。若仅用梯度下降更新该输出偏置，学习率 $\eta=0.1$，新预测为 $-1.2$。完整反传还会沿权重把误差信号传给隐藏层。因此未选动作没有直接监督，输出仍可能随共享特征变化。

```python
# 网络输出形状为 [批量, 档位]，每行只取实际执行的动作索引。
chosen = net(x).gather(1, action_index[:, None]).squeeze(1)
loss = 0.5 * (chosen - target.detach()).square().mean()
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

**排查损失振荡。** 固定小批次和初始权重，只改学习率。若减小步长后误差从交替放大变成逐渐衰减，原步长可能过大；若损失一开始就异常，先核对动作索引和目标形状。长度 $B$ 的预测减去 $[B,1]$ 目标会广播成 $[B,B]$，把每帧都与其他帧的目标配对。[PyTorch 广播规则](https://docs.pytorch.org/docs/2.9/notes/broadcasting.html)

### 08 · DQN 与独立评估

**训练中的目标值漂移。** 深度 Q 网络（DQN）从随机权重开始，尝试不同力矩，把转移存进经验池并随机抽样。在线网络选动作和拟合，冻结的目标网络 $\bar\theta$ 负责估计下一状态价值，每隔若干次优化才同步权重。[DQN，Nature 2015](https://doi.org/10.1038/nature14236)

$$
y_t=r_{t+1}+\gamma(1-d_t)\max_j Q_{\bar\theta}(x_{t+1},j).
$$

随机抽取经验能打散连续多帧的相似记录，也会保留较早策略的失败状态。池太小时，采到的制动片段可能很少；池很大时，采样分布可能落后于当前策略。把当前回合和经验池中接近目标时的速度分布叠在一起，可以看出网络主要在拟合哪类状态。

$d_t$ 仅在任务真正终止时为 1。到达目标后仍要保持，指定违规才终止。外部记录时限只截断样本，仍用重置前最后观测估计后续价值；若任务本身有截止时间，则应提供剩余时间，到期按终止处理。[Gymnasium：时间限制](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)

```python
# 这个目标代替第 07 课的旧表值；布尔标记只屏蔽真正终止。
with torch.no_grad():
    future = target_net(next_x).amax(dim=1)
    target = reward + gamma * (~terminated) * future
```

**诊断。** 在损失曲线上标出目标同步时刻。同步后损失突然抬升，可能只是目标变了。对照不同同步间隔，查看固定探针状态的估值变化，以及关闭探索后的跟踪误差和低速保持时间。评估期间不更新网络、经验池或归一化统计。例如，关节可能长时间停留在远离目标的固定位置。此时状态变化很小，估值损失可以很低，跟踪误差却很大。

## 阶段三 · 连续动作、策略优化与位置控制

### 09 · 随机策略与策略梯度

**九档力矩无法直接输出 1 N·m。** 改用连续策略，网络输出高斯均值和对数标准差，采样 $u$，经平滑压缩得到有界动作 $a$。环境再乘力矩上限。连续动作比较概率密度，压缩前后的密度需要按变换的导数换算。

$$
u\sim\mathcal N(\mu_\theta(x),\sigma_\theta^2(x)),\quad
a=\tanh u,\quad \tau=\tau_{\rm lim}a,\quad
\ell=\log p_\theta(u\mid x)-\log(1-a^2).
$$

固定一次采样，以 $w$ 表示这次动作相对预期的评分。最小化 $-w\ell$ 时，正评分倾向于提高该样本的对数密度，负评分相反。训练借助[策略梯度](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)改变分布，评估则可固定取 $\tanh\mu$。

```python
# 每个动作维度独立采样；压缩后对数密度需扣除变换的尺度项。
dist = torch.distributions.Normal(mu, log_std.exp())
u = dist.sample()
squash = torch.distributions.transforms.TanhTransform()
a = squash(u)
log_prob = (dist.log_prob(u) - squash.log_abs_det_jacobian(u, a)).sum(-1)
```

**探索方差与动作饱和。** 固定观测，提高标准差，同时看 $u$ 与实际力矩的直方图。若大量样本挤在两端，增大噪声可能让中间力矩更少出现。旧样本保存压缩前的 $u$，重算 `log_prob` 时固定样本、沿动作维求和，用[稳定的变换实现](https://docs.pytorch.org/docs/2.9/distributions.html#torch.distributions.transforms.TanhTransform)计算修正。把限幅后的力矩代回原高斯会算错密度。

### 10 · Actor-Critic 与时序差分

**即时奖励为负时的正优势。** Actor 决定动作分布，Critic 预测按当前策略继续执行的期望回报 $V_\phi$。用一步奖励和后继估值修正原预期，差值称为时序差分（TD）误差，可近似第 09 课中的评分。

$$
y_t=r_{t+1}+\gamma(1-d_t)V_\phi(x_{t+1}),\qquad
\delta_t=y_t-V_\phi(x_t).
$$

假设制动当步的奖励为 $-1$，当前估值为 $-4$，后继估值为 $-2$，折扣为 0.9。在未终止的情况下，$\delta_t=-1+0.9\times(-2)-(-4)=1.2$。若后继估值改为 $-5$，同样的即时奖励对应 $\delta_t=-1.5$。与 DQN 不同，这里评价的是当前策略，后继项无需枚举全部力矩。

```python
# 评分只改变策略更新的方向和权重，不接受策略损失的梯度。
target = reward + gamma * (~terminated) * next_value.detach()
delta = target - value
actor_loss = -(log_prob * delta.detach()).mean()
critic_loss = delta.square().mean()
```

**对照。** 将 $V_\phi$ 与真实轨迹回报叠加，按接近目标、制动、保持三个时段分组。若制动前总是高估，动作可能连续收到负评分。独立双网络中，价值损失拟合固定的 $y_t$，策略损失使用截断梯度的 $\delta_t$，避免通过修改评分来降低策略损失。

### 11 · 轨迹采集与 GAE

**制动对后续多个决策步的影响。** 广义优势估计（GAE）把未来的 TD 误差按距离加权。设 $m_t$ 表示本批下一条记录是否仍属于同一环境的同一回合。$V_{\rm old}$ 和各步误差都使用采集时的价值网络。[GAE 原论文](https://arxiv.org/pdf/1506.02438)

$$
\hat A_t=\delta_t+\gamma\lambda m_t\hat A_{t+1},\qquad
\hat R_t=V_{\rm old}(x_t)+\hat A_t.
$$

例如 $\gamma=0.99,\lambda=0.95$，20 步后那一次误差的权重为 $(0.99\times0.95)^{20}\approx0.29$。在 50 Hz 策略下对应 0.4 秒。若决策改为 100 Hz 而折扣参数不变，0.4 秒对应 40 步，权重降到约 0.086。

```python
# 各量按 [时间, 环境] 排列；后继价值使用重置前的观测。
delta = reward + gamma * (~terminated) * next_value - value
adv = torch.zeros_like(delta)
carry = torch.zeros_like(delta[0])
for t in reversed(range(len(delta))):
    # 终止和截断都切断跨回合传播，批尾的 carry 从零开始。
    same_episode = ~(terminated[t] | truncated[t])
    carry = delta[t] + gamma * lam * same_episode * carry
    adv[t] = carry
```

**对照。** $\lambda=0$ 只看一步，更依赖价值预测；$\lambda=1$ 时，完整终止轨迹上的 $\hat R_t$ 等于折扣回报，通常波动更大。截断和批次收满时仍需自举。若修改重置后第一帧的奖励，前一回合优势也跟着变，说明递推跨过了重置点。若不同环境互相影响，检查是否在递推前就把两轴展平。

### 12 · PPO 裁剪与优化

**同一批经验重复训练，会逐渐偏离采样时的策略。** 固定观测、动作、旧对数密度和优势，用当前网络重算同一动作的对数密度。两者之差的指数是新旧密度比。PPO-Clip 取两个候选值中较小的一项并最大化它。[PPO 原论文，式 7](https://arxiv.org/pdf/1707.06347)

$$
\rho_t=\exp(\ell_t-\ell_t^{\rm old}),\qquad
L_t=\min\left(\rho_t\hat A_t,\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\right).
$$

令 $\epsilon=0.2$。优势为 2、比值为 1.4 时，取 2.8 和 2.4 中的 2.4。优势为 $-2$、比值为 0.6 时，取 $-1.2$ 和 $-1.6$ 中的 $-1.6$。两例继续沿有利方向改变比值，目标都不再上升。

```python
# 新旧密度对应同一条记录，只有当前网络参与反传。
ratio = (log_prob - old_log_prob.detach()).exp()
bounded = ratio.clamp(1 - eps, 1 + eps)
weight = adv.detach()
actor_loss = -torch.minimum(ratio * weight, bounded * weight).mean()
```

**日志怎么读。** 首次更新前比值应接近 1，否则先核对归一化和动作变换。比值越界也可能仍有梯度，例如负优势配上 1.4 的比值。日志中的越界比例反映策略变化程度，不能直接当成梯度被截断的样本比例。

### 13 · PPO 的采样量、优化步数与训练诊断

**固定采样量下的重复优化。** 一轮 PPO 先固定策略，在 $N$ 个环境中各采 $T$ 步，按第 11 课计算优势和价值目标，再打乱并分小批优化。若批量可整除，小批大小为 $B$，重复 $E$ 轮，总优化步数为

$$
U=E\frac{TN}{B},\qquad
L_{\rm train}=-\operatorname{mean}(L_t)+c_v\operatorname{mean}\big[(V_\phi(x_t)-\hat R_t)^2\big].
$$

例如 $T=64,N=16,B=128,E=4$，1024 条转移经历 32 次小批更新，每条被使用 4 次。随后丢弃旧批次，重新采集。式中 $c_v$ 控制价值拟合权重，基线先不加熵奖励。先以原始优势构造 $\hat R_t$，再仅标准化策略损失使用的优势。同一批采集与更新共用相同观测缩放。

```python
# 原始优势与价值同单位；若先标准化再相加，价值目标会失真。
value_target = old_value + adv
policy_adv = (adv - adv.mean()) / (adv.std(correction=0) + 1e-8)
```

**训练诊断。** 按相同环境步数比较一轮与多轮优化。若训练目标改善，验证误差却上升，同时越界比例与近似 KL 散度 $\operatorname{mean}(\ell^{\rm old}-\ell)$ 增长，可对照减小学习率或按 KL [提前停止](https://spinningup.openai.com/en/latest/algorithms/ppo.html)。与 DQN 比较时，动作空间也改变了，差异不能全部归因于优化器。

**区分探索不足与策略更新过大。** 若动作标准差迅速减小，确定性回放中关节始终停留在同一位置，应检查训练样本中是否包含有效的制动过程。加入熵奖励时，最小化的损失中多出 $-c_H H(\pi)$，鼓励保留动作多样性。若标准差很大、实际力矩却集中在两端，应按第 09 课的方法检查动作压缩与饱和。若动作分布在每次更新后都发生突变，优先核对新旧策略的概率密度计算、学习率、重复轮数和 KL 散度。

**独立评估。** 训练、验证、测试的场景实例和种子预先隔离。训练集更新权重与统计，验证集选择配置和检查点，冻结方案后才独立测试。正式训练每种配置至少 3 个独立训练种子，展示各次结果和离散程度。评估初态与扰动成对一致，提前违规单列，防止短轨迹因累计误差小而显得更好。

### 14 · 位置目标与关节 PD

**决策间隔内的扰动响应。** 直接力矩在一个策略周期内保持不变。改为让策略产生位置参考 $q_d$，其允许区间中心为 $q_{\rm mid}$、半宽为 $s_q$。每个物理步 $k$，比例项根据位置偏差施力，微分项抑制速度，最后限制实际力矩。

$$
q_d=q_{\rm mid}+s_q a_t,\qquad
\tau_k=\operatorname{clip}\big(K_p(q_d-q_k)-K_d\dot q_k,-\tau_{\rm lim},\tau_{\rm lim}\big).
$$

```python
# 仿真中保持参考角，物理步内重新读取状态、重算力矩。
q_d = q_mid + scale_q * action
for _ in range(steps_per_decision):
    q, dq = sim.joint_state()
    raw = kp * (q_d - q) - kd * dq
    sim.step(np.clip(raw, -torque_limit, torque_limit))
```

**重力补偿所需的参考角偏移。** 假设静止时需要 2 N·m 抵消重力，$K_p=40$ N·m/rad，且无额外重力补偿。要让小腿停在 $q^*$，就需 $q_d-q^*=0.05$ rad 来产生支撑力矩。只看策略输出与任务目标的差，会把正确的负载补偿误判成跟踪误差。

**曲线对照。** 在 20 ms 内参考角不变，2 ms 更新一次的 PD 能依据十次测量调整力矩。对齐扰动时刻，查看参考角、实测角、角速度和限幅前后力矩。增大 $K_p$ 可能减小静差，也可能让力矩长期饱和；增大 $K_d$ 往往能减小超调，过大也会放大速度噪声。两种接口需要分别训练，在相同决策频率、力矩上限和实际力矩代价下比较恢复时间。

**工程对照。** Unitree G1 的[指定版本 MuJoCo 脚本](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_mujoco/deploy_mujoco.py)将机身运动、指令、关节状态、上次动作和相位组成 47 维观测；12 维输出经缩放加到默认关节角，PD 按物理步计算力矩。[对应配置](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_mujoco/configs/g1.yaml)中策略为 50 Hz、仿真为 500 Hz，不能据此推断实机内环频率。第 15 课扩展到单腿后，动作维数、关节顺序、映射、增益、限幅和时序都需与权重配套解释。
