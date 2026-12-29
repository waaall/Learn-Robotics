# 从膝关节 Q 表到位置控制策略 · 第 05–14 课

[总纲](reinforcement-learning.md) · [前四课](rl-foundations.md) · [运动控制](rl-locomotion.md) · [G1 训练参数实读](rl-practice.md)

**课程规划。** 沿用第 04 课的人形膝关节仿真：大腿固定，小腿在重力下摆动。策略每 20 ms 决策一次，仿真每 2 ms 积分一次。关节角 $q$ 第一次经过目标 $q^*$ 时，若角速度 $\dot q$ 还很大，下一步就可能越过目标。以下分别从状态分辨率、力矩选择和策略决策间隔内的反馈控制分析超调原因。

第 05–08 课保留 $-8$ 到 $+8$ N·m 的九档力矩，研究动作价值估计。第 09–13 课改为同一范围内的连续力矩。第 14 课再让策略给出位置参考，由快速反馈环计算力矩。第 05–12 课已实现，后续课时为设计方案。代码节选只展示关键计算。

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

### 07 · 损失函数、梯度与反向传播

[打开实验](http://localhost:18320/#rl-backprop) · [单项试算与批次追踪](../../frontend/src/knee/backprop.ts) · [逐批复核与对照结果](../validation/rl-backprop.md)

**起点：训练样本 1 的零力矩估值。** 第 06 课首轮训练后，一个动作的绝对残差增大。先按一个状态和一个动作计算损失，判断降低这项损失需要改变哪些参数。随后恢复实际训练的九档标签和每批 32 个状态，检查同一项在每次更新前后的变化。两个实验沿用同一套八步仿真标签，避免把目标变化误判为预测变化。

#### 预测偏差与损失斜率

令 $q$ 表示关节角，$\hat Q_a$ 表示网络对第 $a$ 档力矩的回报预测。样本 1 取 $0$ N·m 时，$\hat Q_a=0.65360$，固定目标 $y_a=-0.09443$。残差 $e=\hat Q_a-y_a$ 约为 $0.74803$。正号表示高估，半平方损失约为 $0.27977$。若把预测平移 $d$，则

$$
\ell=\tfrac12 e^2,\qquad \ell(e+d)-\ell(e)=ed+\tfrac12d^2.
$$

取 $d=+0.01$，损失增加约 $0.00753$；取 $d=-0.01$，损失减少约 $0.00743$。用变化量除以 $d$，再让 $d$ 趋近零，得到损失对预测的导数 $e$。预测偏低时，斜率为负；增大预测可以在局部降低损失。**残差说明预测应往哪个方向变，具体权重应增大还是减小还取决于它对预测的作用。**

将某个参数单独改变，其他参数固定，得到该参数的偏导数。把所有偏导数按参数顺序排列，就得到梯度。使用统一学习率 $\eta$ 的普通梯度下降使用

$$
\theta'=\theta-\eta\nabla_\theta \ell,\qquad
\ell(\theta')-\ell(\theta)\approx-\eta\|\nabla_\theta \ell\|^2.
$$

这是可微点附近的一阶近似。它针对计算梯度时使用的损失。换一批状态、换成停稳率或把步长增加到远离当前点，不能直接套用这条近似。

#### 一条路径的反向传播

第 $j$ 个隐藏单元按输入权重 $w_{jk}$ 和偏置 $b_j$ 计算加权和 $z_j$。输出权重 $v_{aj}$ 把激活 $h_j$ 映射到动作 $a$，$c_a$ 是该档偏置。

$$
z_j=\sum_k w_{jk}x_k+b_j,\quad h_j=\max(0,z_j),\quad
\hat Q_a=\sum_j v_{aj}h_j+c_a.
$$

假设输入权重增加极小量 $d$。加权和先变化 $x_kd$；激活区内这一变化保持不变；传到输出时再乘 $v_{aj}$；最后乘损失对预测的斜率 $e$。反向传播沿相反方向复用这些局部导数，经过同一路径的因子相乘，汇合的路径贡献相加。[Rumelhart 等，Nature 1986](https://www.nature.com/articles/323533a0)

$$
\frac{\partial\ell}{\partial c_a}=e,\quad
\frac{\partial\ell}{\partial v_{aj}}=e h_j,\quad
\frac{\partial\ell}{\partial b_j}=e v_{aj}\mathbf1[z_j>0],\quad
\frac{\partial\ell}{\partial w_{jk}}=e v_{aj}\mathbf1[z_j>0]x_k.
$$

选隐藏单元 3 和速度输入。初始时 $x_k=0.217144$，$z_j=h_j=0.557953$，$v_{aj}=-0.098241$。沿此路径得到速度权重梯度约 $-0.015957$。若普通梯度下降的学习率为 $0.1$，该权重从 $-1.079158$ 变为约 $-1.077562$。权重增大使该单元激活增大，但通往零力矩估值的输出权重为负，因此这条连接对预测的贡献减小。更新两层时还有其他路径同时变化。

```python
# 单个状态的前向读数；j、k、a 均为从零开始的索引。
e = scores[a] - target[a]
grad_v = e * h[j]
grad_z = e * W2[a, j] * (z[j] > 0)
grad_w = grad_z * x[k]
```

**不经过反向传播的核验。** 复制两份相同参数，只改变待查权重。用两次前向计算求出中心差分：

$$
g_{\rm num}=\frac{\ell(w+\varepsilon)-\ell(w-\varepsilon)}{2\varepsilon}.
$$

对单元 3 取 $\varepsilon=10^{-5}$，中心差分与反传值在小数点后八位一致。换到单元 1，原来的 $z\approx-0.09228$，局部梯度为零；当 $\varepsilon=1$ 时，正向扰动会激活该单元，差分约为 $0.01358$。这里差分跨过了 ReLU 折点，缩小扰动后再比较。核对数值时要固定样本、标签、其他权重以及前向计算方式。

#### 更新范围与步长

先固定一个状态和一个动作，重复普通梯度下降。只更新输出偏置时，预测变化等于偏置变化，即 $-\eta e$。同时更新该档输出权重时，$v'_j=v_j-\eta e h_j$；保持隐藏层不动，代回预测式即可得到下式。

$$
e'=(1-\eta C)e,\qquad
C_{\rm bias}=1,\qquad C_{\rm row}=1+\sum_jh_j^2.
$$

对固定的非零初始残差，$0<\eta C<2$ 时绝对误差逐步缩小；$1<\eta C<2$ 时残差还会反复变号。样本 1 的 $C_{\rm row}\approx8.4318$。取 $\eta=0.5$，只改偏置时残差减半，同时更新输出权重时残差乘以约 $-3.2159$。这个例子说明同一学习率在不同更新范围下可以产生截然不同的结果。**两层共同更新时特征会变化，Adam 还有历史状态，两者都不能沿用这个固定乘数。**

在网页选择“两层一起”，学习率取 0.1，更新一次。没有参与损失的 2 N·m 估值仍从 $-1.28181$ 变为 $-1.29017$。未选动作自己的输出权重及偏置保持不变；共享隐藏特征改变后，这些动作也接收了不同输入。

#### 九档监督与批次平均

只知道每个状态某个动作的结果时，应按该动作的索引提取预测。九档力矩按从小到大排列，零力矩对应列索引 4。以下代码只用于阐明单动作的损失结构，为第 08 课做准备。[PyTorch 2.9：gather](https://docs.pytorch.org/docs/2.9/generated/torch.gather.html)

```python
# 预测与目标均为 [B]；只压缩动作维，保留批量为 1 时的批次维。
chosen = net(x).gather(1, action_index[:, None]).squeeze(1)
assert chosen.shape == target.shape == (x.shape[0],)
loss = 0.5 * (chosen - target.detach()).square().mean()
```

形状 $[B]$ 与 $[B,1]$ 直接相减时，广播会产生 $[B,B]$。若批量为 32，就有 992 项错误配对。即使程序能运行并且损失下降，也要先检查索引与形状。[PyTorch 广播规则](https://docs.pytorch.org/docs/2.9/notes/broadcasting.html)

实际首轮有九档仿真回报，默认关闭残差缩放。每条输出路径的局部导数为 $e_{ia}/(BK)$，其中 $B=32$、$K=9$。同一状态下先合并九个动作传回的贡献，再合并所有状态对同一参数的贡献。

$$
\frac{\partial L}{\partial c_a}=\frac{1}{BK}\sum_i e_{ia},\qquad
\frac{\partial L}{\partial w_{jk}}=
\frac{1}{BK}\sum_i x_{ik}\mathbf1[z_{ij}>0]\sum_a v_{aj}e_{ia}.
$$

```python
# 对应第 06 课原始训练；固定标签与预测均为 [B, K]。
scores = net(x)
assert scores.shape == target.shape
loss = 0.5 * (scores - target.detach()).square().mean()
optimizer.zero_grad(set_to_none=True)
loss.backward()
optimizer.step()
```

[PyTorch 的 backward](https://docs.pytorch.org/docs/2.9/generated/torch.autograd.backward.html) 会累积参数梯度。每批只更新一次时，反传前清除上一批梯度；优化器保留的历史矩则用于接下来的更新。若误把均值改成求和，当前批梯度会放大 288 倍。普通梯度下降对该缩放直接敏感，Adam 的最终改变量还受两个矩及稳定项影响。

#### 从当前梯度到实际参数变化

令 $g_t$ 为当前批梯度的某个分量。使用 [Adam 算法 1](https://arxiv.org/pdf/1412.6980)，初始两个矩均为零。第一项记录平滑后的方向，第二项记录梯度平方的移动平均。

$$
m_t=0.9m_{t-1}+0.1g_t,\qquad
v_t=0.999v_{t-1}+0.001g_t^2.
$$

$$
\hat m_t=\frac{m_t}{1-0.9^t},\qquad
\hat v_t=\frac{v_t}{1-0.999^t},\qquad
\Delta\theta_t=-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+10^{-8}}.
$$

第 8 批是首轮唯一包含样本 1 的批次。更新前该项残差为 $0.312247$，对零力矩偏置梯度的贡献为 $0.312247/288\approx0.001084$。加上其他状态得到 $0.306776$。两个校正矩为 $0.586436$ 与 $0.403102$，学习率 0.005，实际偏置变化约 $-0.004618$。整档预测同时受输出权重和隐藏特征的影响，变化约 $-0.053082$。

第 13 批后该样本残差首次越过零点。到第 32 批，样本 1 对当前批梯度的直接贡献为零，其他样本仍在更新同一档偏置和共享权重。具体分解见[逐批验证记录](../validation/rl-backprop.md)。

**回到控制问题。** 反传计算的目标是固定标签损失。仿真器负责生成轨迹与标签；闭环评估时网络根据当前状态选档，仿真器推进关节。停稳率、动作一致率和选档操作没有进入本课损失。要判断第 10 轮与第 50 轮的控制表现，需要独立回放。第 08 课沿用所选动作的反传路径，增加由奖励和后继估值构成的目标。

### 08 · DQN：从膝关节交互到闭环控制

[打开实验](http://localhost:18320/#rl-dqn) · [交互与回放实现](../../frontend/src/knee/dqn.ts) · [单动作梯度](../../frontend/src/knee/valueNet.ts) · [训练与扰动验证](../validation/rl-dqn.md)

#### 训练目标从哪里来

同一膝关节、同一组九档力矩，先分清三个实验中用于更新的量。

| 实验 | 当前估值 | 目标来源 | 一条记录直接监督哪些动作 |
|---|---|---|---|
| 第 04 课 Q-learning | 离散状态对应的表项 | 即时奖励加折扣后的后继行最大值 | 已执行的一档 |
| 第 06、07 课固定标签回归 | 共享网络的九个输出 | 复制同一仿真状态，分别试九个首步，再按冻结原表续行 | 九档都有独立分支回报 |
| 第 08 课 DQN | 在线网络中已执行动作的估值 | 即时奖励加目标网络给出的折扣后继价值 | 已执行的一档，其他输出可受共享层更新影响 |

本课随机初始化在线网络，另建结构相同的目标网络并复制初值。训练不加载前几课的参数、Q 表或动作序列。原始输入仍为关节角、角速度、上一执行力矩，经第 06 课的缩放得到 $x_t$。网络只输出九档估值，选档规则把列号映射成力矩。动力学、重力、限幅、积分与奖励由仿真器计算。PD 控制器只用于独立对照。

长期回报满足 $G_t=r_{t+1}+\gamma G_{t+1}$。真实交互刚执行一步时只能观测到当前奖励和后继状态，未来还没有发生。Q-learning 用后继状态的最高估值近似最优续行价值。这个过程称为**自举**。一次更新拟合一步目标；随着后继估值变化，远期奖励可以经多轮更新影响更早状态。训练不需要提前指定每一步正确的制动力矩。[DQN 原文，算法 1](https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf#page=7)

$$
Q^*(s,a)=\mathbb E\!\left[r_{t+1}+\gamma(1-d_t)\max_j Q^*(s_{t+1},j)\mid s_t=s,a_t=a\right].
$$

实际算法用一条转移近似期望，用暂时冻结的网络 $Q_{\bar\theta}$ 近似右侧未知的最优价值。目标是估计最优长期折扣回报，有限训练并不保证达到最优。

#### 从探索到经验回放

前 512 步均匀随机选档，随后在 16,000 步内将探索率从 1 线性降至 0.05。每个决策间隔为 20 ms，期间力矩保持不变，仿真进行 10 次 2 ms 积分。每个回合最多 100 步。第一回合从零位静止开始，后续随机重置。下列片段使用不会自动重置的环境接口，仅说明计算顺序。

```python
# 采集阶段只执行一档。状态保存副本，防止环境复用内存覆盖旧记录。
if rng.random() < epsilon:
    action = rng.integers(len(torque_levels))
else:
    with torch.no_grad():
        action = online(encode(obs)).argmax().item()
next_obs, reward, terminated, truncated, info = env.step(torque_levels[action])
replay.add(obs.copy(), action, reward, next_obs.copy(), terminated, truncated)
if terminated or truncated:
    obs, info = env.reset()
else:
    obs = next_obs
```

一条经验仅保存发生过的转移。抽样时再构造目标，避免将旧网络的预测长期写入经验池。容量 8,192，满后覆盖最早写入的记录。每次均匀有放回抽 32 条，因此一条转移可能被反复使用，也可能在覆盖前没有抽到。回放可以打散连续帧的顺序，但无法保证样本彼此独立。

采集行为包含随机动作，回放数据还可能来自更早的网络。更新时假设后续采取最大估值动作，这与采集行为可以不同，属于离策略学习。第 05 课关注每个箱的访问次数，本课改为比较**最近完整回合与池内目标附近的速度分布**。池中低速帧多也可能来自同一段轨迹，不能把数量直接解释成独立的停稳次数。

#### 复算第 512 步的第一次更新

默认种子为 42。点击“到首次更新”，最新交互的编号是 512，抽样首条的编号是 130。该条记录的动作前状态约为 $q=0.23903$ rad、$\dot q=3.92549$ rad/s、上一力矩 $-4$ N·m。探索实际执行了 $-2$ N·m，后继角度约为 0.31146 rad，角速度约为 3.36711 rad/s。

先用在线网络对动作前状态计算九列预测，取索引 3（从零开始），得到 $0.48784$。后继状态由目标网络估值，最高档是 0 N·m，估值约 $1.95292$。**当前列来自历史动作，后继列来自对未来的估计**。不能在当前状态也取最大值，否则会把一档动作产生的后果用于更新另一档。

$$
y_t=r_{t+1}+\gamma(1-d_t)\max_j Q_{\bar\theta}(x_{t+1},j),\qquad
\delta_t=y_t-Q_\theta(x_t,a_t).
$$

$$
y_{130}\approx-1.41790+0.92\times1.95292=0.37879,\qquad
\delta_{130}\approx0.37879-0.48784=-0.10905.
$$

该任务的各项奖励均非正，因此真实折扣回报不会大于零。正目标来自初期后继估值偏高。即使网络完美拟合当前目标，也不能据此断定价值准确。对多个带误差的估值取最大值还可能带来高估偏差；仅凭此例不能区分随机初始化与最大值偏差的影响。标准 DQN 用目标网络选择并评价后继最高档；[Double DQN](https://arxiv.org/pdf/1509.06461) 将选择交给在线网络，评价仍使用目标网络。本课实现标准 DQN。

#### 终止、截断与单动作梯度

第 512 步时，切换“最近越界”和“最近截断”。转移 499 越界，奖励包含失败惩罚，目标直接取 $-278.44580$。转移 200 达到外部记录时限，维持姿态的任务仍可继续，应从重置前的末状态估计剩余价值。若误将两种情况都当作终止，后者目标就会从约 $-12.84741$ 变为 $-19.26051$。若环境自动重置，应先核对接口提供的末状态。任务本身若有截止时间，则还需定义剩余时间与终止条件。[Gymnasium 时间限制](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)

```python
# 经验池抽样后按同一尺度编码状态。布尔 terminated 只标记真实终止。
x, action, reward, next_x, terminated, truncated = replay.sample(batch_size)
with torch.no_grad():
    future = target_net(next_x).amax(dim=1)
    y = reward + gamma * (~terminated) * future
chosen = online(x).gather(1, action[:, None]).squeeze(1)
assert chosen.shape == y.shape == (batch_size,)
```

第 07 课的残差 $e=\hat Q-y=-\delta$。越界时残差可达数百，若直接使用半平方损失，单项对预测的导数也可达数百。本课采用阈值为 1 的 Huber 损失。小误差按半平方处理，大误差线性增长。

$$
\ell(e)=\begin{cases}
\tfrac12e^2,& |e|\le1,\\
|e|-\tfrac12,& |e|>1,
\end{cases}
\qquad
\nabla_\theta L=\frac1B\sum_{i=1}^B
\operatorname{clip}(e_i,-1,1)\nabla_\theta Q_\theta(x_i,a_i).
$$

阈值只限制对单项预测的导数，参数梯度仍需乘第 07 课中的局部导数。目标在这一步视为常数；每行只取一个动作，分母为 32。转移 130 的单项损失约为 0.005946，整批损失却约为 19.19601。整批更新后该档估值约为 0.47681，不能把这个改变量全归给首条记录。

```python
# 只更新在线网络。目标网络是独立副本，更新计数与交互计数分开。
loss = torch.nn.functional.huber_loss(chosen, y, delta=1.0)
optimizer.zero_grad(set_to_none=True)
loss.backward()
optimizer.step()
updates += 1
if updates % sync_interval == 0:
    target_net.load_state_dict(online.state_dict())
```

可对照 [PyTorch DQN 示例](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html) 的取列和关闭梯度操作。该示例采用软更新；本课使用周期性整组复制，便于单独测量目标改变的影响。浏览器训练使用 Adam 与学习率 0.001，Python 片段无需运行。

#### 固定一批转移，单独检查目标变化

第 512 步执行第一批更新，之后每 2 步更新一次。每 200 次更新后硬同步一次，因此首次同步发生在 $512+2(200-1)=910$ 步。达到 50,000 步时，完成 24,745 次 Adam 更新和 123 次硬同步。初始化复制不计入同步次数。越界会缩短回合，因此比较实验预算时使用环境步数。

实验固定第一次抽取的 32 条经验。每次同步时，先完成在线网络更新，再计算两次损失，中间仅复制权重。首次同步时转移 130 的在线估值保持 $-0.98462$，目标从 $+0.37879$ 变为 $-1.37179$，TD 误差从正变负。整批损失从 13.33927 升至 17.21111。**该次跳变可以归因于目标变化，因为数据和在线权重都固定。** 常规相邻批次的损失还受抽样变化影响，不具有相同的解释条件。

频繁同步会缩短目标固定的时间，过长的间隔则可能保留较早的估值。将同步间隔改为 50 或 800，固定训练预算和种子重新训练。策略会改变后续采样分布，因此整次重训与同步瞬间的受控对照回答不同问题。

#### 从价值估计返回关节运动

在默认配置下训练至 5 万步。检查点关闭探索，不向经验池写入评估轨迹。把零位起步的力矩曲线和末段速度放在一起看：最后一帧速度约为 $-0.0077$ rad/s，但最后 15 步的速度绝对值峰值约为 0.2087 rad/s，超过 0.1 rad/s 的阈值。角度已合格，仍未连续停稳。

保留原策略，只将动作变化权重从 0.05 提到 1。一次相邻换档的代价从 0.003125 增至 0.0625。种子 42 无扰动停稳从 3/8 上升至 7/8，角度 RMSE 却从 0.0403 增至 0.0454 rad。在第 46–48 步施加 $-1.5$ N·m 外力矩后，第二个策略停稳为 0/8。保持动作变化权重 1，再将速度权重从 0.1 提到 1，分别得到 6/8 和 4/8。

所有方案均按第 03 课原始奖励重新计分，以便跨方案对照。不同种子、额外初态以及两种 PD 的结果见[验证记录](../validation/rl-dqn.md)。该实验只验证单关节仿真，随机探索没有在硬件上执行。

#### 从离散到连续动作

若十个电机各有九档，直接枚举联合动作需要 $9^{10}=3{,}486{,}784{,}401$ 列。给每个关节独立选档又会引入关节间耦合如何表达的问题。[Cassie 控制系统图 3](https://arxiv.org/html/2401.16889v1#S5)采用命令、参考运动以及长短期历史输入，策略同时输出十个电机位置目标，低通滤波后由 PD 环计算力矩。下一课先在相同的膝关节上研究连续力矩的采样和优化，把动作表示的变化与整机动力学的变化分开。

## 阶段三 · 连续动作、策略优化与位置控制

### 09 · 连续力矩、随机策略与策略梯度

[打开实验](http://localhost:18320/#rl-policy) · [高斯策略](../../frontend/src/knee/gaussian.ts) · [采样与训练](../../frontend/src/knee/policyGradient.ts) · [单项复算](../../frontend/src/knee/policyProbe.ts) · [多种子验证](../validation/rl-policy.md)

**实验导航与引导。** 六项实验在同一页连续显示，使用固定目录或窄屏下拉框定位。「实验引导」默认开启。实验 02 可先预测换样后哪一项必定不变，再更换噪声，核对理论概率与样本频率。关闭引导保留分布、样本、试算、训练进度和评估条件。各项原理、算例和页末的完整讲义均可独立展开。

**采样与检查点。** 实验 01 独立复现 DQN，实验 02 独立生成高斯样本。实验 03、04 共用同一批次、轨迹和步号。实验 04 的单项试算只改变副本，首次整批更新计入实验 05。实验 05、06 共用检查点选择，默认跟随最新轮次，选定历史记录后续训仍从最新参数开始。保留策略时记录无扰动评估摘要，最近保留的一份权重可用于回放。重置后可换种子或基线重新训练。

#### 第 86 步：一次制动与连续停稳

复现第 08 课种子 42、原始奖励、50,000 步训练。零位静止起步时，第 86 步开始前角度比目标低 0.00420 rad，角速度为 −0.17698 rad/s。此时小腿还在远离目标。固定这个状态，分别施加三种力矩，20 ms 后恢复原 DQN，根据新观测继续选档。

| 第 86 步力矩 | 一步后角速度 / (rad/s) | 末 15 步绝对角速度峰值 / (rad/s) |
|---|---:|---:|
| 2 N·m，原动作 | −0.16509 | 0.20866 |
| 3 N·m，两档之间 | +0.00027 | 0.25071 |
| 4 N·m，下一档 | +0.16563 | 0.24841 |

3 N·m 使本步速度几乎归零，随后仍有速度超出 ±0.1 rad/s。三种方案都未通过连续停稳检查。本次替换只检验一个状态下的制动效果。下面从随机权重独立训练连续策略，不给出目标力矩，也不使用 DQN 估值。

#### 概率、频率与概率密度

设随机变量 $U$ 表示压缩前的动作，$u$ 表示某次采到的值。将 4,096 个样本分箱。某箱有 $n$ 个样本，箱宽为 $\Delta u$，则 $n/4096$ 是频率，除以箱宽才是直方图的高度。箱宽缩小一半时，样本数通常也会减少；真正用于比较不同箱宽的是**面积**。

$$
P(l\le U<h)=\int_l^h p_U(u)\,du,\qquad
p_U(u)=\lim_{\Delta u\to0^+}\frac{P(u\le U<u+\Delta u)}{\Delta u}.
$$

对本课的连续分布，宽度趋近零时区间概率趋近零，密度仍可以很高。例如在密度约为 1.33 的位置，宽度 0.01 的小区间概率约为 0.0133。单个精确数值的概率为零，所以后续比较同一动作在两个分布下的**密度**。

期望是按概率加权的平均值。均值 $\mu$ 描述中心，方差是偏离均值的距离平方的期望，标准差 $\sigma$ 为方差的正平方根。高斯分布由这两个量确定。[NIST 正态分布](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3661.htm)

$$
\mu=\mathbb E[U],\qquad
\sigma^2=\mathbb E[(U-\mu)^2],\qquad
p_U(u)=\frac{1}{\sigma\sqrt{2\pi}}\exp\left(-\frac{(u-\mu)^2}{2\sigma^2}\right).
$$

从标准正态分布抽取 $z$，令 $u=\mu+\sigma z$。标准正态的均值为 0、方差为 1，所以 $u$ 的均值为 $\mu$，方差为 $\sigma^2$。反过来，$z=(u-\mu)/\sigma$ 表示样本离中心有几个标准差。网页默认 $\mu=0.4,\ \sigma=0.3$，中心密度约 1.32981。拖动滑块时保留同一批 $z$；点击「换一批噪声」则固定参数、改变样本。

#### 一个观测如何产生连续力矩

第 08 课网络输出九个动作价值。本课用一个仿射层输出两个数，直接确定动作分布。输入沿用角度偏差、角速度和上一实际力矩的缩放，加上常数 1，将偏置放在每一行的第一列。两行共八个参数，记为 $\theta=(W_\mu,W_s)$。

$$
x=\left[1,\frac{q-q^*}{0.2},\frac{\dot q}{2},\frac{\tau_{\rm prev}}{8}\right]^\top,\quad
\mu=W_\mu x,\quad h=W_s x,\quad s=\operatorname{clip}(h,-4,0.5),\quad \sigma=e^s.
$$

这里 $s$ 表示对数标准差。取指数保证 $\sigma>0$，限幅防止训练中尺度过小或过大。高斯变量可以取任意实数。双曲正切把它单调压缩到 $(-1,1)$，再乘以本模型的力矩上限。

$$
a=\tanh u=\frac{e^u-e^{-u}}{e^u+e^{-u}},\qquad
\tau=\tau_{\rm lim}a,\qquad \tau_{\rm lim}=8\ \mathrm{N{\cdot}m}.
$$

**手算。** 取 $z=0.5$，代入上方滑块的默认值，$u=0.4+0.3\times0.5=0.55$，得到 $a\approx0.50052$，$\tau\approx4.00416$ N·m。网页显示的是实际抽到的第一个样本，默认 $z\approx0.64869$，故力矩约为 4.26561 N·m。

#### 换元后，密度和面积分别怎样变化

$\tanh$ 的导数为 $1-\tanh^2 u$。例如 $a$ 接近 1 时，相同宽度的 $u$ 区间映射成更窄的动作区间。样本对应关系保持不变，密度随宽度反向缩放。[Haarnoja 等，附录 C](https://arxiv.org/pdf/1801.01290#page=12)

$$
\begin{aligned}
p_U(u)\,du&=\pi_\theta(a\mid x)\,da=p_\tau(\tau)\,d\tau,\\
\pi_\theta(a\mid x)&=\frac{p_U(u)}{1-a^2},\qquad
p_\tau(\tau)=\frac{\pi_\theta(a\mid x)}{\tau_{\rm lim}}.
\end{aligned}
$$

手算样本在三个坐标中的密度依次约为 1.17355、1.56582、0.19573 (N·m)⁻¹。图中橙色区间 $[2,4)$ N·m 对应 $u\in[0.25541,0.54931)$，理论概率约 37.573%。固定第一批噪声，将 $\sigma$ 增大到 1，比较中间区间与两端近限区域的样本数。

自然对数把乘积变为和、除法变为减法。下面的 $\ell$ 是**归一化动作**的对数密度。用于力矩密度时再减 $\ln\tau_{\rm lim}$，这个常数不改变参数梯度。

$$
\ell=\ln\pi_\theta(a\mid x)
=-\frac12 z^2-s-\frac12\ln(2\pi)-\ln(1-a^2).
$$

```python
# 单个动作维度。采样时保存 u 和输入，核算时用当前参数重新计算均值、标准差。
dist = torch.distributions.Normal(mu, sigma)
u = dist.sample()
transform = torch.distributions.transforms.TanhTransform()
a = transform(u)
torque = torque_limit * a
log_p = dist.log_prob(u) - transform.log_abs_det_jacobian(u, a)
```

接近饱和时，浮点数中的 $a$ 可能舍入到 ±1。网页直接从 $u$ 计算稳定的对数修正项，避免取零的对数。[PyTorch 2.9 的 TanhTransform](https://docs.pytorch.org/docs/2.9/distributions.html#torch.distributions.transforms.TanhTransform)

#### 从期望回报推导策略梯度

**先看两种结果。** 假设某次决策以概率 $p$ 得到 −6，以概率 $1-p$ 得到 −2。期望 $J=-6p-2(1-p)=-2-4p$，所以 $dJ/dp=-4$。若每次只观察实际发生的一种结果，可以用该结果的回报乘以它的对数概率导数。在 $0<p<1$ 时，两种样本的加权平均恰好给出相同导数：

$$
p\,(-6)\frac{1}{p}+(1-p)\,(-2)\frac{-1}{1-p}=-4.
$$

**从一种结果扩展到整条轨迹。** 本课训练目标是起点开始最多 100 步的期望折扣回报，越界当步计入惩罚，此后奖励视为零。这里明确采用有限窗口；第 08 课的 DQN 估计持续任务价值，在记录截断处还会引入后继估值。

$$
G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_{k+1},\qquad
J(\theta)=\mathbb E_\theta[G_0]=\int G_0(\xi)\,p_\theta(\xi)\,d\xi.
$$

轨迹 $\xi$ 记录初态和实际执行的动作序列，$T$ 是执行步数。初态分布独立于参数，固定初态和动作后，关节运动与奖励都由仿真器确定。根据条件概率乘法，每一步在此前历史给定时的密度进入乘积。即使各步动作并不独立，这个分解仍然成立。

$$
p_\theta(\xi)=p_0(q_0,\dot q_0)\prod_{t=0}^{T-1}\pi_\theta(a_t\mid x_t),\qquad
\nabla_\theta\ln p_\theta(\xi)=\sum_{t=0}^{T-1}\nabla_\theta\ell_t.
$$

因为 $\nabla_\theta\ln p_\theta=(\nabla_\theta p_\theta)/p_\theta$，可以把密度的导数写成密度乘对数密度梯度。在可将求导移入积分的条件下，固定积分中的轨迹，就只需要对它的密度求导：

$$
\begin{aligned}
\nabla_\theta J
&=\int G_0(\xi)\,\nabla_\theta p_\theta(\xi)\,d\xi\\
&=\int G_0(\xi)\,p_\theta(\xi)\,\nabla_\theta\ln p_\theta(\xi)\,d\xi\\
&=\mathbb E_\theta\left[G_0\sum_{t=0}^{T-1}\nabla_\theta\ell_t\right].
\end{aligned}
$$

最后一步恢复了按当前策略采样的期望形式。浏览器用多条轨迹的平均值估计它，无需对物理积分或越界判断求导。[Williams，REINFORCE](https://doi.org/10.1007/BF00992696) · [策略梯度推导](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)

#### 从整条轨迹拆出当前动作的评分

给定动作前历史 $H_t$，当前动作的密度积分恒为 1。对这个等式求导：

$$
\mathbb E[\nabla_\theta\ell_t\mid H_t]
=\int \pi_\theta(a\mid x_t)\nabla_\theta\ln\pi_\theta(a\mid x_t)\,da
=\nabla_\theta\int\pi_\theta(a\mid x_t)\,da=0.
$$

此前的奖励在给定历史时已经确定。它们乘当前对数密度梯度的期望为零，可以从第 $t$ 项中去掉。剩余奖励在 $G_0$ 中从 $\gamma^t$ 开始折扣，而 $G_t$ 中第一项的系数为 1，所以本课保留外层 $\gamma^t$。例如第二个动作对应 $t=1$，其权重从 $\gamma r_2+\gamma^2r_3$ 开始。

$$
\nabla_\theta J=\mathbb E_\theta\left[\sum_t\gamma^t G_t\nabla_\theta\ell_t\right].
$$

还可以减去在给定历史时与本次动作抽样无关的基线。本课每轮随机取八个初态，各自独立采四条轨迹。第 $i$ 条轨迹只用**同组其他三条**在同一时间索引上的回报均值作基线，越界后缺失的回报记零，分母保持为 3。给定起点与其他轨迹后，本条的动作分布未变，所减项的期望仍为零。样本有限时，单批的梯度和波动幅度可能改变。

$$
b_{it}=\frac{1}{K-1}\sum_{j\ne i}G_{jt},\qquad
w_{it}=\gamma^t(G_{it}-b_{it}),\qquad K=4.
$$

**核对首批。** 选第 1 组、轨迹 1、首步。该步奖励 −2.32104，从下一步算起的回报约 −50.26383。其余三条的起点回报约为 −62.27592、−82.21560、−84.70599。

$$
\begin{aligned}
G_0&\approx -2.32104+0.92\times(-50.26383)=-48.56377,\\
b_0&\approx(-62.27592-82.21560-84.70599)/3=-76.39917,\\
w_0&\approx -48.56377-(-76.39917)=+27.83540.
\end{aligned}
$$

负的即时奖励和负的轨迹回报，在与同组基线比较后仍可对应正评分。后续各条轨迹的状态已分离，基线只按起点和时间配对，这个均值不能解释为当前状态的精确价值。

#### 对固定的采样动作求导

优化器执行梯度下降，故单项损失取 $L=-w\ell$。求导时固定 $x,u,w$。重新代入策略时，旧动作 $a=\tanh u$ 和修正项保持不动，标准化距离 $z$ 随参数变化。若保持 $z$ 不变再生成 $u$，比较的就会是不同动作。

$$
z=(u-\mu)e^{-s},\qquad
\frac{\partial z}{\partial\mu}=-\frac1\sigma,\qquad
\frac{\partial z}{\partial s}=-z.
$$

对数密度中 $-z^2/2$ 对 $z$ 的导数为 $-z$。对 $s$ 求导还包括 $-s$ 的导数 $-1$：

$$
\begin{aligned}
\frac{\partial L}{\partial\mu}
&=-w(-z)(-1/\sigma)=-w\frac z\sigma,\\
\frac{\partial L}{\partial s}
&=-w\left[(-z)(-z)-1\right]=-w(z^2-1).
\end{aligned}
$$

手算令 $z=0.5,\ \sigma=0.3,\ w=2$，得均值梯度 −3.33333、对数标准差梯度 +1.5。若单独用这项做小步梯度下降，均值增大，标准差减小。若 $|z|>1$ 且评分仍为正，第二个梯度会变负，更新方向随之改变。

沿用第 07 课的链式法则，仿射输出对每个权重的导数就是对应输入。限幅外的尺度不再变化，本实现约定在两个折点上也取零导数。

$$
\frac{\partial L}{\partial W_{\mu j}}=-w\frac z\sigma x_j,\qquad
\frac{\partial L}{\partial W_{s j}}=-w(z^2-1)x_j\,\mathbf1[-4<h<0.5].
$$

**真实样本。** 首批第 1 组轨迹 1 的首步，$\mu=0.046119,\ \sigma=0.35,\ z=0.330082$，采得 $u=0.161648$，执行 1.282036 N·m。对数密度 0.102424，单项损失 −2.851004。选择均值偏置，输入为 1：

$$
\frac{\partial L}{\partial W_{\mu0}}\approx-27.835398\times0.33008159/0.35=-26.251293.
$$

切换到均值行的角度权重，乘以角度输入 −1.478953，得到 +38.824418。用中心差分核对：仅将选中参数增减 $\varepsilon$，将两次损失之差除以 $2\varepsilon$。不要重新运行环境。

回到均值偏置，只在参数副本上做一次普通梯度下降。学习率 0.001 时，偏置增加 0.026251，采样值到均值的距离缩小，单项损失降到 −3.461840。改为 0.01 时，偏置增加 0.262513，新均值越过样本且距离更大，损失升到 −1.912831。**梯度方向相同，步长会改变结果。**

#### 从一项梯度到一次整批更新

每条轨迹内对实际动作求和，再对 $B=32$ 条轨迹取平均。提前越界的轨迹较短，仍占一个轨迹名额。权重 $w$ 只用于本次反传，在采样参数处，损失的负梯度给出期望回报梯度的样本估计。

$$
L_{\rm batch}=-\frac1B\sum_{i=1}^{B}\sum_{t=0}^{T_i-1}w_{it}\ln\pi_\theta(a_{it}\mid x_{it}).
$$

```python
# 三个轴依次为初态组、同组轨迹、时间；越界后补零，valid 只标记实际执行的步。
groups, k, horizon = reward.shape
G = torch.zeros_like(reward)
future = torch.zeros_like(reward[..., 0])
for t in reversed(range(horizon)):
    future = reward[..., t] + gamma * future
    G[..., t] = future
baseline = (G.sum(dim=1, keepdim=True) - G) / (k - 1)
weight = (G - baseline) * gamma ** torch.arange(horizon, device=G.device)

# log_p 用有效记录的输入和所存 u 重算，顺序与选出的评分一致。
w = weight[valid].detach()
assert w.shape == log_p.shape
loss = -(w * log_p).sum() / (groups * k)
optimizer.zero_grad(set_to_none=True)
loss.backward()
optimizer.step()
```

点击「更新 1 轮」。首步对均值偏置的贡献为 $-26.251293/32\approx-0.820353$，其他项合计 −265.420254，整批梯度约 −266.240607。按第 07 课的 Adam 公式，第一次校正后的矩为 $g$ 和 $g^2$，偏置增加约 0.03。两行权重同时更新，原状态对应的均值变为 0.127402，标准差变为 0.322677。

**换到轨迹 3 的首步。** 该项评分约为 −17.03371，单项均值偏置梯度为 +7.53627，整批梯度却为负。该样本的对数密度从 0.128941 上升到 0.218690。用同一状态和样本切换参数，区分单项优化方向与所有参数共同作用后的结果。

#### 重新采样、训练与冻结评估

每轮只更新一次，再按新策略采集。训练使用 $\tau=8\tanh(\mu+\sigma z)$。确定性评估使用 $\tau=8\tanh\mu$，由于变换单调，它是该力矩分布的中位数，一般与均值不同。切换检查点不改变后续训练的起点。

点击「训练至 100 轮」，对照第 10、25、100 轮。默认种子下，第 10 到 25 轮的确定性平均回报从 −7.850 升至 −7.697，停稳却从 8/8 降到 0/8。零位起步时，第 25 轮末段速度几乎为零，但角度偏差约 +0.06729 rad，已经超出 ±0.03 rad。第 100 轮停稳恢复为 8/8。将同权重采样、连续 PD 和保留的策略分别作为对照，再施加外力。分开记录同一分布的采样波动、不同种子的训练差异和实际控制误差。

本实验使用直接力矩。作为工程对照，[Cassie 双历史控制器](https://arxiv.org/html/2401.16889v1#S5)从命令、参考运动和历史观测与动作计算十个电机位置目标，再经过低通滤波和关节 PD 计算力矩。第 14 课再改变控制接口。当前留一基线要求同一起点能重复采样，且后续各条轨迹已访问不同状态。第 10 课将用 Critic 从当前观测估计后续回报。

### 10 · Actor-Critic、状态价值与时序差分

**第 10–12 课共用的回放设置。** 在闭环评估中选择初态、策略 A/B、采样方式和扰动后，追加训练与暂停均保留这些条件。「跟随最新」自动选择最新完整检查点。指定历史轮次时，追加训练后仍可复查同一轮。显式重置对应训练组时，检查点和回放条件一起恢复默认值。

[打开第 10 课](http://localhost:18320/#rl-actor-critic) · [完整算例与训练验证](../validation/rl-actor-critic.md) · [浏览器讲义](../../src/robotics_lab/rl_actor_critic.py)

**实验导航与引导。** 六项实验在同一页连续显示，使用固定目录或窄屏下拉框定位。「实验引导」默认开启。实验 04 可先预测后继估值增加 3 时的 TD 误差变化，再用滑块或按钮验证。任务末步的后继项为零，可直接核对。开关引导保留观测、试算和两组训练进度。各项推导、算例和完整讲义始终可展开。

**数据与参数更新。** 01–04 共用选中的轨迹和步号。02 的首步替换仅作用于 Q 分支；03 固定 Actor，单独拟合两份 Critic；04 读取其中一份网络，后继估值偏移只用于试算。05 从独立初值重新采样、更新策略，06 只读 05 的检查点。单训与联合训练分别计数，重置其中一组不会清空另一组。

**01 · 比较条件。** 复现第 09 课首批第 1 组。轨迹 1 第 8 步的角速度从 0.71819 变为 −0.14319 rad/s，力矩为 −4.23257 N·m。回报 −62.67331 高于其他三条的平均值 −106.82490，原评分为 +44.15158。但其余轨迹在动作前的速度都为负。要评价当前动作，需控制动作前状态，再改变首步的选择规则。

步号从 1 显示，公式从 $t=0$ 计时。将剩余步数纳入状态 $s_t=(q_t,\dot q_t,\tau_{t-1},100-t)$。保留原策略只读取前三项的限制，Critic 额外读取剩余步数。对本课的有限时域目标，越界和第 100 步均结束任务，保留当步奖励并令 $m_t=0$，其他情况 $m_t=1$。若仅因采集长度切段而任务仍在继续，应保留后继项。[Gymnasium 的时限说明](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)

**02 · 从条件平均到优势。** 若某状态的两种回报为 −2 和 −8，各占 3/4 和 1/4，则平均为 −3.5。把条件换为「固定状态」和「同时固定状态与动作」，分别得到状态价值与动作价值。这里的动作 $a$ 是归一化力矩。

$$
V^\pi(s)=\mathbb E_\pi[G_t\mid s_t=s],\qquad
Q^\pi(s,a)=\mathbb E_\pi[G_t\mid s_t=s,a_t=a].
$$

先按首步动作分组求均值，再按每个动作的概率加权。对于连续动作，区间宽度趋近零，求和变为积分。优势是指定动作相对策略平均值的增量，按同一策略抽样的动作优势平均为零。

$$
V^\pi(s)=\int_{-1}^1\pi(a\mid s)Q^\pi(s,a)\,da,\quad
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s),\quad
\mathbb E_{a\sim\pi}[A^\pi(s,a)]=0.
$$

在[配对仿真](../../frontend/src/knee/branches.ts)中，各对独立，同对从第二步起共享标准噪声，力矩按各自的新状态重新计算。先求每对回报差 $D_i$，再估计平均差和标准误，避免把同对的两个回报当作独立样本。

$$
D_i=G_i^{\rm fixed}-G_i^{\rm policy},\qquad
\widehat A=\bar D=\frac1N\sum_iD_i,\qquad
{\rm SE}(\bar D)=\sqrt{\frac{\sum_i(D_i-\bar D)^2}{N(N-1)}}.
$$

第 8 步取 4096 对，策略均值 −42.18711，固定首步均值 −51.89083，优势约 −9.70372，标准误约 0.09551。单条原回报减去策略均值得 −20.48621，仍包含后续采样的随机影响。第 4 步即时奖励为 −2.70742，但固定首步的平均回报比策略均值高 13.13920。

**03 · 冻结 Actor，独立训练 Critic。** 对每一步反复分支代价较高，可在已采轨迹上拟合一个以状态为输入的价值函数。设 $\mu=\mathbb E[G\mid s]$，在 $G-v$ 中加减 $\mu$，展开平方后交叉项为零：

$$
\mathbb E[(G-v)^2\mid s]=
\mathbb E[(G-\mu)^2\mid s]+2(\mu-v)\underbrace{\mathbb E[G-\mu\mid s]}_{0}+(\mu-v)^2.
$$

第一项与预测 $v$ 无关，最后一项在 $v=\mu$ 时最小。这解释了平方损失拟合条件均值的原因，也解释了为什么估值准确时单次回报仍可能有残差。

[价值网络](../../frontend/src/knee/critic.ts)使用 32 个 ReLU 单元和一个线性输出。末层可输出负值。第 8 步输入为 $( -1.46679,0.35909,0.21195,0.93 )$。

$$
x=\left(\frac{q-q^*}{0.2},\frac{\dot q}{2},\frac{\tau_{\rm prev}}{8},\frac{100-t}{100}\right),\quad
z_j=b_j+\sum_i W_{ji}x_i,\quad h_j=\max(0,z_j),\quad V_\phi=c+\sum_j v_jh_j.
$$

设目标为 $y$，误差 $e=V_\phi-y$。沿用第 07 课的链式法则，对半平方损失逐层求导：

$$
\ell_V=\tfrac12 e^2,\qquad
\frac{\partial\ell_V}{\partial c}=e,\qquad
\frac{\partial\ell_V}{\partial v_j}=e h_j,\qquad
\frac{\partial\ell_V}{\partial W_{ji}}=e v_j\mathbf1_{z_j>0}x_i.
$$

初始 $V_\phi=0.11266$，以原回报为标签，$e=62.78598$。第一个单元 $h_1=0.18447$、$v_1=-0.02499$，输出权重梯度约 11.58192，角差权重梯度约 2.30126。中心差分只移动选中权重，固定同一标签。另采训练集，同时训练 MC 与 TD 两份网络，原首批只验证。切换隐藏单元，观察未激活时的导数。

**04 · 从回报递推到一步 TD。** 把本步奖励移出折扣和，剩余项提出一个 $\gamma$。固定状态与本步动作，在后继状态上先求条件均值，再对本步转移求平均，得到 Bellman 关系。

$$
\begin{aligned}
G_t&=r_{t+1}+\gamma m_tG_{t+1},\\
Q^\pi(s,a)&=\mathbb E[r_{t+1}+\gamma m_tV^\pi(s_{t+1})\mid s,a],\\
V^\pi(s)&=\mathbb E_\pi[r_{t+1}+\gamma m_tV^\pi(s_{t+1})\mid s].
\end{aligned}
$$

使用旧网络的后继估值构造目标，称为自举。目标减当前预测得到 TD 误差。若旧网络准确，则给定当前状态与动作后的 TD 误差期望就是优势。令 $\eta=V_{\rm old}-V^\pi$，将近似价值代入即可分离误差来源。[Schulman 等，式 9–10](https://arxiv.org/pdf/1506.02438#page=4)

$$
y_t=r_{t+1}+\gamma m_tV_{\rm old}(s_{t+1}),\qquad
\delta_t=y_t-V_{\rm old}(s_t),\qquad
\delta_t-\delta_t^{V^\pi}=\gamma m_t\eta(s_{t+1})-\eta(s_t).
$$

初始第 8 步 $\delta=-2.13651+0.92\times0.17689-0.11266\approx-2.08644$。增加后继估值 3，评分增加 2.76，符号翻转。末步 $m_t=0$，同一操作对评分没有影响。

**05 · 三种方案与两条更新路径。** 对固定状态，与本步动作无关的基线可提出积分。对数密度的梯度乘密度得到密度梯度；策略归一化，积分的梯度为零。[策略梯度与基线](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)

$$
\mathbb E_{a\sim\pi_\theta}[b(s)\nabla_\theta\log\pi_\theta(a\mid s)]
=b(s)\nabla_\theta\int\pi_\theta(a\mid s)\,da=0.
$$

冻结的状态基线不改变期望策略梯度。留一基线还需给定起点与本步之前的信息，其他轨迹的采样独立于当前动作。后继状态却依赖动作，TD 中后继估值的误差可能改变梯度期望。

| 方案 | 策略评分 | 价值目标 |
|---|---|---|
| REINFORCE | $G_t-b_t$ | 无价值网络 |
| MC 基线 | $G_t-V_{\rm old}(s_t)$ | $G_t$ |
| TD(0) Actor-Critic | $y_t-V_{\rm old}(s_t)$ | $r_{t+1}+\gamma m_t V_{\rm old}(s_{t+1})$ |

沿用第 09 课的起点折扣，令 $w_{it}=\gamma^t\widehat A_{it}$，其中评分按上表选择。$\operatorname{sg}$ 表示保留数值、停止反传。Actor 除以轨迹总数 $B$，Critic 除以有效步数 $M$。TD 只对当前状态预测求导，称为半梯度。

$$
L_\pi=-\frac1B\sum_{i,t}\operatorname{sg}(w_{it})\log\pi_\theta(a_{it}\mid s_{it}),\qquad
L_V=\frac1{2M}\sum_{i,t}(V_\phi(s_{it})-\operatorname{sg}(y_{it}))^2.
$$

```python
# 有效步已展平；后继来自重置前的状态，old_v 与 next_v 均在更新前计算。
with torch.no_grad():
    y = G if mode == "mc" else reward + gamma * active * next_v
    score = G - loo if mode == "reinforce" else y - old_v
    weight = gamma ** t * score
actor_loss = -(weight * log_p).sum() / trajectory_count
if mode != "reinforce":
    critic_loss = 0.5 * (value - y).square().mean()
```

三组重新初始化，分别用新策略采集每一轮轨迹。初始第 8 步的三种权重为 +24.62981、−35.02494、−1.16391。比较单项梯度、其余记录的贡献和两套 Adam 的校正矩。独立拟合的网络与联合训练的参数、随机流都分离。

**06 · 冻结评估。** 仅运行 Actor，将 $8\tanh\mu$ 直接作为力矩指令。检查第 10、25、100 轮的平均回报、末段角差、速度峰值及停稳率。种子 42 第 100 轮 TD 策略从零位起步，末段速度接近零，角差仍为 0.12582 rad，超过 0.03 rad 的容差。换种子复训后再判断该现象是否稳定。

作为工程对照，[RSL-RL v1.0.2](https://github.com/leggedrobotics/rsl_rl/blob/v1.0.2/rsl_rl/modules/actor_critic.py#L113-L126)分别调用动作采样、确定性推理与价值估计。[Unitree G1 训练环境](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_env.py#L60-L88)在特权观测中增加机身线速度，位置控制模式下由[关节 PD](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot.py#L291-L302)把位置偏移和反馈换算为力矩。本课保留直接力矩接口。第 11 课再讨论多步 TD 误差的组合。

### 11 · 轨迹采集与广义优势估计（GAE）

[打开实验](http://localhost:18320/#rl-gae) · [讲义与六个代码算例](../../src/robotics_lab/rl_gae.py) · [多种子与采集长度验证](../validation/rl-gae.md)

**实验导航与引导。** 八项实验在同一页连续显示，使用固定目录或窄屏下拉框定位。「实验引导」默认开启。实验 03 可预测最长估计是否保留后继项，再将单条试算的 $\lambda$ 设为 1，核对加权优势与最长估计。开关引导保留当前片段、采集记录和训练进度。各项原理与页末的完整讲义均可独立展开。

**参数与记录。** 实验 01–03 共用起始动作、评价步数和 Critic 检查点；04 固定所选首步，重新采样后续动作。实验 05 和 06 共用采集矩阵。06 可一次性复制 03 的 $\lambda$，后续调整互不影响。实验 07 按五个固定的 $\lambda$ 独立采集和更新；08 只读取 07 的检查点。

**01 · 第 7 步的评分随评价长度改变。** 冻结第 09 课初始 Actor，使用第 10 课独立训练 100 轮的 MC Critic。首批第 1 组轨迹 1 的第 7 步，施加 +1.69561 N·m 后角速度由 0.5887 变为 0.7182 rad/s。第 8 步施加 −4.23257 N·m，速度又变为 −0.1432 rad/s。先用第 7 步的实际奖励和后继预测评价，再逐步增加后续奖励。

**02 · 从一步到多步。** 令 $V_t$ 表示采集时的冻结预测。页面第 7 步对应 $t=6$。在同一回合内，每将预测起点往后移一步，就多使用一次实际奖励。到达任务终点时，末项价值取零。

$$
\begin{aligned}
G_t^{(1)}&=r_{t+1}+\gamma V_{t+1},\\
G_t^{(2)}&=r_{t+1}+\gamma(r_{t+2}+\gamma V_{t+2}),\\
G_t^{(n)}&=\sum_{k=0}^{n-1}\gamma^k r_{t+k+1}+\gamma^n V_{t+n}.
\end{aligned}
$$

减去同一个起始价值，得到多步优势。前两步 TD 误差按相同起点折扣，正负两项 $\gamma V_{t+1}$ 相互抵消。每多加一步都发生同样的抵消。

$$
\begin{aligned}
\delta_t+\gamma\delta_{t+1}
&=r_{t+1}+\gamma V_{t+1}-V_t+\gamma r_{t+2}+\gamma^2 V_{t+2}-\gamma V_{t+1}\\
&=G_t^{(2)}-V_t,\\
\hat A_t^{(n)}&=G_t^{(n)}-V_t=\sum_{k=0}^{n-1}\gamma^k\delta_{t+k}.
\end{aligned}
$$

代入第 7–9 步的误差 +4.76985、−12.96067、+9.53820。只看一步得到 +4.76985，再加上第二项乘 0.92 得 −7.15396，第三项乘 $0.92^2$ 后累加得 +0.91917。三个数使用同一初始状态与动作，改变的是后续实际奖励和末端预测的分工。

**03 · 从等比权重推导 GAE。** 给定一段长度为 $H$ 的连续记录。先留出总权重 1，每次分配剩余部分的 $1-\lambda$，最长估计接收剩余全部权重。前 $H-1$ 项各自写成两个相邻幂之差，求和即可验证总和为 1。

$$
w_n=\begin{cases}
(1-\lambda)\lambda^{n-1},&1\le n<H,\\
\lambda^{H-1},&n=H,
\end{cases}
\qquad
\sum_{n=1}^{H}w_n=\sum_{n=1}^{H-1}(\lambda^{n-1}-\lambda^n)+\lambda^{H-1}=1.
$$

五步示例取 $\lambda=0.8$，权重依次为 20%、16%、12.8%、10.24%、40.96%。把多步优势逐项展开，第一个误差在全部长度中出现，第二个只出现在长度至少为 2 的项里。一般地，第 $k+1$ 个误差前的系数是原折扣 $\gamma^k$ 乘所有长度至少为 $k+1$ 的混合权重之和 $\lambda^k$。[GAE 原论文，式 10–16](https://arxiv.org/pdf/1506.02438#page=4)

$$
\hat A_t=\sum_{n=1}^{H}w_n\hat A_t^{(n)}
=\sum_{k=0}^{H-1}\gamma^k\delta_{t+k}\sum_{n=k+1}^{H}w_n
=\sum_{k=0}^{H-1}(\gamma\lambda)^k\delta_{t+k}.
$$

取出首项，剩下的部分提出 $\gamma\lambda$，括号中就是下一时刻到同一片段末尾的优势。逆序计算每个误差只需一次。第 7 步起取三步，$\gamma=0.92,\lambda=0.95$：

$$
\hat A_t=4.76985+0.874(-12.96067+0.874\times9.53820)\approx0.72823.
$$

点击「使用全部剩余步」，评价长度变为 94。$\lambda=0$ 得一步 TD，$\lambda=1$ 得原回报减起始估值。若改为提前切段，后者还含批尾价值预测。

**04 · 检验偏差与方差。** 固定第 7 步状态与首步动作，多次抽样后续动作，用独立的配对分支均值作为优势参考。令 $X$ 为一次评分，$\mu=\mathbb E[X]$。在差值中加减 $\mu$，交叉项因 $\mathbb E[X-\mu]=0$ 消失。

$$
\mathbb E[(X-A)^2]=\mathbb E[(X-\mu)^2]+(\mu-A)^2.
$$

默认的 4096 对分支给出参考优势 +3.41972，配对标准误 0.08783。另取 1024 条后续轨迹，$\lambda=0.95$ 的样本均值为 +7.64092，标准差 11.20161。对比单条原轨迹的 −7.4280，区分单次评分和平均趋势。

完整 MC 评分的条件均值与真实优势相差 $V^\pi(s)-V_{\rm old}(s)$。固定状态后，该项与当前动作无关，按第 10 课的基线推导，对期望策略梯度的贡献为零。多步自举还引入依赖动作的后继预测误差。评分均方误差、梯度偏差与最终控制误差需要分别测量。

**05–06 · 采集、重置与逆序递推。** [采集矩阵](../../frontend/src/knee/gaeBuffer.ts)每行一个批内时刻，每列一个环境。分开保存重置前的后继观测与新初态。用 $b_t$ 决定是否自举，用 $c_t$ 决定是否继续传播本批同回合的优势。[Gymnasium 时限说明](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)

| 转移 | 自举 b | 传播 c |
|---|---:|---:|
| 同一回合内的连续记录 | 1 | 1 |
| 越界或完成规定的 100 步 | 0 | 0 |
| 外部提前重置，任务本可继续 | 1 | 0 |
| 采集批尾，任务仍继续 | 1 | 0 |

$$
\delta_t=r_{t+1}+\gamma b_t V_{\rm old}(s_{t+1})-V_{\rm old}(s_t),\qquad
\hat A_t=\delta_t+\gamma\lambda c_t\hat A_{t+1},\qquad
\hat R_t=V_{\rm old}(s_t)+\hat A_t.
$$

```python
# 每个张量均按时间行、环境列对齐。任务终点和外部提前重置分开记录。
bootstrap = ~(failed | task_end)
propagate = bootstrap & ~external_reset
propagate[-1] = False
delta = reward + gamma * bootstrap * next_value - old_value
adv = torch.zeros_like(delta)
carry = torch.zeros_like(delta[0])
for t in reversed(range(len(delta))):
    carry = delta[t] + gamma * lam * propagate[t] * carry
    adv[t] = carry
target = old_value + adv
```

环境 3 在第 4 行之后提前重置，给第 5 行的奖励加 5，正确递推不会改变第 4 行。若错误地跨回合传播，第 4 行相对同一故障下未修改的记录多出 $0.92\times0.95\times5=4.37$。只有逐列完成逆推之后，才将时间与环境两轴展平。

**07–08 · 五组真实更新与闭环回放。** 以 0、0.5、0.8、0.95、1 为五组 λ。沿用第 10 课的起点折扣，把 $\gamma^t\hat A_t$ 作为策略权重，$\hat R_t$ 作为价值目标，两者冻结后再应用独立的 Adam。协议 A 采完整任务轨迹；协议 B 每环境采固定步数，保留跨批的状态与任务时钟。前者用两端复现 MC 与 TD，后者检验自举和更新频率。两种协议采样预算不同，比较时同时记录轮数、步数、回报、角差和停稳数。

工程对照：[Unitree G1 配置](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/g1/g1_config.py#L83-L101)继承[基础参数](https://github.com/unitreerobotics/unitree_rl_gym/blob/276801e46c5d433564f24658bac64f254b7d2d4b/legged_gym/envs/base/legged_robot_config.py#L170-L190)中的 $\gamma=0.99,\lambda=0.95$ 和每环境 24 步。另可对读 RSL-RL v3.1.0 的[批尾估值](https://github.com/leggedrobotics/rsl_rl/blob/v3.1.0/rsl_rl/algorithms/ppo.py#L158-L163)和[逆序计算](https://github.com/leggedrobotics/rsl_rl/blob/v3.1.0/rsl_rl/storage/rollout_storage.py)。本课保留原单膝折扣和直接力矩控制，只在训练时计算优势。第 12 课再引入新旧策略密度比。

### 12 · PPO 裁剪与优化

[打开实验](http://localhost:18320/#rl-ppo) · [逐项推导与算例](../../src/robotics_lab/rl_ppo.py) · [代理目标](../../frontend/src/knee/ppoObjective.ts) · [优化与训练](../../frontend/src/knee/ppoTraining.ts) · [验证记录](../validation/rl-ppo.md)

**实验导航与引导。** 十项实验在同一页连续显示。实验 01–04 从旧样本推导密度比并核对首次更新，05–07 检查裁剪、梯度分叉与 KL，08–10 比较固定批次优化、重新采集训练和冻结回放。通过固定目录或窄屏下拉框定位实验。「实验引导」默认开启，提供操作提示和预测题。实验 01、05 在回看更新前的记录或将优势反号后，按实际读数核对预测。关闭引导仍可操作全部实验、展开相关原理和算例，保留试算、预测与训练进度。页末「完整讲义」保留完整推导、操作步骤、练习与来源。

**读数与参数更新。** 实验 01 回看预先复算的各次更新，03 和 07 的分布试算不改变该记录。05 仅在点击「代入实验 01」时复制优势与密度比。实验 08 单独累计旧批次的优化次数；实验 09 使用独立初始化的训练器，按重新采集的轮数计数。实验 10 只读实验 09 的检查点。

**实验 01 · 同一个动作的两次密度计算。** 沿用第 11 课协议 B，32 个环境各采 24 步，逐列计算 GAE，再按行展开。首批第 2 行环境 0，采集力矩为 $+4.26349$ N·m，优势为 $-37.93292$。策略更新一次后，对原观测和原动作重算密度。保留采集时的观测、原始动作 $u$、旧对数密度、旧分布参数、任务时刻、优势和价值目标，避免把参数更新与重新抽样混在一起。

**实验 02 · 从三个动作推导重要性采样。** 在同一个状态下，三个动作的评价为 $(2,5,8)$，旧概率 $p=(0.5,0.3,0.2)$，新概率 $q=(0.2,0.3,0.5)$。直接按旧分布取平均得到的期望为 $4.1$，希望估计的新期望为 $5.9$。在新期望的每项中插入 $p_i/p_i$。只要 $q_i>0$ 时 $p_i>0$，就能用旧抽样估计这个和：

$$
\sum_i q_i f_i=\sum_{i:p_i>0}p_i\frac{q_i}{p_i}f_i
=\mathbb E_p[\rho f],\qquad
\hat F_n=\frac1n\sum_{j=1}^n\rho(a_j)f(a_j),\quad a_j\sim p.
$$

每次抽到 A、B、C 时分别把 $0.8,5,20$ 加入累计和。若抽到的次数为 $5,3,2$，结果恰为 $5.9$。固定两个分布和评价，独立抽样时，令 $Y=\rho f$，由 $\operatorname{Var}(Y)=\mathbb E[Y^2]-\mathbb E[Y]^2$ 得：

$$
\operatorname{Var}(\hat F_n)=\frac1n\left(\sum_{i:p_i>0}\frac{q_i^2 f_i^2}{p_i}-(\mathbb E_q f)^2\right).
$$

若把 C 的旧概率降至 $0.01$，新概率仍为 $0.5$，每次抽到 C 就贡献 $400$。十次中一次也未抽到的概率为 $0.99^{10}\approx90.4\%$。改变样本数并对照 128 次重复试验的标准差。

**实验 03 · 从区间概率到连续动作。** 将连续动作轴分成小段，每段概率近似为密度乘区间宽度。取同一小段的概率比，宽度抵消。把分段宽度逐渐缩小，离散求和转为积分：

$$
\int q(a\mid s)f(s,a)\,da
=\int p(a\mid s)\frac{q(a\mid s)}{p(a\mid s)}f(s,a)\,da.
$$

等式固定了状态。相同初态分布和动力学下，整条轨迹的密度比为沿途各动作比值的乘积。PPO 用单步比值，保留旧状态分布与旧优势，得到局部代理目标。新策略的实际回报还受后续状态变化影响。[TRPO 对旧状态分布的近似](https://proceedings.mlr.press/v37/schulman15.html)

从第 09 课的高斯密度开始，取自然对数。压缩前后有 $\pi(a)\,da=p(u)\,du$，$a=\tanh u$。旧、新策略在同一个 $u$ 上使用相同变换，所以雅可比项相消。再换成力矩密度时共同的 $1/8$ 也抵消。[压缩变换推导，附录 C](https://arxiv.org/pdf/1801.01290#page=12)

$$
\begin{aligned}
\ell &= -\tfrac12((u-\mu)/\sigma)^2-\ln\sigma-\tfrac12\ln(2\pi)-\ln(1-\tanh^2u),\\
\rho &= \exp(\ell_\theta-\ell_{\rm old})
\approx\exp(-0.40679+0.77796)=1.44943.
\end{aligned}
$$

条件独立的多维动作，先沿动作维度求和对数密度差，再对每条记录取一次指数。两维比值均为 $1.1$ 时联合比为 $1.21$，已超过 $1.2$。

**实验 04 · 对齐第 11 课的第一次更新。** 旧密度和优势为常数。对指数函数求导，得到原函数乘指数的导数：

$$
\nabla_\theta(\rho_i\hat A_i)=\rho_i\hat A_i\nabla_\theta\ell_{\theta,i},\qquad
\mathcal L=-\frac1{32}\sum_{i=1}^{768}\gamma^{t_i} L_i.
$$

首次更新前 $\rho_i=1$，$L_i=\rho_i\hat A_i$，梯度与第 11 课一致。这里 $t_i$ 是任务内从零开始的时刻，沿用本课程的外层折扣与环境数分母。选第 10 批还要保留前九批的 Adam 历史矩。

**实验 05 · 分符号推导裁剪。** 设 $l=1-\epsilon,h=1+\epsilon$，$c=\max(l,\min(\rho,h))$。直接裁剪使两侧都变平。PPO-Clip 用两项中较小的一项，只限制沿有利方向继续提高单项代理目标的幅度。提出正数时保留大小次序，提出负数时次序反转。[PPO 原论文，式 7](https://arxiv.org/pdf/1707.06347#page=3)

$$
L=\min(\rho\hat A,c\hat A)=
\begin{cases}
\hat A\min(\rho,h)&\hat A>0,\\
\hat A\max(\rho,l)&\hat A<0,\\
0&\hat A=0.
\end{cases}
$$

| 优势 | 密度比 | 原目标 | 直接裁剪 | PPO 目标 | PPO 对比值的斜率 |
|---:|---:|---:|---:|---:|---:|
| +2 | 1.4 | 2.8 | 2.4 | 2.4 | 0 |
| +2 | 0.6 | 1.2 | 1.6 | 1.2 | +2 |
| −2 | 1.4 | −2.8 | −2.4 | −2.8 | −2 |
| −2 | 0.6 | −1.2 | −1.6 | −1.6 | 0 |

这里 $\epsilon=0.2$。在有效折点两侧斜率不同，本课恰在折点时沿原分支计算。最小化损失时，取负号使两个候选的最小值变成负候选的最大值。可对照 [RSL-RL v3.1.0 的策略与价值损失](https://github.com/leggedrobotics/rsl_rl/blob/v3.1.0/rsl_rl/algorithms/ppo.py#L270-L287)。

**实验 06 · 从单项斜率到真实参数位移。** 固定原动作，写 $z=(u-\mu)/\sigma$。高斯对数密度对均值的导数为 $z/\sigma$，对对数标准差的导数为 $z^2-1$。仿射输出再乘输入特征；对数标准差限幅处按本课约定对原值取零导数。用单项损失 $D_i$ 的中央差分检查链式法则：

$$
\partial_j D_i=-\gamma^{t_i}\frac{\partial L_i}{\partial\rho_i}\rho_i\,\partial_j\ell_{\theta,i}
\approx\frac{D_i(\theta+\delta e_j)-D_i(\theta-\delta e_j)}{2\delta}.
$$

平坦只使当前这一项的贡献归零。其他记录仍更新共享权重，Adam 还保留历史矩。将同一检查点分别按单项 SGD、单项 Adam、整批 SGD、整批 Adam 再走一步，保留原分母，比较同一动作的密度比。[Adam 算法 1](https://arxiv.org/pdf/1412.6980#page=2)

**实验 07 · 整条分布的变化。** 对单点而言，均值分处样本两侧的两个等宽高斯可以给出同样的密度。用旧分布给各点加权，计算旧、新对数密度差的平均，称为 KL 散度。交换两者还会改变权重。[Kullback 与 Leibler，1951](https://doi.org/10.1214/aoms/1177729694)

$$
D_{\rm KL}(p\Vert q)=\mathbb E_p[-\ln(q/p)]=\int p(u)\ln\frac{p(u)}{q(u)}\,du.
$$

函数 $x-1-\ln x$ 在 $x=1$ 取最小值 0。代入 $x=q/p$，得到 $-\ln(q/p)\ge 1-q/p$，在本课高斯下积分得 $D_{\rm KL}\ge 1-1=0$。代入高斯对数密度，将 $u-\mu_1$ 拆成 $u-\mu_0$ 与 $\mu_0-\mu_1$ 之和。按旧分布平均后，交叉项为零：

$$
\begin{aligned}
\mathbb E_0[(u-\mu_1)^2]&=\sigma_0^2+(\mu_0-\mu_1)^2,\\
D_{\rm KL}(p_0\Vert p_1)&=\ln\frac{\sigma_1}{\sigma_0}+
\frac{\sigma_0^2+(\mu_0-\mu_1)^2}{2\sigma_1^2}-\frac12.
\end{aligned}
$$

保持标准差不变，均值右移一个旧标准差，解析 KL 为 $0.5$ nat。有限个旧动作上的对数密度差均值可能为负。固定批次里，解析 KL 对每个旧状态积分再平均，越界率统计比值落在区间外的记录，平坦区比例还需要优势符号。三者分开记录。

**实验 08–10 · 区分旧批次优化与新轨迹评估。** 先固定一批，比较 GAE 单次、无裁剪、直接裁剪、PPO 0.1、0.2、0.3。随后移除直接裁剪对照，五组每轮独立重新采集，各自更新 Actor 和 Critic。最后冻结策略，从相同初态检查回报、末段角速度、力矩与停稳率。裁剪目标不对 KL 或实际比值施加硬约束。[OpenAI Spinning Up 的 PPO-Clip 说明](https://spinningup.openai.com/en/latest/algorithms/ppo.html)

本课按整批更新，KL 只读。第 13 课再引入打乱、小批次与优化预算。单膝策略直接输出力矩；公开 G1 训练示例的 47 维观测经策略得到 12 个位置偏移，再由 PD 换算力矩，参见 [G1 训练参数实读](rl-practice.md)。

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
