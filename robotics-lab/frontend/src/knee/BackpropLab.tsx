// 第 07 课：沿用第 06 课的固定数据与默认初始化，逐批复算 Adam 训练和关节表现。
import { useMemo, useState } from "react";
import { batchDetail, continueTraining, traceEpoch, watch, type Trace } from "./backprop";
import { fmt, pct, Slider } from "./Controls";
import { ChainProbe, DescentProbe, LossProbe } from "./GradientProbe";
import { knee, period, torqueIndex, torques } from "./model";
import { cases } from "./training";
import { referenceEpisodes, useReference } from "./useReference";
import { adam, netDefaults } from "./valueNet";
import { makeDataset, type Dataset } from "./valueSamples";
import "./backprop.css";

function ResidualPlot({ errors, included, at, seek }: {
  errors: number[]; included: number; at: number; seek: (i: number) => void;
}) {
  const end = errors.length-1;
  const hi = Math.max(0.01, ...errors), lo = Math.min(-0.01, ...errors);
  const x = (i: number) => 66 + 675 * i / end;
  const y = (v: number) => 18 + 134 * (hi-v) / (hi-lo);
  return <div className="grad-plot">
    <svg viewBox="0 0 766 190" role="img" aria-label="首轮每次参数更新后的单项残差"
      onClick={e => {
        const rect = e.currentTarget.getBoundingClientRect();
        const u = (e.clientX - rect.left) / rect.width * 766;
        seek(Math.max(1, Math.min(end, Math.round((u-x(0))*end/675))));
      }}>
      <rect x={x(included)} y="9" width={x(1)-x(0)} height="154" fill="#ffe5c6" />
      {[hi, 0, lo].map(v => <g key={v}>
        <path d={`M66 ${y(v)}H741`} stroke={v ? "#d9e5ea" : "#71879a"} strokeDasharray={v ? undefined : "5 3"} />
        <text x="58" y={y(v)+4} textAnchor="end">{fmt(v, 3)}</text>
      </g>)}
      <polyline points={errors.map((v,i) => `${x(i)},${y(v)}`).join(" ")} fill="none" stroke="var(--a)" strokeWidth="2.4" />
      {errors.map((v,i) => <g key={i}>
        {!(i%4) && <text x={x(i)} y="182" textAnchor="middle">{i}</text>}
        <circle cx={x(i)} cy={y(v)} r={i===at ? 5 : 2.7} fill={i===at ? "var(--b)" : "var(--a)"} />
      </g>)}
      <path d={`M${x(at)} 9V163`} stroke="var(--b)" strokeDasharray="3 3" />
    </svg>
  </div>;
}

function BatchTrace({ trace, action }: { trace: Trace; action: number }) {
  const row = trace.data.train[0];
  const { errors, included } = watch(trace, row, action);
  const [at, seek] = useState(included+1);
  const step = trace.steps[at-1];
  const info = batchDetail(step, row, action);
  const cross = errors.findIndex((v,i) => i > 0 && v*errors[i-1] <= 0);
  const f = (v: number) => fmt(v, 6);
  return <section className="panel kn-analysis">
    <div className="kn-row">
      <h3>04　还原第 06 课的第一轮更新</h3>
      <div className="kn-row">
        <button className="button" onClick={() => seek(included+1)}>样本 1 所在批次</button>
        {cross > 0 && <button className="button" onClick={() => seek(cross)}>首次过零</button>}
        <button className="button" onClick={() => seek(trace.steps.length)}>最后一批</button>
      </div>
    </div>
    <p>恢复九档监督和 Adam。每次更新后都用训练样本 1 重新预测 {torques[action]} N·m 的回报。
      横轴为累计更新次数，纵轴为预测减标签。橙色区间表示样本 1 实际参与训练的第 {included+1} 批，竖线表示当前记录。</p>
    <ResidualPlot errors={errors} included={included} at={at} seek={seek} />
    <Slider label="检查第几次更新" min={1} max={trace.steps.length} step={1} value={at} onChange={seek} />
    <div className="kn-costs">
      <div>本批损失 · 更新前<strong>{fmt(info.loss, 4)}</strong></div>
      <div>同批损失 · 更新后<strong>{fmt(info.nextLoss, 4)}</strong></div>
      <div>单项残差 · 更新前<strong>{f(info.error)}</strong></div>
      <div>单项残差 · 更新后<strong>{f(info.next)}</strong></div>
    </div>
    <p className="kn-callout">第 {at} 批{included+1 === at ? "包含" : "不包含"}样本 1。
      本批损失{info.nextLoss < info.loss ? "下降" : "未下降"}，该档绝对残差{Math.abs(info.next) < Math.abs(info.error) ? "减小" : "未减小"}。
      相邻批次的数据不同，应对照同批更新前后，整轮效果另看全训练集。</p>
    <h4>从输出偏置的梯度到实际改变量</h4>
    <p>这一档偏置对其他档没有直接影响。对本批同一档的残差求和，除以 {step.rows.length} × {torques.length}。
      再用 Adam 从第一批起累计的梯度一阶矩与二阶原点矩，分别校正初始值偏差。</p>
    <div className="kn-math">
      <span>样本 1 的贡献 {f(info.own)} + 其他状态的贡献 ({f(info.others)}) ≈ 批梯度 {f(info.gradient)}</span>
      <span>校正后一阶矩 {f(info.m)}　校正后二阶矩 {f(info.v)}</span>
      <b>偏置变化 = −{trace.net.options.lr} × ({f(info.m)}) ÷ (√{f(info.v)} + {adam.eps}) ≈ {f(info.delta)}</b>
    </div>
    <h4>同一预测的变化来源</h4>
    <div className="kn-math">
      <span>偏置 ({f(info.delta)}) + 输出权重 ({f(info.output)}) + 隐藏特征 ({f(info.hidden)})</span>
      <b>≈ 预测变化 {f(info.next-info.error)}</b>
    </div>
    <p className="kn-note">分解时先固定旧特征，代入新输出层，再代入新隐藏特征。交叉项计入最后一项。这是对同一次更新前后的数值分解，优化器没有按此顺序逐层训练。</p>
  </section>;
}

function Checkpoints({ trace }: { trace: Trace }) {
  const [records, setRecords] = useState(trace.checks);
  const last = records[records.length-1].epoch;
  function train() {
    const record = continueTraining(trace, last < 10 ? 10 : 50);
    setRecords([...records, record]);
  }
  return <section className="panel kn-analysis">
    <div className="kn-row"><h3>05　从训练损失返回膝关节控制</h3>
      <button className="button primary" disabled={last >= 50} onClick={train}>
        {last >= 50 ? "已完成 50 轮" : `继续训练至第 ${last < 10 ? 10 : 50} 轮`}
      </button>
    </div>
    <p>保留第一轮结束时的权重、Adam 历史和随机序列，继续用全部训练数据更新。
      每个检查点冻结参数，在同一验证集评估九档回报，再用 {cases.length} 组初态闭环回放。</p>
    <div className="kn-scroll"><table aria-label="反传训练与闭环评估">
      <thead><tr><th>轮次</th><th>更新次数</th><th>全训练集损失</th><th>验证 RMSE</th><th>动作一致率</th>
        <th>角度 RMSE / rad</th><th>停稳</th><th>越界</th></tr></thead>
      <tbody>{records.map(r => <tr key={r.epoch} data-selected={r.epoch===last}>
        <th>第 {r.epoch} 轮</th><td>{r.updates}</td><td>{fmt(r.train.loss,4)}</td>
        <td>{fmt(r.validation.rmse)}</td><td>{pct(r.validation.agreement)}</td><td>{fmt(r.control.rmse,4)}</td>
        <td>{r.control.settled*cases.length}/{cases.length}</td><td>{r.control.failed*cases.length}/{cases.length}</td>
      </tr>)}</tbody>
    </table></div>
    <p className="kn-note">一致率比较预测最高档与八步标签最高档。停稳要求回放末段连续 {fmt(knee.holdSteps*period, 2)} s 内，角度误差绝对值不超过 {knee.angleTol} rad，速度绝对值不超过 {knee.speedTol} rad/s。这里的损失仅衡量固定标签的拟合，反向传播没有对停稳率求导。</p>
  </section>;
}

function Study({ data, lr, change }: { data: Dataset; lr: number; change: (value: number) => void }) {
  const [trace] = useState(() => traceEpoch(data, lr));
  const [action, setAction] = useState(() => torqueIndex(0));
  const probe = { action, row: data.train[0], net: trace.steps[0].before };
  const { errors } = watch(trace, probe.row, action);
  const [first, end] = trace.checks;
  return <>
    <section className="panel kn-analysis">
      <div className="kn-row"><h3>第 06 课复现 · 训练样本 1</h3>
        <div className="kn-row">
          <label>观察力矩　<select value={action} onChange={e => setAction(+e.target.value)}>
            {torques.map((t,i) => <option key={t} value={i}>{t} N·m</option>)}
          </select></label>
          <label>Adam 学习率　<select value={lr} onChange={e => change(+e.target.value)}>
            {[.001, netDefaults.lr, .02].map(v => <option key={v}>{v}</option>)}
          </select></label>
        </div>
      </div>
      <div className="kn-costs">
        <div>全训练集损失 · 初始<strong>{fmt(first.train.loss,4)}</strong></div>
        <div>全训练集损失 · 第 1 轮<strong>{fmt(end.train.loss,4)}</strong></div>
        <div>单项残差 · 初始<strong>{fmt(errors[0],5)}</strong></div>
        <div>单项残差 · 第 1 轮<strong>{fmt(errors[errors.length-1],5)}</strong></div>
      </div>
      <p>固定种子 {trace.net.options.seed}，浏览器已重新训练 {trace.steps.length} 批。先从初始权重单独分析一个误差，再逐批核对完整训练。
        切换观察力矩只改变检查的列；改变 Adam 学习率将从同一初始化重训，清除后续记录。</p>
    </section>
    <LossProbe {...probe} key={action} />
    <ChainProbe {...probe} />
    <DescentProbe {...probe} />
    <BatchTrace trace={trace} action={action} />
    <Checkpoints trace={trace} />
  </>;
}

export function BackpropLab() {
  const { generated, progress } = useReference();
  const data = useMemo(() => generated && makeDataset(generated.trainer.policy()), [generated]);
  const [lr, setLr] = useState(netDefaults.lr);
  return data ? <Study key={lr} data={data} lr={lr} change={setLr} /> :
    <section className="panel kn-analysis"><p role="status">正在复现默认策略与八步标签：{progress} / {referenceEpisodes} 回合</p></section>;
}
