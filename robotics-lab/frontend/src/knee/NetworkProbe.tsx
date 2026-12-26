// 前向计算逐层读数。切换回放样本、移动角度或检查隐藏单元均不更新参数。
import { useState } from "react";
import { angleBins, bin, interval, speedBins } from "./bins";
import { fmt, Slider } from "./Controls";
import { knee, torques, type Frame, type Policy, type State } from "./model";
import { best, type ValueNet } from "./valueNet";
import { branch, sampling, targets, type Sample } from "./valueSamples";

const colors = ["#3f4291", "#6d57b2", "#2665b6", "#4490ad", "#647985", "#128067", "#a67812", "#c35021", "#a43155"];
const span = 0.12;

// 用同一组速度和上一力矩扫描角度，分别绘制连续估值和离散动作。折线之间不插值力矩。
function Sweep({ net, state, mismatch, policy }: { net: ValueNet; state: State; mismatch: boolean; policy: Policy }) {
  const count = 160;
  const slice = Array.from({ length: count + 1 }, (_, i) =>
    ({ ...state, q: knee.goal + (2 * i / count - 1) * span }));
  const points = slice.map(s => net.forward(s, mismatch));
  // 每个采样点均视作独立的首步，沿用冻结原表的并列判定规则。
  const table = slice.map(s => torques.indexOf(policy(s, 0)));
  const values = points.flatMap(p => Array.from(p.scores));
  const lo = Math.min(...values), hi = Math.max(...values);
  const x = (i: number) => 62 + 620 * i / count;
  const y = (v: number) => 15 + 127 * (hi - v) / (hi - lo || 1);
  const u = (a: number) => 209 - 30 * torques[a] / knee.limit;
  const cursor = x((state.q - knee.goal + span) * count / (2 * span));
  const current = net.forward(state, mismatch);
  const angle = bin(state.q - knee.goal, angleBins);
  return <>
    <p className="kn-note">原表角度箱 {angle}：{interval(angle, angleBins)} rad，速度箱 {bin(state.dq, speedBins)}。
      <b className="kn-a"> 实线 · 网络 {torques[current.action]} N·m</b>　
      <b className="kn-b">虚线 · 原表 {policy(state, 0)} N·m</b></p>
    <div className="nn-sweep"><svg role="img" aria-label="九档估值与贪心力矩随角度偏差的变化" viewBox="0 0 702 273">
    {[hi, (hi + lo) / 2, lo].map((v, i) => <g key={i}>
      <path d={`M62 ${y(v)}H682`} stroke="#dbe6ed" />
      <text x="54" y={y(v)+4} textAnchor="end">{fmt(v, 2)}</text>
    </g>)}
    {[-1, -.5, 0, .5, 1].map(v => <g key={v}>
      <path d={`M${x((v+1)*count/2)} 15V241`} stroke="#dbe6ed" />
      <text x={x((v+1)*count/2)} y="262" textAnchor="middle">{fmt(v * span, 2)}</text>
    </g>)}
    {torques.map((torque, a) => <polyline key={a} fill="none" stroke={colors[a]}
      opacity={a === current.action ? 1 : 0.68} strokeWidth={a === current.action ? 3 : 1.5}
      points={points.map((p, i) => `${x(i)},${y(p.scores[a])}`).join(" ")}>
      <title>{torque} N·m</title>
    </polyline>)}
    <text x="54" y="166" textAnchor="end">N·m</text>
    {[0, (torques.length-1)/2, torques.length-1].map(a => <g key={a}>
      <text x="54" y={u(a)+4} textAnchor="end">{torques[a]}</text>
      <path d={`M62 ${u(a)}H682`} stroke="#dbe6ed" />
    </g>)}
    <path fill="none" stroke="var(--a)" strokeWidth="3"
      d={points.map((p,i) => i ? `H${x(i)}V${u(p.action)}` : `M62 ${u(p.action)}`).join("")} />
    <path fill="none" stroke="var(--b)" strokeWidth="2" strokeDasharray="5 3"
      d={table.map((a,i) => i ? `H${x(i)}V${u(a)}` : `M62 ${u(a)}`).join("")} />
    <path d={`M${cursor} 8V245`} stroke="#1e4152" strokeDasharray="4 3" />
    <circle cx={cursor} cy={y(current.scores[current.action])} r="4" fill={colors[current.action]} />
  </svg></div></>;
}

type Props = { net: ValueNet; policy: Policy; frames: Frame[]; sample: Sample; mismatch: boolean };
export function NetworkProbe({ net, policy, frames, sample, mismatch }: Props) {
  const [state, setState] = useState(frames[0].before);
  const [unit, setUnit] = useState(0);
  const [column, setColumn] = useState(-1);
  const { x, h, scores, action } = net.forward(state, mismatch);
  const { weights, bias } = net.unit(unit);
  const terms = x.map((value, i) => weights[i] * value);
  const z = terms.reduce((sum, value) => sum + value, bias);
  const target = state === sample.state ? sample.target : targets(state, policy);
  const a = column < 0 ? action : column;
  const output = net.output(a, h);
  const rest = output.terms.reduce((sum, v, i) => i === unit ? sum : sum + v, 0);
  const steps = branch(state, torques[a], policy);
  const rank = (v: ArrayLike<number>) => torques.map((_, i) => i).sort((a, b) => v[b] - v[a]);
  const second = rank(scores)[1], top = best(target);
  const magnitude = Math.max(1e-9, ...h);
  const selected = frames.find(f => f.before === state);
  return <section className="panel kn-analysis nn-probe">
    <div className="kn-row"><h3>01　从动作前观测到九档估值</h3>
      <div className="kn-switch">{frames.map(f => <button key={f.step} aria-pressed={selected === f}
        onClick={() => setState(f.before)}>第 {f.step} 步</button>)}
        <button aria-pressed={state === sample.state} onClick={() => setState(sample.state)}>训练样本 1</button></div>
    </div>
    <p>第 05 课默认零位回放：{frames.map(f => `第 ${f.step} 步角速度 ${fmt(f.before.dq)} rad/s，原表选 ${f.torque} N·m`).join("；")}。
      粗分箱合并了两步。切换样本，比较速度输入和同一隐藏单元的输出。</p>
    <div className="nn-forward">
      <div className="nn-input">
        <h4>输入 · 物理量与缩放</h4>
        {["角度偏差", "角速度", "上一力矩"].map((name, i) => <div key={name}>
          <span>{name} / {["rad", "rad/s", "N·m"][i]}</span>
          <strong>{fmt([state.q-knee.goal, state.dq, state.prev][i], 4)} ÷ {[knee.angleScale, mismatch ? 1 : knee.speedScale, knee.limit][i]} ≈ {fmt(x[i], 4)}</strong>
        </div>)}
      </div>
      <div>
        <h4>隐藏层 · ReLU　<small>{h.filter(v => v > 0).length} / {h.length} 激活</small></h4>
        <div className="nn-units">{Array.from(h, (v, i) => <button key={i} aria-pressed={unit === i}
          title={`单元 ${i+1}：${fmt(v, 5)}`} onClick={() => setUnit(i)}
          style={{ backgroundColor: `rgba(17, 119, 114, ${v / magnitude})`, color: v / magnitude > .65 ? "white" : "#193749" }}>{i+1}</button>)}</div>
        <p className="kn-note">颜色按本次最大激活值缩放。选择编号查看计算。</p>
      </div>
      <div>
        <h4>输出 · 最高两档</h4>
        {[action, second].map(i => <div className="nn-pick" key={i}>
          <b style={{color: colors[i]}}>{torques[i]} N·m</b><span>{fmt(scores[i], 4)}</span>
        </div>)}
        <p className="kn-note">估值差 {fmt(scores[action] - scores[second], 5)}<br/>
          {sampling.horizon} 步回报最高档 {torques[top]} N·m<br/>原表选 {selected?.torque ?? policy(state, 0)} N·m</p>
      </div>
    </div>
    <div className="kn-math">
      <span>单元 {unit+1}　权重 [{Array.from(weights, v => fmt(v, 4)).join(", ")}]　偏置 {fmt(bias, 4)}</span>
      <span>逐项相乘后求和：{terms.map(t => `(${fmt(t, 4)})`).join(" + ")} + ({fmt(bias, 4)}) ≈ {fmt(z, 4)}　<b>ReLU → {fmt(h[unit], 4)}</b></span>
    </div>
    <div className="kn-scroll"><table aria-label="各档估值与仿真回报">
      <thead><tr><th>力矩 / N·m</th>{torques.map((t, i) => <th key={t} style={{color: colors[i]}}>{t}</th>)}</tr></thead>
      <tbody>{[{ label: "网络估值", values: scores }, { label: `${sampling.horizon} 步回报`, values: target }].map(row =>
        <tr key={row.label}><th>{row.label}</th>{Array.from(row.values, (v, i) =>
          <td key={i} data-selected={best(row.values) === i}>{fmt(v, 4)}</td>)}</tr>)}</tbody>
    </table></div>
    <p className="kn-note">每行标出最大值。仿真从同一状态分别试九个首步动作，随后按原表执行至多 {sampling.horizon-1} 步。两条回放样本仅供检查，训练另行采样。</p>
    <details className="nn-details"><summary>逐项核算 · 输出权重、折扣回报与预测误差</summary>
      <label>首步力矩　<select value={column} onChange={e => setColumn(+e.target.value)}>
        <option value={-1}>跟随最高估值</option>
        {torques.map((t, i) => <option key={i} value={i}>{t} N·m</option>)}
      </select></label>
      <p>当前检查 {torques[a]} N·m。切换到训练样本 1，固定首步力矩再训练一轮，比较更新前后的估值与同一标签。</p>
      <div className="kn-math">
        <span>单元 {unit+1} 对该档的贡献：激活值 {fmt(h[unit], 4)} × 输出权重 ({fmt(output.weights[unit], 4)}) ≈ {fmt(output.terms[unit], 4)}</span>
        <span>网络估值：该项 ({fmt(output.terms[unit], 4)}) + 其余项 ({fmt(rest, 4)}) + 偏置 ({fmt(output.bias, 4)}) ≈ {fmt(scores[a], 4)}</span>
      </div>
      <div className="kn-scroll"><table aria-label="分支仿真的逐步回报">
        <thead><tr><th>决策步</th><th>力矩 / N·m</th><th>即时奖励</th><th>折扣系数</th><th>累计折扣回报</th></tr></thead>
        <tbody>{steps.map((s, i) => <tr key={i}><th>{i+1}</th><td>{s.torque}</td><td>{fmt(s.reward, 5)}</td>
          <td>{fmt(s.discount, 5)}</td><td>{fmt(s.total, 5)}</td></tr>)}</tbody>
      </table></div>
      <p>未缩放残差：预测 {fmt(scores[a], 5)} − 标签 ({fmt(target[a], 5)}) ≈ {fmt(scores[a] - target[a], 5)}。</p>
    </details>
    <details className="nn-details"><summary>角度扫描 · 连续估值与力矩跳档</summary>
      <p>固定角速度和上一力矩，先在同一角度箱内移动，再跨过分箱阈值。上图九条估值曲线的颜色对应表头，下图比较两种策略的力矩。竖线标注当前偏差。</p>
      <Sweep net={net} state={state} mismatch={mismatch} policy={policy} />
      <Slider label="角度偏差" value={state.q - knee.goal} min={-span} max={span} step={0.0001} unit="rad"
        onChange={v => setState({ ...state, q: knee.goal + v })} />
      <Slider label="角速度" value={state.dq} min={-1} max={1} step={0.001} unit="rad/s"
        onChange={dq => setState({ ...state, dq })} />
    </details>
  </section>;
}
