// 将单项半平方损失、逐层反传和独立的梯度下降试算连接到同一个动作前观测。
import { useState } from "react";
import { fmt, Slider } from "./Controls";
import { descent, inspectUnit, type Scope } from "./backprop";
import { torques } from "./model";
import { parameterIndex, type ValueNet } from "./valueNet";
import type { Sample } from "./valueSamples";

type Props = { net: ValueNet; row: Sample; action: number };
const fixed = (v: number) => fmt(v, 6);

// 横轴表示有符号残差。切线只用于说明当前位置的斜率，不是优化器的实际轨迹。
function LossCurve({ error, shift }: { error: number; shift: number }) {
  const r = error + shift;
  const span = Math.max(1.5, Math.abs(error) + 1.05);
  const x = (v: number) => 195 + v / span * 166;
  const y = (loss: number) => 159 - 260 * loss / span ** 2;
  const tangent = (v: number) => 0.5 * r * r + r * (v - r);
  const distance = span * .14;
  return <svg className="grad-curve" viewBox="0 0 390 198" role="img" aria-label="半平方损失与当前残差处的切线">
    <path d="M29 159H361 M195 15V159" stroke="#afbfcc" />
    <text x="202" y="19">损失</text>
    <text x="361" y="193" textAnchor="end">残差</text>
    {[-span, 0, span].map(v => <text key={v} x={x(v)} y="176" textAnchor="middle">{fmt(v, 2)}</text>)}
    <path d="M29 29Q195 289 361 29" stroke="var(--a)" strokeWidth="2.5" fill="none" />
    <path d={`M${x(r)} 159V${y(r*r/2)}`} stroke="#8098a8" strokeDasharray="3 3" />
    <path d={`M${x(r-distance)} ${y(tangent(r-distance))}L${x(r+distance)} ${y(tangent(r+distance))}`}
      stroke="var(--b)" strokeWidth="2.5" />
    <circle cx={x(error)} cy={y(error*error/2)} r="6" fill="white" stroke="var(--a)" strokeWidth="2" />
    <circle cx={x(r)} cy={y(r*r/2)} r="4" fill="var(--b)" />
  </svg>;
}

export function LossProbe({ net, row, action }: Props) {
  const [shift, setShift] = useState(0);
  const prediction = net.forward(row.state).scores[action];
  const target = row.target[action];
  const error = prediction - target;
  const r = error + shift;
  return <section className="panel kn-analysis">
    <h3>01　从预测偏差到损失的斜率</h3>
    <div className="grad-pair">
      <LossCurve error={error} shift={shift} />
      <div className="grad-controls">
        <p>固定第 0 轮的权重，只在图上平移 {torques[action]} N·m 的预测。青色空心点是原预测对应的位置，橙色线段是试算点的切线。</p>
        <Slider label="预测改变量" min={-1} max={1} step={0.01} value={shift} onChange={setShift} />
        <div className="kn-row">
          <button className="button" onClick={() => setShift(0)}>恢复原预测</button>
          <span className="kn-b">{r > 0 ? "局部降低预测可减小损失" : r < 0 ? "局部提高预测可减小损失" : "损失达到最小值"}</span>
        </div>
        <div className="kn-math">
          <span>残差 e = {fmt(prediction+shift, 5)} − ({fmt(target, 5)}) ≈ {fmt(r, 5)}</span>
          <span>单项损失 ½e² = {fixed(0.5*r*r)}　<b>斜率 e = {fixed(r)}</b></span>
        </div>
      </div>
    </div>
    <p className="kn-note">目标取自第 06 课的八步分支仿真。预测与残差都以折扣回报计，力矩只标记动作。图上试算不改变下方的反传起点。</p>
  </section>;
}

export function ChainProbe({ net, row, action }: Props) {
  const activations = net.forward(row.state).h;
  const [unit, setUnit] = useState(() => Math.max(0, activations.findIndex(v => v > 0)));
  const [feature, setFeature] = useState(1);
  const [eps, setEps] = useState(1e-5);
  const p = inspectUnit(net, row, action, unit, feature, eps);
  const gate = Number(p.z > 0);
  const names = ["角度偏差", "角速度", "上一力矩"];
  return <section className="panel kn-analysis">
    <div className="kn-row">
      <h3>02　沿一条连接反向计算</h3>
      <div className="kn-row">
        <label>隐藏单元　<select value={unit} onChange={e => setUnit(+e.target.value)}>
          {Array.from(activations, (v, i) => <option key={i} value={i}>{i+1} · {v > 0 ? "激活" : "未激活"}</option>)}
        </select></label>
        <label>输入特征　<select value={feature} onChange={e => setFeature(+e.target.value)}>
          {names.map((name, i) => <option key={i} value={i}>{name}</option>)}
        </select></label>
      </div>
    </div>
    <p>起点是第 0 轮的原预测。前向依次计算输入、加权和、激活值和预测，反向从残差开始。选中单元只贡献估值中的一项，计算残差时使用整层的输出。</p>
    <div className="grad-chain">
      {[
        ["缩放输入 x", p.x, "输入权重 ∂ℓ/∂w", p.dw],
        ["加权和 z", p.z, "隐藏偏置 ∂ℓ/∂b", p.db],
        ["激活值 h", p.h, "输出权重 ∂ℓ/∂v", p.dv],
        ["残差 e", p.error, "输出偏置 ∂ℓ/∂c", p.dc],
      ].map(([title, value, label, grad]) => <div key={title}>
        <span>{title}</span><b>{fixed(+value)}</b>
        <span>{label}</span><b className="kn-a">{fixed(+grad)}</b>
      </div>)}
    </div>
    <div className="kn-math">
      <span>输出权重：e × h = ({fixed(p.error)}) × {fixed(p.h)} ≈ {fixed(p.dv)}</span>
      <span>隐藏偏置：e × 输出权重 v × ReLU 斜率 = ({fixed(p.error)}) × ({fixed(p.v)}) × {gate} ≈ {fixed(p.db)}</span>
      <b>{names[feature]}权重：隐藏偏置梯度 × x = ({fixed(p.db)}) × ({fixed(p.x)}) ≈ {fixed(p.dw)}</b>
    </div>
    <p>{gate ? "该单元处于激活区，ReLU 的局部斜率为 1。比较输入权重梯度和残差的符号，输出权重与输入特征也会影响传回的方向。" :
      "该单元本次没有激活，输入权重、隐藏偏置和对应的输出连接梯度均为零。输出偏置仍有直接梯度。其他样本可能激活这个单元。"}</p>
    <div className="kn-row"><h4>中心差分核验 · 只扰动这一个输入权重</h4>
      <label>扰动量 ε　<select value={eps} onChange={e => setEps(+e.target.value)}>
        {[1e-5, 1e-2, 1].map(v => <option key={v}>{v}</option>)}
      </select></label>
    </div>
    <div className="kn-math">
      <span>损失差 ÷ 2ε = ({fmt(p.plus, 10)} − {fmt(p.minus, 10)}) ÷ {2*eps} ≈ {fmt(p.numeric, 8)}</span>
      <b>反传值 {fmt(p.dw, 8)}　绝对差 {Math.abs(p.numeric-p.dw).toExponential(2)}</b>
    </div>
    <p className="kn-note">{p.kink ? "扰动区间触及 ReLU 折点，差分可能跨越两个斜率区间。减小 ε 再比较。" :
      "差分只用两次前向计算。与反传一致支持当前参数的局部导数计算，无法验证标签、奖励或控制效果。"}</p>
  </section>;
}

const scopes: Record<Scope, string> = { bias: "仅输出偏置", output: "输出层", all: "两层一起" };
export function DescentProbe({ net, row, action }: Props) {
  const [scope, setScope] = useState<Scope>("bias");
  const [rate, setRate] = useState(.1);
  const [count, setCount] = useState(1);
  const { errors, values, stopped } = descent(net, row, action, rate, scope, count);
  const first = values[0], last = values[values.length-1];
  const factor = net.forward(row.state).h.reduce((s,v) => s + v*v, 1);
  const gain = scope === "bias" ? 1 : factor;
  const bias = net.params[parameterIndex(net, action, 0).c];
  const comparison = [
    { label: "更新前", scores: first }, { label: "更新后", scores: last },
    { label: "预测变化", scores: last.map((q,i) => q-first[i]) },
  ];
  return <section className="panel kn-analysis">
    <div className="kn-row"><h3>03　只拟合一个动作 · 普通梯度下降</h3>
      <div className="kn-row">
        <label>更新范围　<select value={scope} onChange={e => setScope(e.target.value as Scope)}>
          {Object.entries(scopes).map(([k, name]) => <option key={k} value={k}>{name}</option>)}
        </select></label>
        <label>试算学习率　<select value={rate} onChange={e => setRate(+e.target.value)}>
          {[.05, .1, .5, 1, 1.5, 2, 2.1].map(v => <option key={v}>{v}</option>)}
        </select></label>
      </div>
    </div>
    <p>每次从同一组初始权重重新计算，只用训练样本 1 的 {torques[action]} N·m 标签。保留其余八档作为对照。先固定学习率 0.5，比较仅改偏置与更新输出层，再试 0.1。</p>
    <Slider label="重复更新次数" value={count} min={1} max={5} step={1} onChange={setCount} />
    <div className="kn-math">
      <span>第一步 · 新参数 = 原参数 − 学习率 × 梯度</span>
      <span>所选档偏置：{fixed(bias)} − {rate} × ({fixed(errors[0])}) ≈ {fixed(bias-rate*errors[0])}</span>
      <span>残差序列　{errors.map(v => fmt(v, 5)).join(" → ")}</span>
      <b>单项损失　{fixed(.5*errors[0]**2)} → {fixed(.5*errors[errors.length-1]**2)}</b>
      {stopped && <span>估值超过试算显示范围，已在最后一个有效步骤停止。</span>}
    </div>
    <div className="kn-scroll"><table aria-label="单项训练前后的各档预测">
      <thead><tr><th>力矩 / N·m</th>{torques.map(t => <th key={t}>{t}</th>)}</tr></thead>
      <tbody>{comparison.map(({label, scores}) =>
        <tr key={label}><th>{label}</th>{Array.from(scores, (v,i) =>
          <td key={i} data-selected={action === i}>{fmt(v, 5)}</td>)}</tr>)}</tbody>
    </table></div>
    <p className="kn-callout">{scope === "all" ?
      "只有选中档的输出行有直接梯度，隐藏层特征却由九档共用。未选动作的输出权重不变，估值仍可能改变。此时不能套用固定特征的步长条件。" :
      <>每步残差乘以 1 − 学习率 × {fmt(gain, 4)}，当前乘数为 {fmt(1-rate*gain, 4)}。
        {scope === "bias" ? "只改偏置时，估值的变化量与偏置相同。" : "同步更新输出权重时，系数增至 1 加隐藏向量的平方和。"}
        乘数为负时残差交替变号，绝对值大于 1 时非零误差逐步放大。</>}</p>
  </section>;
}
