// 第 02 课：对照实验始终只改变一个量，开环力矩在整个记录窗口内保持不变。
import { useState } from "react";
import { acceleration, initial, knee, period, step, torques, type Frame } from "./model";
import { degrees, fmt, radians, Slider, target } from "./Controls";
import { Recorder, type Trace } from "./Recorder";

const protocols = ["保持力矩", "相反速度", "积分精度"];
const atGoal = Math.round(degrees(knee.goal));
const hold = knee.mass * knee.gravity * knee.com * Math.sin(knee.goal);
const near = torques.reduce((a, b) => Math.abs(a - hold) < Math.abs(b - hold) ? a : b);
const presets = [
  { angle: atGoal, speed: 0, torque: 0 },
  { angle: atGoal - 5, speed: 1, torque: near },
  { angle: atGoal, speed: 0, torque: 0 },
];

function sample(angle: number, speed: number, torque: number, count: number) {
  const frames: Frame[] = [];
  let state = initial(radians(angle), speed);
  for (let i = 0; i < knee.steps; i++) {
    const frame = step(state, torque, i, undefined, 0, count);
    frames.push(frame);
    if (frame.terminated) break;
    state = frame.after;
  }
  return frames;
}

function Transition({ trace, index, label }: { trace: Trace; index: number; label: string }) {
  const row = trace.frames[index];
  if (!row) return <tr><th>{label}</th><td colSpan={8}>已越界终止，不再积分。</td></tr>;
  const { before, torque, after } = row;
  const gravity = knee.mass * knee.gravity * knee.com * Math.sin(before.q);
  return <tr>
    <th>{label} · {trace.name}</th>
    <td>{fmt(before.q, 5)}</td><td>{fmt(before.dq)}</td>
    <td>{fmt(torque, 1)}</td><td>{fmt(-gravity)}</td><td>{fmt(-knee.damping * before.dq)}</td>
    <td>{fmt(acceleration(before, torque))}</td><td>{fmt(after.q, 5)}</td><td>{fmt(after.dq, 4)}</td>
  </tr>;
}

export function Dynamics() {
  const [test, setTest] = useState(0);
  const [p, set] = useState(presets[0]);
  const { angle, speed, torque } = p;
  const setup = (index: number) => { setTest(index); set(presets[index]); };
  const alt = {
    torque: test === 0 ? near : torque,
    speed: test === 1 ? -speed : speed,
    count: test === 2 ? 2 * knee.substeps : knee.substeps,
  };
  function label(u: number, v: number, count: number) {
    if (test === 0) return `${u} N·m`;
    if (test === 1) return `${fmt(v, 1)} rad/s`;
    return `${fmt(1000 * period / count, 0)} ms × ${count}`;
  }
  const a = { name: label(torque, speed, knee.substeps), frames: sample(angle, speed, torque, knee.substeps) };
  const b = { name: label(alt.torque, alt.speed, alt.count), frames: sample(angle, alt.speed, alt.torque, alt.count) };
  const controls = <>
    <div className="kn-row"><h4>对照条件</h4>
      <button className="kn-link" onClick={() => setup(test)}>恢复预设</button>
    </div>
    <div className="kn-switch">
      {protocols.map((title, i) => <button key={title} aria-pressed={test === i}
        onClick={() => setup(i)}>{title}</button>)}
    </div>
    <Slider label="初始角度" min={Math.round(degrees(knee.minQ))} max={Math.round(degrees(knee.maxQ))}
      unit="°" step={1} value={angle} onChange={angle => set({ ...p, angle })} />
    <Slider label="初始角速度" min={-3} max={3} unit="rad/s" step={0.1} value={speed}
      onChange={speed => set({ ...p, speed })} />
    <Slider label="恒定力矩" min={-knee.limit} max={knee.limit} unit="N·m"
      step={torques[1] - torques[0]} value={torque} onChange={torque => set({ ...p, torque })} />
    <p className="kn-note">{[
      `B 固定为 ${near} N·m，其余初态相同。对比零力矩释放与近似抵消重力时的角度变化。`,
      "B 的初速度与 A 反向。两组的初始位置和动作相同，单独使用角度无法区分这两个状态。",
      `B 将物理步长减半，每次决策仍覆盖 ${period * 1000} ms。两条曲线接近时，可查看下方角度差。`,
    ][test]}</p>
  </>;
  return <Recorder key={test} title="固定膝轴 · 开环响应" a={a} b={b} controls={controls}>
    {cursor => {
      const i = Math.max(cursor - 1, 0);
      const aq = a.frames[i]?.after.q, bq = b.frames[i]?.after.q;
      return <section className="panel kn-analysis">
        <div className="kn-row">
          <h3>第 {i + 1} 步 · 力矩平衡与状态转移</h3>
          <span>{fmt(period * i, 2)} → {fmt(period * (i + 1), 2)} s</span>
        </div>
        <p>轴向合力矩由电机、重力和阻尼三项相加得到。除以转动惯量 {knee.inertia} kg·m²，
          即得步初角加速度。每个物理步都重新计算重力与阻尼。</p>
        <div className="kn-scroll"><table>
          <thead><tr><th>轨迹</th><th>初角 q</th><th>初速度</th><th>电机力矩</th><th>重力矩</th>
            <th>阻尼力矩</th><th>初加速度</th><th>末角 q′</th><th>末速度</th></tr></thead>
          <tbody><Transition label="A" trace={a} index={i} /><Transition label="B" trace={b} index={i} /></tbody>
        </table></div>
        <p className="kn-note">表中单位依次为 rad、rad/s、N·m 和 rad/s²。
          {aq !== undefined && bq !== undefined && <> 本步末角度差 A − B = <b>{fmt(aq - bq, 6)} rad</b>。</>}</p>
        <p className="kn-callout">在 {target} 静止保持需要 {knee.mass} × {knee.gravity} × {knee.com} × sin({target})
          {" "} = {fmt(hold)} N·m。最近的档位为 {near} N·m，仍有 {fmt(near - hold)} N·m 净力矩。
          这一偏差来自力矩分辨率，第 04 课将用相同的档位训练反馈策略。</p>
      </section>;
    }}
  </Recorder>;
}
