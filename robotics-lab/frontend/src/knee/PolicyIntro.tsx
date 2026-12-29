// 第 09 课开场：复现上一课的默认训练，只替换一次制动力矩，再用冻结网络闭环续行。
import { useEffect, useState } from "react";
import { fmt, Slider } from "./Controls";
import { Dqn, dqnDefaults } from "./dqn";
import { knee, metrics, period, rollout, step, torques, withinLimits, type Frame, type Policy } from "./model";
import { PolicyDistribution } from "./PolicyDistribution";
import { PolicyUnit, Prediction } from "./PolicyGuide";
import "./policyIntro.css";

const referenceSteps = 50_000;
const first = knee.steps - knee.holdSteps;
// 取相邻两档正力矩，直方图也检查同一个区间。
const [low, high] = torques.filter(v => v > 0);
const middle = (low + high) / 2;
const choices = [low, middle, high];
type Replay = { policy: Policy; tail: Frame[] };
type Point = { x: number; speed: number };

// 两幅图共用角速度范围与合格带。横坐标分别为制动力矩和决策步。
function SpeedPlot({ title, ticks, range, points, focus, reference }: {
  title: string; ticks: number[]; range: number; points: Point[]; focus: Point; reference?: Point[];
}) {
  const x = (v: number) => 52 + 298 * (v - ticks[0]) / (ticks[ticks.length - 1] - ticks[0]);
  const y = (v: number) => 69 - 56 * v / range;
  const path = (rows: Point[]) => rows.map(p => `${x(p.x)},${y(p.speed)}`).join(" ");
  return <div>
    <h4>{title}</h4>
    <svg viewBox="0 0 378 157" role="img" aria-label={title}>
      <rect x="52" y={y(knee.speedTol)} width="298" height={y(-knee.speedTol)-y(knee.speedTol)} fill="#d7efeb" />
      {[-range, 0, range].map(v => <g key={v}>
        <path d={`M52 ${y(v)}H350`} stroke={v ? "var(--line)" : "var(--muted)"} strokeDasharray={v ? undefined : "3 3"} />
        <text x="44" y={y(v)+4} textAnchor="end">{v ? fmt(v,2) : 0}</text>
      </g>)}
      {ticks.map(v => <text key={v} x={x(v)} y="146" textAnchor="middle">{v}</text>)}
      {reference && <polyline points={path(reference)} stroke="var(--b)" strokeWidth="2.5" strokeDasharray="5 4" fill="none" />}
      <polyline points={path(points)} stroke="var(--a)" strokeWidth="2" fill="none" />
      {points.map((p,i) => <circle key={i} cx={x(p.x)} cy={y(p.speed)} r="2.5" fill="var(--a)" />)}
      <circle cx={x(focus.x)} cy={y(focus.speed)} r="5.5" fill="var(--a)" stroke="white" strokeWidth="1.5" />
    </svg>
  </div>;
}

function Braking({ policy, tail }: Replay) {
  const original = tail[0];
  const [torque, choose] = useState(original.torque);
  // 只在末段首步代入所选力矩。后续状态已经改变，需重新推理，不能照抄原动作序列。
  const changed = rollout((s,i) => i === first ? torque : policy(s,i)).slice(first);
  const result = metrics(changed);
  const state = changed[0].after;
  const peak = Math.max(...changed.map(f => Math.abs(f.after.dq)));
  const speeds = (frames: Frame[]) => frames.map(f => ({ x: f.step, speed: f.after.dq }));
  const lo = Math.min(low, Math.floor(torque)), hi = Math.max(high, Math.ceil(torque));
  const options = [...new Set([lo,...choices,hi])].map(v => ({ x: v, speed: step(original.before, v, first).after.dq }));
  const range = Math.ceil(20 * Math.max(knee.speedTol, peak, ...tail.map(f => Math.abs(f.after.dq)),
    ...options.map(p => Math.abs(p.speed)))) / 20;
  return <>
    <p>第 08 课默认 DQN（种子 {dqnDefaults.seed}，训练 {referenceSteps} 步），零位静止起步，无扰动。
      第 {original.step} 步前，角度偏差 {fmt(original.before.q-knee.goal,5)} rad，角速度 {fmt(original.before.dq,5)} rad/s，
      原策略选 {original.torque} N·m。只替换这一步，随后恢复原策略。实验 05 独立训练连续策略。</p>
    <div className="pi-controls">
      <Slider label="替换力矩" value={torque} min={-knee.limit} max={knee.limit} step={0.01} unit="N·m" onChange={choose} />
      <div className="kn-switch">{choices.map(v =>
        <button key={v} aria-pressed={v === torque} onClick={() => choose(v)}>{v} N·m</button>)}</div>
    </div>
    <Prediction key={torque} prompt={`替换为 ${fmt(torque,2)} N·m 后，末段能否连续停稳？`}
      options={["连续停稳", "未连续停稳"]} correct={result.settled ? 0 : 1}
      result={<>本步末角速度 {fmt(state.dq,5)} rad/s，末段绝对角速度峰值 {fmt(peak,5)} rad/s。逐步核对最后 {knee.holdSteps} 步的角差和速度。</>} />
    <div className="pi-pair">
      <SpeedPlot title={`${period*1000} ms 后的角速度 · 横轴为力矩 / N·m`}
        range={range} ticks={[lo, (lo+hi)/2, hi]} points={options} focus={{ x:torque, speed:state.dq }} />
      <SpeedPlot title="末段角速度 · 横轴为决策步" range={range}
        ticks={[original.step, original.step+Math.floor(tail.length/2), knee.steps]}
        points={speeds(changed)} reference={speeds(tail)} focus={{ x:original.step, speed:state.dq }} />
    </div>
    <p className="kn-note">纵轴为角速度（rad/s），浅色带为 ±{knee.speedTol} rad/s。两图大圆点标出同一步。
      末段图的<span className="kn-a">实线为替换后回放</span>，<span className="kn-b">虚线为原轨迹</span>。两者相同时曲线重合。</p>
    <p className="kn-callout">替换为 {fmt(torque,2)} N·m 后，第 {original.step} 步末角速度
      <b> {fmt(state.dq,5)} rad/s（{withinLimits(state).speed ? "合格" : "超速"}）</b>。
      末段绝对角速度峰值 {fmt(peak,5)} rad/s，{result.failed ? "关节越界" : result.settled ? "连续停稳" : "未连续停稳"}。
      停稳要求最后 {knee.holdSteps} 步的角度偏差均在 ±{knee.angleTol} rad 内，且每步速度都合格。</p>
  </>;
}

function DqnCase() {
  const [record, setRecord] = useState<Replay>();
  const [progress, setProgress] = useState(0);
  useEffect(() => {
    // 分段复现，不占用下方策略梯度训练的样本、网络或随机序列。
    const trainer = new Dqn();
    const advance = () => {
      trainer.train(Math.min(750, referenceSteps - trainer.steps));
      setProgress(trainer.steps);
      if (trainer.steps < referenceSteps) timer = setTimeout(advance,0);
      else {
        const policy = trainer.online.policy();
        setRecord({ policy, tail: rollout(policy).slice(first) });
      }
    };
    let timer = setTimeout(advance,0);
    return () => clearTimeout(timer);
  }, []);
  return <section className="panel kn-analysis">
    <h3>01　两档力矩之间的制动</h3>
    {!record ? <p role="status">正在复现第 08 课默认 DQN（{progress} / {referenceSteps} 步）。可先进入高斯采样实验。</p>
      : record.tail.length < knee.holdSteps ? <p>本次复现提前越界，无法比较完整末段。后续实验可独立进行。</p>
      : <Braking {...record} />}
  </section>;
}

export function PolicyIntro() {
  return <>
    <PolicyUnit id="brake"><DqnCase /></PolicyUnit>
    <PolicyUnit id="density"><PolicyDistribution low={low} high={high} /></PolicyUnit>
  </>;
}
