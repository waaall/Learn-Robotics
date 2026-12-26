// 双轨迹记录器：示意图、曲线和逐步计算统一使用决策步编号，时间零点为动作前。
import { useEffect, useState, type ReactNode } from "react";
import { KneeFigure } from "./KneeFigure";
import { degrees, fmt, target } from "./Controls";
import { knee, period, type Frame } from "./model";

export type Trace = { name: string; frames: Frame[] };
type Signal = "angle" | "speed" | "torque";
const names = { angle: "角度 / °", speed: "角速度 / rad·s⁻¹", torque: "力矩 / N·m" };

function samples(frames: Frame[], signal: Signal) {
  if (signal === "torque") return [frames[0].torque, ...frames.map(f => f.torque)];
  const read = signal === "angle" ? (s: Frame["before"]) => degrees(s.q) : (s: Frame["before"]) => s.dq;
  return [read(frames[0].before), ...frames.map(f => read(f.after))];
}

// 对照轨迹在越界处停止，不补零、不延长终止时刻的状态。
function Plot({ signal, traces, cursor, end, seek }: {
  signal: Signal; traces: Trace[]; cursor: number; end: number; seek: (step: number) => void;
}) {
  const series = traces.map(t => samples(t.frames, signal));
  const ref = signal === "angle" ? degrees(knee.goal) : 0;
  const high = Math.max(...series.flat(), ref), low = Math.min(...series.flat(), ref);
  const mid = (high + low) / 2;
  const half = Math.max((high - low) * 0.55, signal === "speed" ? 0.1 : 1);
  const x = (i: number) => 53 + (i / end) * 383;
  const y = (v: number) => 51 - (v - mid) * 41 / half;
  const precision = signal === "angle" ? 1 : 2;
  return (
    <div className="kn-plot">
      <div className="kn-row">
        <b>{names[signal]}</b>
        {series.map((s, i) => <span key={i} className={i ? "kn-b" : "kn-a"}>
          {i ? "B" : "A"}　{s[cursor] === undefined ? "—" : fmt(s[cursor], precision)}
        </span>)}
      </div>
      <svg viewBox="0 0 446 116" role="img" aria-label={names[signal] + "随时间的变化"}
        onClick={event => {
          const box = event.currentTarget.getBoundingClientRect();
          const at = (event.clientX - box.left) * 446 / box.width;
          seek(Math.max(0, Math.min(end, Math.round((at - x(0)) * end / (x(end) - x(0))))));
        }}>
        {[mid + half, mid, mid - half].map((v, i) => <g key={i}>
          <path d={`M53 ${y(v)}H436`} stroke="#dae5ea" />
          <text x="45" y={y(v) + 4} textAnchor="end">{fmt(v, precision)}</text>
        </g>)}
        {[0, 0.25, 0.5, 0.75, 1].map(p => <g key={p}>
          <path d={`M${x(end * p)} 10V92`} stroke="#e3ebef" />
          <text x={x(end * p)} y="111" textAnchor={p === 1 ? "end" : "middle"}>
            {fmt(end * p * period, 2)}{p === 1 && " s"}
          </text>
        </g>)}
        <path d={`M53 ${y(ref)}H436`} stroke="#71879a" strokeDasharray="4 4" />
        {series.map((values, i) => {
          // 力矩在每一决策区间内保持常值，角度和速度以相邻采样点连线。
          const path = values.map((v, n) => {
            if (!n) return `M53 ${y(v)}`;
            return signal === "torque" ? `V${y(v)}H${x(n)}` : `L${x(n)} ${y(v)}`;
          }).join("");
          return <path key={i} className={i ? "kn-b" : "kn-a"} d={path} fill="none"
            stroke="currentColor" strokeWidth={i ? 2 : 2.4} strokeDasharray={i ? "6 3" : undefined} />;
        })}
        <path d={`M${x(cursor)} 5V95`} stroke="#506980" />
        {series.map((s, i) => s[cursor] !== undefined &&
          <circle key={i} className={i ? "kn-b" : "kn-a"} cx={x(cursor)} cy={y(s[cursor])}
            r="4" fill="currentColor" stroke="white" strokeWidth="1.4" />)}
      </svg>
    </div>
  );
}

function pose(frames: Frame[], cursor: number) {
  return cursor === 0 ? frames[0].before : frames[cursor - 1]?.after;
}

type Props = {
  title: string; a: Trace; b: Trace; controls: ReactNode;
  children: (step: number, seek: (step: number) => void) => ReactNode;
  resetKey?: number; secondary?: Exclude<Signal, "angle">;
};

export function Recorder({ title, a, b, controls, children, resetKey, secondary = "speed" }: Props) {
  const end = Math.max(a.frames.length, b.frames.length);
  const [at, setAt] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(0.5);
  const [signal, setSignal] = useState(secondary);
  const cursor = Math.min(at, end);
  const seek = (n: number) => { setPlaying(false); setAt(n); };
  useEffect(() => { setPlaying(false); setAt(0); }, [resetKey]);
  const finished = cursor >= end;
  useEffect(() => {
    if (finished) {
      setPlaying(false);
      setAt(end);
      return;
    }
    if (!playing) return;
    const timer = setInterval(() => setAt(n => Math.min(end, n + 1)), period * 1000 / speed);
    return () => clearInterval(timer);
  }, [playing, speed, end, finished]);
  const live = playing && !finished;
  const current = pose(a.frames, cursor);
  const { q, dq } = current ?? a.frames.at(-1)!.after;
  const torque = current ? a.frames[Math.max(0, cursor - 1)].torque : 0;
  const chart = { cursor, end, seek, traces: [a, b] };
  return <>
    <div className="panel kn-panel">
      <div className="kn-head">
        <h3>{title}</h3>
        <div className="kn-row">
          <b className="kn-a">A　{a.name}</b>
          <b className="kn-b">B　{b.name}</b>
          <span>目标 {target}</span>
        </div>
      </div>
      <div className="kn-stage">
        <div className="kn-replay">
          <div className="kn-instruments">
            <div className="kn-figure">
              <KneeFigure q={q} dq={dq} torque={torque} goal={knee.goal} compareQ={pose(b.frames, cursor)?.q} />
              <p className="kn-telemetry">
                {current ? <>A · {cursor === 0 ? "首步" : "本步"}力矩 <b>{fmt(torque, 2)} N·m</b></> : "A 已终止 · 末态"}
                {[a, b].map((trace, i) => cursor >= trace.frames.length && trace.frames.at(-1)!.terminated &&
                  <strong key={i}> {i ? "B" : "A"} 越界</strong>)}
              </p>
            </div>
            <div className="kn-plots">
              <Plot signal="angle" {...chart} />
              <div className="kn-select-plot">
                <Plot signal={signal} {...chart} />
                <button className="kn-link" onClick={() => setSignal(signal === "speed" ? "torque" : "speed")}>
                  切换至{signal === "speed" ? "力矩" : "角速度"}曲线
                </button>
              </div>
            </div>
          </div>
          <div className="kn-player">
            <button className="button primary" onClick={() => {
              if (finished) setAt(0);
              setPlaying(!live);
            }}>{live ? "暂停" : finished ? "重播" : "播放"}</button>
            <button className="button" onClick={() => seek(0)}>回到初态</button>
            <input type="range" aria-label="轨迹时间步" min={0} max={end} value={cursor} onChange={e => seek(+e.target.value)} />
            <output>{fmt(cursor * period, 2)} s</output>
            <button className="button" aria-label="前一决策步" disabled={!cursor} onClick={() => seek(cursor - 1)}>−1 步</button>
            <button className="button" aria-label="后一决策步" disabled={finished} onClick={() => seek(cursor + 1)}>+1 步</button>
            <select aria-label="播放速度" value={speed} onChange={e => setSpeed(+e.target.value)}>
              {[0.25, 0.5, 1].map(rate => <option key={rate} value={rate}>{rate}×</option>)}
            </select>
          </div>
        </div>
        <aside className="kn-rack" aria-label="实验参数">{controls}</aside>
      </div>
    </div>
    {children(cursor, seek)}
  </>;
}
