// 以末段的每个采样点解释整组停稳率。越界后的缺失记录不补成正常值。
import { fmt } from "./Controls";
import { knee, period, withinLimits, type Frame } from "./model";
import { cases } from "./training";

const steps = Array.from({ length: knee.holdSteps }, (_, i) => knee.steps - knee.holdSteps + i + 1);
const labels = {
  pass: "合格", angle: "角度超差", speed: "角速度超差",
  both: "两项超差", fail: "越界", missing: "无记录",
};
const symbols = { pass: "·", angle: "角", speed: "速", both: "双", fail: "×", missing: "—" };

function status(f?: Frame) {
  if (!f) return "missing";
  if (f.terminated) return "fail";
  const valid = withinLimits(f.after);
  if (!valid.angle) return valid.speed ? "angle" : "both";
  return valid.speed ? "pass" : "speed";
}

export function SettleMap({ records, selected, cursor, inspect }: {
  records: Frame[][]; selected: number; cursor: number;
  inspect: (index: number, step: number) => void;
}) {
  const frames = records[selected];
  const row = frames[cursor - 1];
  const failed = frames.at(-1)!.terminated;
  const tail = frames.slice(steps[0] - 1);
  return <section className="panel kn-analysis">
    <div className="kn-row">
      <h3>末段诊断 · 当前 Q 表</h3>
      <span>第 {steps[0]}–{knee.steps} 步 · 每格 {period * 1000} ms</span>
    </div>
    <p>每行对应一组初态。点击任一采样点可同步切换上方的初态和时间轴。
      角：位置误差超限；速：角速度超限；双：两项均超限；圆点：两项均合格。</p>
    <div className="kn-scroll"><table className="kn-map" aria-label="末段各步停稳判定">
      <thead><tr><th>初角、初速度</th>{steps.map(n => <th key={n}>{n}</th>)}<th>结果</th></tr></thead>
      <tbody>{records.map((trace, i) => {
        const initial = cases[i];
        const final = trace.at(-1)!;
        return <tr key={i} data-selected={selected === i}>
          <th>{initial.q} rad，{initial.dq} rad/s</th>
          {steps.map(n => {
            const kind = status(trace[n - 1]);
            return <td key={n}>
              <button className="kn-point" data-kind={kind} disabled={kind === "missing"}
                aria-label={`初态 ${i + 1}，第 ${n} 步，${labels[kind]}`}
                aria-pressed={selected === i && cursor === n}
                onClick={() => inspect(i, n)}>{symbols[kind]}</button>
            </td>;
          })}
          <td>{final.terminated ? <button className="kn-link" onClick={() => inspect(i, final.step)}>越界 · {final.step} 步</button>
            : steps.every(n => status(trace[n - 1]) === "pass") ? "停稳" : "未停稳"}</td>
        </tr>;
      })}</tbody>
    </table></div>
    <p className="kn-note">当前初态 {selected + 1}：
      {failed ? `第 ${frames.length} 步越界，后续记录缺失。` : <>
        末段角度超差 {tail.filter(f => !withinLimits(f.after).angle).length} 步，
        角速度超差 {tail.filter(f => !withinLimits(f.after).speed).length} 步，
        力矩换档 {tail.filter(f => f.torque !== f.before.prev).length} 次。</>}
    </p>
    {row && <p className="kn-callout">第 {cursor} 步（{fmt(cursor * period, 2)} s）：
      力矩 {row.before.prev} → {row.torque} N·m，动作后角度误差 {fmt(knee.goal - row.after.q, 4)} rad，
      角速度 {fmt(row.after.dq, 4)} rad/s。按停稳容差判定：<b>{labels[status(row)]}</b>。</p>}
  </section>;
}
