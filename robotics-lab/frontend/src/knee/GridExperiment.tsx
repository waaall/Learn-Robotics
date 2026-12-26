// 各方案独立重新采样，按转移数停止。取消或切换课时后不再推进生成器。
import { useEffect, useState } from "react";
import { capacity, grids, size } from "./bins";
import { fmt, HoldCriterion, pct } from "./Controls";
import { retrain, type Comparison } from "./coverage";
import { cases, defaults } from "./training";

const budgets = [100_000, 500_000];
const availableSeeds = Array.from({ length: 3 }, (_, i) => defaults.seed + i);

export function GridExperiment() {
  const [budget, setBudget] = useState(budgets[0]);
  const [multiple, setMultiple] = useState(false);
  const [running, setRunning] = useState(false);
  const [results, setResults] = useState<Comparison[]>([]);
  const [progress, setProgress] = useState("");
  const seeds = multiple ? availableSeeds : [defaults.seed];
  const complete = results.length === grids.length * seeds.length;
  function reset() { setProgress(""); setResults([]); }

  useEffect(() => {
    if (!running) return;
    const run = retrain(budget, multiple ? availableSeeds : [defaults.seed]);
    let timer: ReturnType<typeof setTimeout>;
    const tick = () => {
      const part = run.next();
      if (part.done) { setProgress("已完成"); setRunning(false); return; }
      const { grid, seed, updates, result } = part.value;
      if (result) setResults(old => [...old, result]);
      setProgress(`种子 ${seed} · ${grid.label} · ${updates} / ${budget} 步`);
      timer = setTimeout(tick, 0);
    };
    timer = setTimeout(tick, 0);
    return () => clearTimeout(timer);
  }, [running, budget, multiple]);

  return <section className="panel kn-analysis">
    <div className="kn-row">
      <h3>固定采样预算 · 四种分箱独立重训</h3>
      <div className="kn-row">
        <label>每组预算　<select disabled={running} value={budget} onChange={e => {
          setBudget(+e.target.value); reset();
        }}>{budgets.map(n => <option value={n} key={n}>{n / 10000} 万步</option>)}</select></label>
        <label><input type="checkbox" checked={multiple} disabled={running}
          onChange={e => { setMultiple(e.target.checked); reset(); }} /> 三个训练种子</label>
        <button className="button primary" onClick={() => {
          if (running) { setRunning(false); setProgress("已停止，仅保留完成的组"); }
          else { reset(); setRunning(true); }
        }}>{running ? "停止重训" : "从零对照训练"}</button>
      </div>
    </div>
    <p>每组使用第 04 课默认奖励、α = {defaults.alpha}、ε = {defaults.epsilon}、γ = {defaults.gamma}。
      与上方回放独立。相同种子和转移数下，各策略会产生不同轨迹。训练结束后，分别在 {cases.length} 组无扰动初态上冻结评估。</p>
    <div role="status" className="kn-note">{progress || "待训练 · 表容量包含上一力矩和当前动作，覆盖率统计实际训练访问。"}</div>
    <div className="kn-scroll"><table aria-label="分箱训练结果">
      <thead><tr><th>分箱方案</th><th>种子</th><th>角度 × 速度</th><th>总容量</th>
        <th>访问组合</th><th>训练覆盖率</th><th>平均 RMSE / rad</th><th>停稳率</th><th>越界率</th></tr></thead>
      <tbody>{seeds.map(seed => grids.map(g => {
        const r = results.find(item => item.grid === g && item.seed === seed);
        return <tr key={g.label + seed}>
          <th>{g.label}</th><td>{seed}</td><td>{size(g.angle)} × {size(g.speed)}</td><td>{capacity(g)}</td>
          <td>{r?.seen ?? "—"}</td><td>{r ? pct(r.ratio) : "—"}</td>
          <td>{r ? fmt(r.rmse, 4) : "—"}</td><td>{r ? pct(r.settled) : "—"}</td>
          <td>{r ? pct(r.failed) : "—"}</td>
        </tr>;
      }))}</tbody>
    </table></div>
    {complete && <p className="kn-callout">{seeds.map(seed => {
      const rows = results.filter(row => row.seed === seed);
      const high = rows.reduce((best, row) => row.ratio > best.ratio ? row : best);
      const best = Math.max(...rows.map(row => row.settled));
      return <span key={seed}>种子 {seed}：覆盖率最高的是{high.grid.label}，停稳率为 {pct(high.settled)}；
        {best === 0 ? "所有方案均未停稳。" :
          `最高停稳率为 ${pct(best)}（${rows.filter(row => row.settled === best).map(row => row.grid.label).join("、")}）。`} </span>;
    })}</p>}
    <HoldCriterion />
    <p className="kn-note">覆盖率只统计至少访问一次的组合。均方根误差取各轨迹误差的平均值；提前越界的轨迹只统计到终止步。固定初态用于课堂比较，不能推断新目标下的表现。</p>
  </section>;
}
