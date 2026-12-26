// 第 05 课：第 04 课的评估轨迹只读；独立进入时在浏览器按原配置复现案例。
import { useEffect, useMemo, useState } from "react";
import { coarse, grids, original, offset } from "./bins";
import { address, BinMap, Legend } from "./BinMap";
import { fmt } from "./Controls";
import { cellOf, contrast, exampleCase, project, replay, type Source } from "./coverage";
import { knee, metrics, torques, weights, type Frame } from "./model";
import { cases, defaults, Trainer } from "./training";
import { GridExperiment } from "./GridExperiment";
import "./coverage.css";

function Samples({ source, records }: { source: Source; records: Frame[][] }) {
  const [index, setIndex] = useState(() => exampleCase(records));
  const [cursor, setCursor] = useState<number | null>(null);
  const [grid, setGrid] = useState(coarse);
  const sequence = records[index];
  const pair = contrast(sequence);
  const focal = cursor === null ? pair[0] ?? sequence.at(-1)! : sequence[cursor];
  const partner = pair.includes(focal) ? pair.find(f => f !== focal) : undefined;
  const prev = focal.before.prev;
  const all = useMemo(() => records.flat(), [records]);
  const [fixed, changed] = useMemo(() =>
    [project(all, original, prev), project(all, grid, prev)], [all, prev, grid]);
  const row = source.trainer.values(focal.before);
  const visits = source.trainer.visits(focal.before);
  const firstAction = cellOf(focal, original) * torques.length;
  const settled = records.filter(record => metrics(record).settled).length;
  const merged = partner && offset(partner.before, grid) === offset(focal.before, grid);
  const stepChoices = [focal, ...(partner ? [partner] : [])];

  return <>
    <section className="panel kn-panel">
      <div className="kn-head">
        <h3>同一批回放 · 两种状态表示</h3>
        <div className="kn-switch">
          {grids.filter(g => g !== original).map(g => <button key={g.label} aria-pressed={grid === g}
            onClick={() => setGrid(g)}>{g.label}</button>)}
        </div>
      </div>
      <div className="bin-stage">
        <div className="bin-maps">
          <div className="bin-pair">
            {[fixed, changed].map(data => <BinMap key={`${data.grid.label}/${index}/${focal.step}`}
              data={data} focus={focal} partner={partner} />)}
          </div>
          <div className="kn-row">
            <Legend />
            <span>上一力矩 {prev} N·m · {fixed.samples} / {all.length} 条转移</span>
          </div>
          <p className="kn-note">两图均使用全部 {records.length} 组初态的冻结回放，按所选步的上一力矩筛选。横纵轴为箱号，
            间距不代表实际角度或速度差。点击格子或聚焦图后使用方向键，检查范围和动作分布。</p>
        </div>
        <aside className="kn-rack">
          <div className="kn-row"><h4>样本定位</h4><b>停稳 {settled}/{records.length}</b></div>
          <select aria-label="回放初态" value={index} onChange={e => { setIndex(+e.target.value); setCursor(null); }}>
            {cases.map((s, i) => {
              const m = metrics(records[i]);
              return <option value={i} key={i}>{s.q} rad · {s.dq} rad/s · {m.failed ? "越界" : m.settled ? "停稳" : "未停稳"}</option>;
            })}
          </select>
          <label className="kn-slider">
            <span>决策步</span><strong>{focal.step} / {sequence.length}</strong>
            <input type="range" aria-label="回放决策步" min={1} max={sequence.length}
              value={focal.step} onChange={e => setCursor(+e.target.value - 1)} />
          </label>
          {!!pair.length && <div className="kn-row">
            {pair.map(f => <button key={f.step} className="button" aria-pressed={f === focal}
              onClick={() => setCursor(f.step - 1)}>定位第 {f.step} 步</button>)}
          </div>}
          {stepChoices.map((f, i) => <div className="bin-sample" key={f.step}>
            <b>{i ? "紫框" : "橙框"} · 第 {f.step} 步 → {f.torque} N·m</b>
            <p>角差 {fmt(f.before.q - knee.goal, 4)} rad<br />角速度 {fmt(f.before.dq, 4)} rad/s</p>
            <small>原箱 {address(f, original)} → 新箱 {address(f, grid)}</small>
          </div>)}
          <p className="kn-note">{partner ? (merged ?
            "两条记录在新表中共用一行，橙框与紫框重合。若只按这一行确定动作，将无法区分两次输入。"
            : "两条记录映射至不同行，可分别估计各档力矩的价值。实际表现须通过重训验证。") :
            "当前只标记所选步。优先对照末段中上一力矩相同、速度方向相反且输出力矩不同的记录。"}</p>
        </aside>
      </div>
    </section>
    <section className="panel kn-analysis">
      <h3>第 {focal.step} 步 · 原策略的动作估值与访问次数</h3>
      <p>第 04 课按动作前的角度偏差、角速度与上一力矩定位状态。本表固定这一行，高亮本次回放实际执行的动作。</p>
      <div className="kn-scroll"><table aria-label="原策略的训练与回放计数">
        <thead><tr><th>力矩 / N·m</th>{torques.map(t => <th key={t}>{t}</th>)}</tr></thead>
        <tbody>{[
          { name: "训练访问次数", values: visits },
          { name: "冻结 Q 值", values: row.map(v => fmt(v, 4)) },
          { name: "本批回放次数", values: torques.map((_, i) => fixed.actions[firstAction + i]) },
        ].map(line => <tr key={line.name}><th>{line.name}</th>{line.values.map((v, i) =>
          <td key={i} data-selected={torques[i] === focal.torque}>{v}</td>)}</tr>)}</tbody>
      </table></div>
      <p className="kn-callout">训练时有随机探索，冻结评估时只从最大估值中选择。回放空格不能证明训练中从未访问。
        上方切片只固定上一动作；统计覆盖率时，还要分别计入当前的 {torques.length} 个候选动作。
        {merged && "本例原表已经区分两个速度方向，粗分箱造成的信息损失无法解释原表中的振荡。"}</p>
    </section>
  </>;
}

const checkpoints = [5000, 10000];
export function Coverage({ source }: { source: Source | null }) {
  const [count, setCount] = useState(source ? 0 : checkpoints[1]);
  const [generated, setGenerated] = useState<Source | null>(null);
  const [progress, setProgress] = useState(0);
  useEffect(() => {
    if (!count) return;
    const trainer = new Trainer();
    let timer: ReturnType<typeof setTimeout>;
    const run = () => {
      trainer.train(Math.min(500, count - trainer.episodes));
      setProgress(trainer.episodes);
      if (trainer.episodes === count) setGenerated({ trainer, options: defaults, w: weights, disturbance: false });
      else timer = setTimeout(run, 0);
    };
    timer = setTimeout(run, 0);
    return () => clearTimeout(timer);
  }, [count]);
  const active = count ? generated : source;
  const records = useMemo(() => active && replay(active), [active]);
  function choose(next: number) {
    if (next === count) return;
    setGenerated(null);
    setProgress(0);
    setCount(next);
  }
  return <>
    <section className="panel kn-head bin-source">
      <div>
        <h3>第 04 课 · 冻结策略回放</h3>
        {active ? <p>种子 {active.options.seed} · {active.trainer.episodes} 回合 · {active.trainer.updates} 次更新 ·
          {active.disturbance ? "外力扰动" : "无扰动"} · α {active.options.alpha} · ε {active.options.epsilon} · γ {active.options.gamma}</p>
          : <p role="status">正在从零复现第 04 课：{progress} / {count} 回合</p>}
      </div>
      <div className="kn-switch">
        {source && <button aria-pressed={!count} onClick={() => choose(0)}>上一课记录</button>}
        {checkpoints.map(n => <button key={n} aria-pressed={count === n} onClick={() => choose(n)}>默认 {n} 回合</button>)}
      </div>
    </section>
    {active && records && <Samples key={count} source={active} records={records} />}
    <GridExperiment />
  </>;
}
