// 第 09 课：同一检查点的确定性控制、带探索采样与连续 PD 使用相同初态和计分。
import { useMemo, useState } from "react";
import { fmt, HoldCriterion, pct } from "./Controls";
import { actor, torqueOf } from "./gaussian";
import { Tail } from "./PolicyTail";
import { knee, metrics, pulse } from "./model";
import { assessmentNoise, assessmentSeed, frozenPolicy, policyTrials, type PolicyRecord } from "./policyEvaluation";
import { Recorder } from "./Recorder";
import { cases, continuous, defaults } from "./training";
import { Jump, Prediction } from "./PolicyGuide";
import "./policyAssessment.css";

const signals = [
  { title: "平均折扣回报", value: (r: PolicyRecord) => r.result.meanReturn },
  { title: "角度 RMSE / rad", value: (r: PolicyRecord) => r.result.rmse },
  { title: "停稳率 / %", value: (r: PolicyRecord) => 100*r.result.settled, percent: true },
  { title: "初态平均 σ", value: (r: PolicyRecord) => r.startSigma },
];

function History({ records, selected, choose }: {
  records: PolicyRecord[]; selected: PolicyRecord; choose: (i: number) => void;
}) {
  if (records.length < 2) return <p>第 0 轮保存采集首批前的初始参数。训练后可查看各检查点的曲线。</p>;
  // 四条曲线共用真实环境步横轴。越界提前终止时，每轮的实际采样量可能不同。
  const max = records[records.length-1].steps;
  const x = (r: PolicyRecord) => 100*r.steps/max;
  return <>
    <div className="pa-history">
      {signals.map(({ title, value, percent }) => {
        const data = records.map(value);
        const hi = percent ? 100 : Math.max(...data);
        const lo = percent ? 0 : Math.min(...data);
        const y = (v: number) => hi === lo ? 30 : 54 - 48*(v-lo)/(hi-lo);
        const format = (v: number) => fmt(v, percent ? 1 : 4);
        return <div key={title}>
          <div className="pa-reading">{title}<strong>{format(value(selected))}</strong></div>
          <div className="pa-ticks"><span>{format(hi)}</span><span>{format(lo)}</span></div>
          <svg viewBox="0 0 100 60" preserveAspectRatio="none" role="img"
            aria-label={`${title}随训练步数的变化，第 ${selected.rounds} 轮为 ${format(value(selected))}`}
            onClick={e => {
              const rect = e.currentTarget.getBoundingClientRect();
              const at = (e.clientX-rect.left)*max/rect.width;
              const distance = (i: number) => Math.abs(records[i].steps-at);
              choose(records.reduce((best,_,i) => distance(i)<distance(best) ? i : best, 0));
            }}>
            <path d="M0 6H100M0 54H100" stroke="var(--line)" />
            <polyline points={records.map((r,i) => x(r)+","+y(data[i])).join(" ")}
              fill="none" strokeWidth="2" stroke="var(--a)" />
            <path d={`M${x(selected)} 0V60`} stroke="var(--b)" strokeWidth="2" />
          </svg>
        </div>;
      })}
      <div><div className="pa-axis"><span>0</span><span>累计训练步数</span><span>{max}</span></div></div>
    </div>
    <p className="kn-note">曲线固定为无扰动。前三项使用确定性动作，末项只在 {cases.length} 个固定起点取压缩前的标准差，再求平均。
      点击曲线或切换检查点可读取橙线位置的数值，不改变续训起点。</p>
  </>;
}

function label(r: PolicyRecord) {
  const c = r.config;
  return `第 ${r.rounds} 轮 · ${r.steps} 步 · 种子 ${c.seed} · 学习率 ${c.lr} · 初始 σ ${c.sigma} · ${c.baseline?"组内基线":"无基线"}`;
}

type Selection = {
  records: PolicyRecord[]; at: number; choose: (index: number) => void;
  current: PolicyRecord; saved?: PolicyRecord;
};

function Checkpoint({ records, at, choose, current, saved, replay }: Selection & { replay?: boolean }) {
  const title = replay ? "回放检查点" : "评估检查点";
  return <>
    <div className="kn-row">
      <label>{title}　<select aria-label={title} value={at} onChange={e=>choose(+e.target.value)}>
        <option value={-1}>跟随最新 · 第 {records.at(-1)!.rounds} 轮</option>
        {records.map((r,i)=><option key={r.rounds} value={i}>第 {r.rounds} 轮 · {r.steps} 步</option>)}
      </select></label>
      <b>当前：{label(current)}</b>
    </div>
    {saved && <p className="kn-note">已保留：{label(saved)}。重置训练后可继续对照，离开本课后清除。</p>}
  </>;
}

export function PolicyHistory(props: Selection & { busy: boolean; save: () => void }) {
  const { records, current, choose, busy, save } = props;
  const { meanReturn, rmse, settled } = current.result;
  const tenth = records.find(r=>r.rounds===10), later = records.find(r=>r.rounds===25);
  // 只保留确定性评估指标。用于逐步回放的完整策略由父组件单独保存一份。
  const [summaries, setSummaries] = useState<Map<string, PolicyRecord["result"]>>(new Map());
  function retain() {
    save();
    setSummaries(old => new Map(old).set(label(current), current.result));
  }
  return <section className="panel kn-analysis">
    <h4>无扰动确定性评估</h4>
    <Checkpoint {...props} />
    <History records={records} selected={current} choose={choose} />
    {tenth && later && <Prediction key={label(later)}
      prompt="第 10 轮和第 25 轮相比，哪一轮在固定初态下的停稳率更高？"
      options={["第 10 轮", "第 25 轮", "相同"]}
      correct={tenth.result.settled > later.result.settled ? 0 : tenth.result.settled < later.result.settled ? 1 : 2}
      result={<>第 10 轮平均回报 {fmt(tenth.result.meanReturn)}，停稳率 {pct(tenth.result.settled)}。
        第 25 轮平均回报 {fmt(later.result.meanReturn)}，停稳率 {pct(later.result.settled)}。
        保留第 10 轮策略，选择第 25 轮，在实验 06 逐项核对末段角差与速度。</>} />}
    <div className="kn-row">
      <span>平均回报 {fmt(meanReturn)} · 角度 RMSE {fmt(rmse,4)} rad · 停稳 {Math.round(settled*cases.length)}/{cases.length}</span>
      <button className="button" disabled={busy} onClick={retain}>保留所选策略作对照</button>
      <Jump to="replay">回放第 {current.rounds} 轮 →</Jump>
    </div>
    {summaries.size > 0 && <>
      <p className="kn-note">重置后保留以下无扰动评估摘要。实验 06 可回放最近一次保留的策略。</p>
      <div className="kn-scroll"><table aria-label="连续策略评估摘要">
        <thead><tr><th>检查点与训练设置</th><th>平均回报</th><th>角度 RMSE / rad</th><th>停稳</th><th>越界</th></tr></thead>
        <tbody>{[...summaries].map(([name,r])=><tr key={name}>
          <th>{name}</th><td>{fmt(r.meanReturn)}</td><td>{fmt(r.rmse,4)}</td>
          <td>{pct(r.settled)}</td><td>{pct(r.failed)}</td>
        </tr>)}</tbody>
      </table></div>
    </>}
  </section>;
}

export function PolicyAssessment(props: Selection & { reference: string; compare: (id: string) => void }) {
  const { records, current, saved, reference, compare } = props;
  const [disturbed, disturb] = useState(false);
  const [start, select] = useState(0);
  const initial = records[0];
  const noise = useMemo(() => cases.map((_,i) => assessmentNoise(i)), []);
  const rows = useMemo(() => [
    { id: "current", name: `第 ${current.rounds} 轮 · 确定性`, ...policyTrials(() => current.policy, disturbed) },
    { id: "sampled", name: "同权重采样", ...policyTrials(i => frozenPolicy(current.params, noise[i]), disturbed) },
    { id: "initial", name: "第 0 轮 · 初始化", ...policyTrials(() => initial.policy, disturbed) },
    { id: "pd", name: "连续 PD", ...policyTrials(() => continuous, disturbed) },
    ...(saved ? [{ id: "saved", name: "保留的策略", ...policyTrials(() => saved.policy, disturbed) }] : []),
  ], [current, initial, noise, saved, disturbed]);
  const other = rows.find(r => r.id===reference) ?? rows[1];
  const [a,b] = [rows[0],other].map(row => ({ name:row.name, frames:row.runs[start] }));
  const settledA = metrics(a.frames).settled, settledB = metrics(b.frames).settled;
  const selection = [current.rounds,start,reference,disturbed,saved?.rounds].join("-");
  return <>
    <section className="panel kn-analysis">
      <div className="kn-row">
        <h3>06　冻结策略与独立评估</h3>
        <Jump to="train">查看训练曲线与保留策略 →</Jump>
      </div>
      <Checkpoint {...props} replay />
      <div className="kn-row">
        <h4>{cases.length} 组固定初态 · {disturbed?"有扰动":"无扰动"}</h4>
        <label><input type="checkbox" checked={disturbed} onChange={e=>disturb(e.target.checked)} />
          评估时施加 {pulse.torque} N·m 外力矩 · 第 {pulse.start+1} 步起持续 {pulse.steps} 步</label>
      </div>
      <div className="kn-scroll"><table aria-label="策略冻结评估">
        <thead><tr><th>策略</th><th>平均回报</th><th>角度 RMSE / rad</th><th>近限比例</th><th>停稳</th><th>越界</th></tr></thead>
        <tbody>{rows.map((r,i)=><tr key={r.id} data-selected={i===0}>
          <th>{r.name}</th><td>{fmt(r.meanReturn)}</td><td>{fmt(r.rmse,4)}</td><td>{pct(r.near)}</td>
          <td>{r.settled}/{cases.length}</td><td>{r.failed}/{cases.length}</td>
        </tr>)}</tbody>
      </table></div>
      <p>确定性控制输出 {knee.limit} tanh(μ) N·m。高斯样本落在 μ 两侧的概率各为一半，tanh 单调递增，因此这是力矩的中位数。
        同权重采样输出 {knee.limit} tanh(μ + σz) N·m。
        每个初态仅演示一条随机轨迹，种子为 {assessmentSeed} 加从零开始的初态编号。切换检查点或扰动时使用相同噪声。
        初始化和保留策略均关闭探索。</p>
      <p className="kn-note">统一按第 03 课原始奖励和 γ = {defaults.gamma} 计分。各轨迹先按实际长度计算 RMSE 和力矩绝对值达到上限 95% 的步数占比，再跨初态平均。
        越界会缩短轨迹，需单独检查。</p>
      <HoldCriterion />
    </section>
    <Recorder title="闭环回放与连续力矩" a={a} b={b} secondary="torque"
      key={selection}
      controls={<>
        <label>评估初态　<select aria-label="评估初态" value={start} onChange={e=>select(+e.target.value)}>
          {cases.map((s,i)=><option key={i} value={i}>{s.q} rad · {s.dq} rad/s</option>)}
        </select></label>
        <label>对照策略　<select aria-label="对照策略" value={reference} onChange={e=>compare(e.target.value)}>
          {rows.slice(1).map(r=><option key={r.id} value={r.id}>{r.name}</option>)}
        </select></label>
        <Tail frames={a.frames} name="A" />
        <Tail frames={b.frames} name="B" />
      </>}>
      {cursor => {
        // 在 B 的同一动作前状态计算两种输出，排除轨迹已经分离的影响。
        const index = Math.max(0, cursor-1);
        const frame = b.frames[index];
        if (reference!=="sampled" || !frame) return null;
        const { mu, sigma } = actor(current.params, frame.before);
        const z = noise[start][index];
        return <div className="kn-math">
          <b>第 {frame.step} 步 · 固定 B 的动作前状态</b>
          <span>μ = {fmt(mu,4)}　σ = {fmt(sigma,4)}　z = {fmt(z,4)}　μ + σz ≈ {fmt(mu+sigma*z,4)}</span>
          <span>B 实际采样 {fmt(frame.torque,4)} N·m；若在此状态关闭探索，力矩为 {fmt(torqueOf(mu),4)} N·m。
            两条轨迹从第二步起的状态可能不同。</span>
        </div>;
      }}
    </Recorder>
    <Prediction key={"review-"+selection} prompt="当前初态下，哪些轨迹满足连续停稳要求？"
      options={["均未停稳","仅 A","仅 B","两条均停稳"]}
      correct={Number(settledA)+2*Number(settledB)}
      result={<>当前初态下 A {settledA?"停稳":"未停稳"}，B {settledB?"停稳":"未停稳"}。对照回放中的末段角差和速度峰值，表格统计全部 {cases.length} 组初态。</>} />
  </>;
}
