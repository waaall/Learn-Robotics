// 第 10–12 课闭环评估：只复制 Actor 参数，回放与统计使用同一批观测。
import { Fragment, useMemo, useState, type ReactNode } from "react";
import type { PolicyRecord } from "./policyEvaluation";
import { fmt, HoldCriterion, pct } from "./Controls";
import { actor, torqueOf } from "./gaussian";
import { pulse } from "./model";
import { assessmentNoise, assessmentSeed, frozenPolicy, policyTrials } from "./policyEvaluation";
import { Tail } from "./PolicyTail";
import { Recorder, type Trace } from "./Recorder";
import { cases, continuous } from "./training";

type ReplaySet = (PolicyRecord & {name:string})[];

export function JointReplay({history,goal,pause,section="06",pair=[2,1],children}:{
  history:ReplaySet[]; section?:string; pair?:[number,number];
  goal:number; pause:()=>void;
  children?: (a: Trace, b: Trace) => ReactNode;
}) {
  // 续训时保留评估条件。默认跟随最新轮次，手动选中的历史检查点保持固定。
  const [selected,choose] = useState(-1);
  const at = selected < 0 ? history.length-1 : selected;
  const [disturbed,disturb] = useState(false), [sampled,sample] = useState(false);
  const [left,setLeft] = useState(pair[0]), [right,setRight] = useState(pair[1]), [start,select] = useState(0);
  const records = history[at];
  const rows = useMemo(()=>{
    if (goal) return null;
    const trials = records.map(r=>({name:r.name,steps:r.steps,
      ...policyTrials(i=>sampled?frozenPolicy(r.params,assessmentNoise(i)):r.policy,disturbed)}));
    return [...trials,{name:"连续 PD",steps:0,...policyTrials(()=>continuous,disturbed)}];
  },[records,sampled,disturbed,goal]);
  const latest = history.at(-1)![0].rounds;
  if (!rows) return <div className="kn-row panel kn-analysis">
    <p>正在训练（{latest} / {goal} 轮）。暂停后可按原评估条件回放。</p>
    <button className="button" onClick={pause}>暂停并查看回放</button>
  </div>;
  const trace = (i:number)=>({name:rows[i].name,frames:rows[i].runs[start]});
  const a = trace(left), b = trace(right);
  const selection = [at,disturbed,sampled,left,right,start].join("-");
  return <>
    <section className="panel kn-analysis">
      <div className="kn-row"><h3>{section}　冻结 Actor，检查末段控制</h3>
        <label>对照检查点　<select aria-label="对照检查点" value={selected} onChange={e=>choose(+e.target.value)}>
          <option value={-1}>跟随最新 · 第 {latest} 轮</option>
          {history.map((h,i)=><option value={i} key={i}>第 {h[0].rounds} 轮</option>)}</select></label>
      </div>
      <div className="kn-row">
        <label><input type="checkbox" checked={sampled} onChange={e=>sample(e.target.checked)}/> 按策略采样</label>
        <label><input type="checkbox" checked={disturbed} onChange={e=>disturb(e.target.checked)}/>
          第 {pulse.start+1} 步起施加 {pulse.torque} N·m 外力矩，持续 {pulse.steps} 步</label>
      </div>
      <div className="kn-scroll"><table aria-label={records.length===3?"三种策略冻结评估":"五种策略冻结评估"}>
        <thead><tr><th>方案</th><th>训练步数</th><th>平均回报</th><th>角度 RMSE / rad</th><th>近限比例</th><th>停稳</th><th>越界</th></tr></thead>
        <tbody>{rows.map((r,i)=><tr key={r.name} data-selected={i===left}>
          <th>{r.name}</th><td>{r.steps}</td><td>{fmt(r.meanReturn,4)}</td><td>{fmt(r.rmse,4)}</td>
          <td>{pct(r.near)}</td><td>{r.settled}/{cases.length}</td><td>{r.failed}/{cases.length}</td>
        </tr>)}</tbody>
      </table></div>
      <p>默认关闭探索，策略输出力矩中位数。打开采样时每个起点仅回放一次，各组共用标准噪声（种子 {assessmentSeed} 加初态下标）。
        连续 PD 独立计算力矩。近限表示绝对力矩达到上限的 95%。</p>
      <HoldCriterion/>
    </section>
    <Recorder title="同一初态的双轨迹回放" a={a} b={b} secondary="torque"
      key={selection}
      controls={<>
        <label>评估初态　<select aria-label="评估初态" value={start} onChange={e=>select(+e.target.value)}>
          {cases.map((s,i)=><option key={i} value={i}>{s.q} rad · {s.dq} rad/s</option>)}</select></label>
        {[left,right].map((v,i)=><label key={i}>策略 {i?"B":"A"}　<select aria-label={i?"策略 B":"策略 A"} value={v}
          onChange={e=>(i?setRight:setLeft)(+e.target.value)}>
          {rows.map((r,j)=><option key={j} value={j}>{r.name}</option>)}</select></label>)}
        <Tail name="A" frames={a.frames}/><Tail name="B" frames={b.frames}/>
      </>}>
      {cursor=>{
        const f = a.frames[Math.max(0,cursor-1)];
        if (!f) return null;
        // 固定角度和上一力矩，给速度施加同一微扰，比较控制律对速度的局部响应。
        const s = f.before, delta = 0.1;
        return <div className="kn-math">
          <b>固定 A 第 {f.step} 步动作前状态 · 速度增加 {delta} rad/s</b>
          <span>q = {fmt(s.q,4)} rad，角速度 {fmt(s.dq,4)} rad/s，上一力矩 {fmt(s.prev,4)} N·m</span>
          {records.map(r=>{
            const base = torqueOf(actor(r.params,s).mu);
            const changed = torqueOf(actor(r.params,{...s,dq:s.dq+delta}).mu);
            return <span key={r.name}>{r.name}　{fmt(base,4)} → {fmt(changed,4)} N·m，变化 {fmt(changed-base,4)} N·m</span>;
          })}
          <span>此处始终关闭探索，只试算当前力矩。局部响应不能代替整段停稳检验。</span>
        </div>;
      }}
    </Recorder>
    {children && <Fragment key={"review-" + selection}>{children(a,b)}</Fragment>}
  </>;
}
