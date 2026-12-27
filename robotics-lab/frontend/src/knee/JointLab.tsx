// 三种策略评分并行对照。只有首批轨迹相同，后续各自用更新后的策略采集。
import { useState } from "react";
import { TimeSeries } from "../timeseries";
import { adam } from "./adam";
import { checkpoint, comparison, methods, names, referenceStep, type JointTrainer } from "./actorCritic";
import { fmt, Slider } from "./Controls";
import { criticDefaults, label, valueIndex } from "./critic";
import { JointReplay } from "./JointReplay";
import { inputCount, policyDefaults } from "./policyGradient";
import { inspectSample, inspectUpdate } from "./policyProbe";
import { useRounds } from "./useRounds";

function UpdateTrace({ runs }: { runs: JointTrainer[] }) {
  const [first,lock] = useState(true), [chosen,pick] = useState(1);
  const [index,select] = useState(0), [step,seek] = useState(referenceStep);
  const updates = runs.map(r=>(first?r.first:r.last)!);
  const {policy,value} = updates[chosen];
  const path = policy.trajectories[0][0];
  const t = Math.min(step,path.length)-1;
  const row = path[t];
  const trace = inspectSample(policy,row,index,1e-5,policyDefaults.lr);
  const change = inspectUpdate(policy,row,index);
  const mode = methods[chosen];
  const {gamma} = policyDefaults;
  const y = value && label(row,value.before,gamma);
  const target = y && mode!=="reinforce" ? y[mode] : 0;
  const bias = valueIndex(0).bias;
  const e = y && y.value-target;
  const terms = ["偏置","角差","速度","上一力矩"];
  return <>
    <div className="kn-row">
      <h4>第 {policy.round} 轮 · 第 1 组轨迹 1</h4>
      <div className="kn-switch ac-switch">
        <button aria-pressed={first} onClick={()=>lock(true)}>首轮更新</button>
        <button aria-pressed={!first} onClick={()=>lock(false)}>最近更新</button>
      </div>
    </div>
    <Slider label="联合训练步号" min={1} max={path.length} value={t+1} step={1} onChange={seek}/>
    <div className="kn-scroll"><table aria-label="三种评分的整批更新">
      <thead><tr><th>方案</th><th>力矩 / N·m</th><th>G</th><th>基线</th><th>评分</th><th>折扣后权重</th><th>批内越界</th></tr></thead>
      <tbody>{updates.map(({policy:p,value:v},i)=>{
        const r = p.trajectories[0][0][t], key = methods[i];
        const y = v && r && label(r,v.before,gamma);
        const score = r && (y && key!=="reinforce"?y[key]-y.value:r.future-r.base);
        return <tr key={key} data-selected={i===chosen}><th>{names[key]}</th>
          {r?<><td>{fmt(r.frame.torque)}</td><td>{fmt(r.future)}</td><td>{fmt(y?.value??r.base)}</td>
            <td>{fmt(score,4)}</td><td>{fmt(r.weight,5)}</td></>:<td colSpan={5}>已越界</td>}
          <td>{p.failures}/{p.count}</td></tr>;
      })}</tbody>
    </table></div>
    <div className="kn-row">
      <label>更新路径　<select value={chosen} onChange={e=>pick(+e.target.value)}>
        {methods.map((key,i)=><option key={key} value={i}>{names[key]}</option>)}</select></label>
      <label>Actor 参数　<select value={index} onChange={e=>select(+e.target.value)}>
        {Array.from(policy.before,(_,i)=><option key={i} value={i}>
          {i<inputCount?"μ":"ln σ 原值"} · {terms[i%inputCount]}</option>)}</select></label>
    </div>
    <div className="ac-two">
      <div className="kn-math">
        <b>Actor · 固定评分与原样本 u</b>
        <span>u = {fmt(row.u,5)}，ln π = {fmt(trace.log,5)}</span>
        <span>−权重 × ln π = {fmt(trace.loss,5)}</span>
        <span>单项梯度 {fmt(trace.local,6)} · 差分 {fmt(trace.numerical,6)}</span>
        <span>本项 ÷ {policy.count} = {fmt(trace.contribution,6)}，其余 {fmt(trace.others,6)}</span>
        <span>整批梯度 {fmt(policy.gradient[index],6)}，校正矩 m̂ = {fmt(change.m,5)}，v̂ = {fmt(change.v,5)}</span>
        <b>θ：{fmt(policy.before[index],6)} → {fmt(policy.after[index],6)}</b>
        <span>同一状态 μ：{fmt(row.output.mu,5)} → {fmt(change.next.mu,5)}</span>
      </div>
      <div className="kn-math ac-critic">
        <b>Critic · 固定目标，检查输出偏置</b>
        {y && value && e!==undefined ? <>
          <span>y = {mode==="mc"?"G":"r + γ m V′"} ≈ {fmt(target,5)}，旧 V = {fmt(y.value,5)}</span>
          <span>½(V − y)² = {fmt(0.5*e**2,5)}</span>
          <span>单项梯度 V − y = {fmt(e,6)}</span>
          <span>本项 ÷ {value.count} = {fmt(e/value.count,6)}，其余 {fmt(value.gradient[bias]-e/value.count,6)}</span>
          <span>整批梯度 {fmt(value.gradient[bias],6)}，校正矩 m̂ = {fmt(value.first[bias]/(1-adam.b1**value.round),5)}，
            v̂ = {fmt(value.second[bias]/(1-adam.b2**value.round),5)}</span>
          <b>c：{fmt(value.before[bias],6)} → {fmt(value.after[bias],6)}</b>
          <span>同一状态 V：{fmt(y.value,5)} → {fmt(label(row,value.after,gamma).value,5)}</span>
        </> : <span>REINFORCE 使用同组其余轨迹的平均回报，不拟合价值网络。</span>}
      </div>
    </div>
    <p>两条路径只读取更新前的评分。两套 Adam 独立保存历史矩，分别按轨迹数和有效步数归一化。
      {policy.round===1?"首轮同一动作可直接比较三种评分。":"本轮已按各自策略重新采样，横向比较前检查状态与动作是否一致。"}</p>
  </>;
}

function Session({seed,reset}:{seed:number;reset:(s:number)=>void}) {
  const [runs] = useState(()=>comparison(seed));
  const {history,goal,pause,run} = useRounds(()=>checkpoint(runs),n=>{
    for(let i=0;i<n;i++) for(const trainer of runs) trainer.train();
  });
  const rounds = runs[0].policy.rounds;
  const times = history.map(h=>h[0].rounds);
  return <>
    <section className="panel kn-analysis">
      <div className="kn-row">
        <h3>05　三种方案从相同权重开始训练</h3>
        <span role="status">联合对照 {rounds} 轮{goal?" / "+goal:""}</span>
      </div>
      <p>每轮每种方案采集 {policyDefaults.groups} 组 × {policyDefaults.paths} 条轨迹，固定预算为轨迹数。
        REINFORCE 复用第 09 课；MC 基线以 G 训练 Critic；TD(0) 只用一步奖励与后继估值构造目标。
        两份 Critic 重新初始化，不继承实验 03 的权重。</p>
      <div className="kn-row">
        <label>联合训练种子　<select disabled={!!goal||rounds>0} value={seed} onChange={e=>reset(+e.target.value)}>
          {Array.from({length:6},(_,i)=><option key={i}>{policyDefaults.seed+i}</option>)}</select></label>
        <span>Actor 学习率 {policyDefaults.lr} · Critic 学习率 {criticDefaults.lr} · γ = {policyDefaults.gamma}</span>
      </div>
      <div className="kn-row">
        <button className="button" disabled={!!goal} onClick={()=>run(rounds,rounds+1)}>三组更新 1 轮</button>
        <button className="button" disabled={!!goal} onClick={()=>run(rounds,rounds+10)}>三组更新 10 轮</button>
        <button className="button primary" disabled={!!goal||rounds>=100} onClick={()=>run(rounds,100)}>三组训练至 100 轮</button>
        <button className="button" disabled={!goal} onClick={pause}>暂停对照</button>
        <button className="button" disabled={!!goal} onClick={()=>reset(seed)}>重置对照</button>
      </div>
      {rounds>0 ? <UpdateTrace runs={runs}/> : <p className="kn-callout">先更新 1 轮，核对同一步样本的三种评分，再沿 Actor 和 Critic 两条路径检查梯度及实际参数变化。</p>}
      <div className="ac-two">
        <TimeSeries times={times} title="确定性平均回报" xUnit="轮" unit="回报"
          series={methods.map((m,i)=>({name:names[m],values:history.map(h=>h[i].result.meanReturn)}))}/>
        <TimeSeries times={times} title="确定性停稳率" xUnit="轮" unit="%"
          series={methods.map((m,i)=>({name:names[m],values:history.map(h=>100*h[i].result.settled)}))}/>
      </div>
      <p className="kn-note">曲线固定使用无扰动初态。每 5 轮和每次训练结束保存检查点。相同起点下，越界可能缩短轨迹，实际交互步数见下表。</p>
    </section>
    {!goal && <JointReplay history={history}/>}
  </>;
}

export function JointLab() {
  const [session,set] = useState({seed:policyDefaults.seed,id:0});
  return <Session key={session.id} seed={session.seed} reset={seed=>set({seed,id:session.id+1})}/>;
}
