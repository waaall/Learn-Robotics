// 第 10 课入口：读数共享第 09 课初始批次。分支、价值拟合和联合训练各有独立状态。
import { useState } from "react";
import { referenceStep } from "./actorCritic";
import { BranchLab, Paths, useBranches } from "./BranchLab";
import { branchSeed } from "./branches";
import { fmt, Slider } from "./Controls";
import { CriticLab } from "./CriticLab";
import { JointLab } from "./JointLab";
import { policyDefaults, PolicyTrainer } from "./policyGradient";
import "./actorCritic.css";

function ReferenceLab() {
  const [batch] = useState(()=>new PolicyTrainer().sample());
  const [groupId,setGroup] = useState(0), [index,setIndex] = useState(0), [at,setStep] = useState(referenceStep-1);
  const [version,reset] = useState(0);
  const [n,setN] = useState(100), [seed,setSeed] = useState(branchSeed);
  const [torque,adjust] = useState<number>();
  const group = batch.trajectories[groupId], path = group[index], row = path[at];
  const {frame,future,base,discount} = row;
  const result = useBranches(batch.before,row,policyDefaults.gamma,torque??frame.torque,seed,n);
  function select(g:number,i:number,t:number) {
    setGroup(g);
    setIndex(i);
    setStep(Math.min(t,batch.trajectories[g][i].length-1));
    adjust(undefined);
  }
  return <>
    <section className="panel kn-analysis">
      <div className="kn-row">
        <h3>01　同一起点下的 {group.length} 条轨迹</h3>
        <label>第 09 课首批 · 种子 {policyDefaults.seed}　<select aria-label="起点分组" value={groupId}
          onChange={e=>select(+e.target.value,index,at)}>
          {batch.trajectories.map((_,i)=><option key={i} value={i}>第 {i+1} 组</option>)}</select></label>
      </div>
      <div className="ac-two">
        <Paths group={group} path={index} at={at} choose={i=>select(groupId,i,at)}/>
        <div className="ac-focus">
          <div className="kn-switch ac-switch">{group.map((_,i)=><button key={i} aria-pressed={i===index}
            onClick={()=>select(groupId,i,at)}>轨迹 {i+1}</button>)}</div>
          <Slider label="动作步号" min={1} max={path.length} step={1} value={at+1} onChange={t=>select(groupId,index,t-1)}/>
          <div className="kn-row">{[1,4,referenceStep,path.length].map(t=><button key={t} className="button"
            onClick={()=>select(groupId,index,t-1)}>{t===path.length?"末步":"第 "+t+" 步"}</button>)}</div>
          <p>第 {frame.step} 步，施加 {fmt(frame.torque,4)} N·m。角速度由 {fmt(frame.before.dq,4)} 变为 {fmt(frame.after.dq,4)} rad/s，
            即时奖励为 {fmt(frame.reward,4)}。</p>
        </div>
      </div>
      <div className="kn-scroll"><table aria-label="同步轨迹">
        <thead><tr><th>动作前</th><th>角度 / rad</th><th>角速度 / rad·s⁻¹</th><th>上一力矩 / N·m</th><th>回报 G</th><th>留一基线 b</th><th>G − b</th></tr></thead>
        <tbody>{group.map((rows,i)=>{
          const r = rows[at], s = r?.frame.before;
          return <tr key={i} data-selected={i===index}><th>轨迹 {i+1}</th>
            {r ? [s.q,s.dq,s.prev,r.future,r.base,r.future-r.base].map((v,j)=><td key={j}>{fmt(v,4)}</td>) :
              <td colSpan={6}>已越界，后续回报按零计</td>}</tr>;
        })}</tbody>
      </table></div>
      <div className="kn-math">
        <b>第 09 课评分　G − b = {fmt(future,4)} − ({fmt(base,4)}) ≈ {fmt(future-base,4)}</b>
        <span>策略权重　γ^{at} × (G − b) ≈ {fmt(discount,5)} × ({fmt(future-base,4)}) ≈ {fmt(row.weight,4)}</span>
      </div>
      <p>其余轨迹只与本条共享起点和步号。比较第 1 步与第 8 步的动作前状态，再从所选行重新采样。实验 02–04 跟随此处选择。</p>
    </section>
    <BranchLab {...{row,n,setN,seed,setSeed,torque,adjust,result}}/>
    <CriticLab batch={batch} path={path} row={row} reference={result?.v.mean} seek={t=>select(groupId,index,t)}
      key={version} reset={()=>reset(v=>v+1)}/>
  </>;
}

export function ActorCriticLab() {
  return <><ReferenceLab/><JointLab/></>;
}
