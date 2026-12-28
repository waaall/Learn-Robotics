// 第 10 课入口：读数共享第 09 课初始批次。分支、价值拟合和联合训练各有独立状态。
import { useState } from "react";
import type { Lesson } from "../types";
import { ActorCriticGuide, AcUnit, Jump, Prediction } from "./ActorCriticGuide";
import { referenceStep } from "./actorCritic";
import { BranchLab, Paths, useBranches } from "./BranchLab";
import { branchSeed } from "./branches";
import { fmt, Slider } from "./Controls";
import { CriticLab, useCriticTraining } from "./CriticLab";
import { JointLab, JointEvaluation, useJointTraining } from "./JointLab";
import { policyDefaults, PolicyTrainer } from "./policyGradient";
import "./actorCritic.css";

export function ActorCriticLab({ lesson }: { lesson: Lesson }) {
  const [batch] = useState(()=>new PolicyTrainer().sample());
  const [groupId,setGroup] = useState(0), [index,setIndex] = useState(0), [at,setStep] = useState(referenceStep-1);
  const critic = useCriticTraining(batch);
  const joint = useJointTraining();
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
  // 选择记录只改变观测位置与试算。两组优化器在切换页面和学习模式时继续保留。
  const record = [groupId,index,at].join(":");
  const shared = <div className="kn-row ac-record">
    <span>原批次 · 第 {groupId+1} 组 · 轨迹 {index+1} · <b>第 {frame.step} 步</b> · {fmt(frame.torque,4)} N·m</span>
    <Jump to="paths">更换轨迹与步号 →</Jump>
  </div>;
  const counters = <div className="pp-counters" role="status" aria-label="两组独立训练进度">
    <span>03 Critic 单训 <b>{critic.rounds}</b> 轮</span>
    {!!critic.goal && <button className="kn-link" onClick={critic.pause}>暂停单训</button>}
    <span>05 联合对照 <b>{joint.rounds}</b> 轮</span>
    {!!joint.goal && <button className="kn-link" onClick={joint.pause}>暂停对照</button>}
  </div>;
  const same = group.every(rows=>{
    const s = rows[at]?.frame.before;
    return s?.q===frame.before.q && s.dq===frame.before.dq && s.prev===frame.before.prev;
  });
  return <ActorCriticGuide lesson={lesson} counters={counters}>
    <AcUnit id="paths"><section className="panel kn-analysis">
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
      <Prediction key={record} prompt={"第 "+frame.step+" 步，同组所有轨迹的动作前状态是否相同？"}
        options={["完全相同","并非全部相同"]} correct={same?0:1}
        result={<>{same?"角度、角速度、上一力矩与剩余步数均相同。":"逐列对照下表。同一起点不保证在此步仍有相同的状态。"}
          留一基线只按组与步号取其余轨迹的回报均值。</>}/>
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
      <div className="kn-row">
        <span>留一评分使用同组其余轨迹。固定当前状态后，可以重新估计这个动作的优势。</span>
        <Jump to="branches">从第 {frame.step} 步开始配对采样 →</Jump>
      </div>
    </section></AcUnit>
    <AcUnit id="branches">
      {shared}
      <BranchLab {...{row,n,setN,seed,setSeed,torque,adjust,result}} seek={t=>select(groupId,index,t)}/>
    </AcUnit>
    <CriticLab key={critic.version} session={critic} path={path} row={row} reference={result?.v.mean}
      record={record} shared={shared} seek={t=>select(groupId,index,t)}/>
    <AcUnit id="train"><JointLab session={joint}/></AcUnit>
    <AcUnit id="replay"><JointEvaluation session={joint}/></AcUnit>
  </ActorCriticGuide>;
}
