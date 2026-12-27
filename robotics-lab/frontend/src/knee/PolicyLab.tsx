// 第 09 课：分布试验与策略训练相互独立。切换训练设置重新采集首批，保留手动保存的对照。
import { useEffect, useRef, useState } from "react";
import { fmt, pct } from "./Controls";
import { PolicyIntro } from "./PolicyIntro";
import { PolicyTrace } from "./PolicyTrace";
import { PolicyAssessment } from "./PolicyAssessment";
import { policyRecord, type PolicyRecord } from "./policyEvaluation";
import { policyDefaults, PolicyTrainer, type PolicyConfig } from "./policyGradient";
import "./policy.css";

const checkpointEvery = 5, maxRounds = 500;
const settings: { key: "seed" | "sigma" | "lr"; label: string; values: number[] }[] = [
  { key: "seed", label: "训练种子", values: Array.from({length:6}, (_,i)=>policyDefaults.seed+i) },
  { key: "sigma", label: "初始标准差 σ", values: [0.1,policyDefaults.sigma,1] },
  { key: "lr", label: "Adam 学习率", values: [0.01,policyDefaults.lr,0.1] },
];

function Session({ config, reset, saved, save }: {
  config: PolicyConfig; reset: (c: PolicyConfig) => void; saved?: PolicyRecord; save: (r: PolicyRecord) => void;
}) {
  // 第 0 轮在交互前冻结。首批只采一次，第一次点击更新直接使用该批。
  const [{trainer, initial, sample}] = useState(()=>{
    const trainer = new PolicyTrainer(config);
    return {trainer, initial: policyRecord(trainer), sample: trainer.sample()};
  });
  const [records, setRecords] = useState([initial]);
  const [goal, setGoal] = useState(0);
  const [showFirst,switchBatch] = useState(true);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(()=>()=>clearTimeout(timer.current),[]);
  const busy = goal > 0;
  const update = showFirst ? trainer.firstUpdate : trainer.last;
  const recent = trainer.last ?? sample;

  function trainTo(round: number) {
    if (busy || round <= trainer.rounds) return;
    const target = Math.min(round, maxRounds);
    setGoal(target);
    // 仅在完整批次之间暂停；单步与连续训练使用相同的参数、矩和随机流。
    function advance() {
      const count = checkpointEvery - trainer.rounds % checkpointEvery;
      trainer.train(Math.min(count, target-trainer.rounds));
      const record = policyRecord(trainer);
      setRecords(old=>[...old,record]);
      if (trainer.rounds < target) timer.current = setTimeout(advance,0);
      else setGoal(0);
    }
    timer.current = setTimeout(advance,0);
  }
  function pause() {
    clearTimeout(timer.current);
    setGoal(0);
  }
  return <>
    <PolicyTrace batch={update ?? sample} update={update} config={config}
      latest={trainer.rounds} showFirst={showFirst} switchBatch={switchBatch}
      busy={busy} advance={()=>trainTo(1)} />
    <section className="panel kn-analysis">
      <div className="kn-row">
        <h3>05　从随机权重训练连续力矩策略</h3>
        <span role="status">{busy ? `正在训练 · ${trainer.rounds} / ${goal} 轮` :
          trainer.rounds ? `已完成 ${trainer.rounds} 轮更新` : "首批待更新"}</span>
      </div>
      <fieldset className="pg-settings" disabled={busy || trainer.rounds>0}>
        {settings.map(({key,label,values})=><label key={key}>{label}
          <select value={config[key]} onChange={e=>reset({...config,[key]:+e.target.value})}>
            {values.map(v=><option key={v}>{v}</option>)}
          </select></label>)}
        <label>评分基线<select value={Number(config.baseline)} onChange={e=>reset({...config,baseline:e.target.value==="1"})}>
          <option value={1}>其余轨迹平均</option><option value={0}>关闭</option>
        </select></label>
      </fieldset>
      <p>每轮采集 {recent.count} 条新轨迹，执行一次 Adam。训练前改设置会重新采集首批；训练后先保留策略、重置，再改一项。
        训练与评估使用相同奖励，γ = {config.gamma}。本课不使用经验池或价值网络。</p>
      <div className="kn-row">
        <div className="kn-row">
          <button className="button" disabled={busy||trainer.rounds>=maxRounds} onClick={()=>trainTo(trainer.rounds+1)}>再训练 1 轮</button>
          <button className="button" disabled={busy||trainer.rounds+10>maxRounds} onClick={()=>trainTo(trainer.rounds+10)}>再训练 10 轮</button>
          <button className="button primary" disabled={busy||trainer.rounds>=100} onClick={()=>trainTo(100)}>训练至 100 轮</button>
          <button className="button" disabled={busy||trainer.rounds>=maxRounds} onClick={()=>trainTo(maxRounds)}>训练至 {maxRounds} 轮</button>
        </div>
        <div className="kn-row">
          <button className="button" disabled={!busy} onClick={pause}>暂停</button>
          <button className="button" disabled={busy} onClick={()=>reset(config)}>重置训练</button>
        </div>
      </div>
      <div className="kn-costs">
        <div>累计采样步数<strong>{trainer.steps}</strong></div>
        <div>最近一批平均回报<strong>{fmt(recent.meanReturn)}</strong></div>
        <div>最近一批越界<strong>{recent.failures}/{recent.count}</strong></div>
        <div>最近一批近限比例<strong>{pct(recent.near)}</strong></div>
      </div>
      <p className="kn-note">上方统计来自最近一批随机采样，压缩前的平均 σ 为 {fmt(recent.meanSigma)}。初态和噪声逐轮变化。每 {checkpointEvery} 轮及停止时保留一次更新后的检查点。
        先对比第 10 和 25 轮的停稳率，再查看第 100 轮。第 03、04 区可单独切换首批与最新批次。</p>
    </section>
    <PolicyAssessment records={records} busy={busy} saved={saved} save={save} />
  </>;
}

export function PolicyLab() {
  const [session,setSession] = useState({id:0,config:policyDefaults});
  const [saved,save] = useState<PolicyRecord>();
  return <>
    <PolicyIntro />
    <Session key={session.id} config={session.config} saved={saved} save={save}
      reset={config=>setSession(old=>({id:old.id+1,config}))} />
  </>;
}
