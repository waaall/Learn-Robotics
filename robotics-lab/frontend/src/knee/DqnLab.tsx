// 第 08 课：从随机权重开始采集并训练，按环境步预算分段推进，离开页面取消后续任务。
import { useEffect, useRef, useState } from "react";
import { fmt, pct } from "./Controls";
import { Dqn, dqnDefaults, type DqnConfig } from "./dqn";
import { DqnAssessment } from "./DqnAssessment";
import { checkpoint, type Checkpoint } from "./dqnEvaluation";
import { ReplayPanel, SyncPanel } from "./DqnTrace";
import "./dqn.css";

const interval = 5000, limit = 100000;
const settings: { key: keyof DqnConfig; label: string; values: number[] }[] = [
  { key:"seed", label:"训练种子", values: Array.from({length:6},(_,i)=>dqnDefaults.seed+i) },
  { key:"sync", label:"同步间隔 / 次更新", values:[50,dqnDefaults.sync,800] },
  { key:"capacity", label:"经验池容量", values:[2048,dqnDefaults.capacity,16384] },
  { key:"change", label:"动作变化权重", values:[dqnDefaults.change,1] },
  { key:"speed", label:"速度权重", values:[dqnDefaults.speed,1] },
];

function Session({ config, reset, saved, save }: {
  config: DqnConfig; reset: (next: DqnConfig) => void; saved?: Checkpoint; save: (record: Checkpoint) => void;
}) {
  const [d] = useState(()=>new Dqn(config));
  const [records,setRecords] = useState(()=>[checkpoint(d)]);
  const [end,setEnd] = useState(0);
  const [progress,setProgress] = useState(0);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(()=>()=>clearTimeout(timer.current),[]);
  const busy = end > 0;
  const nextSync = config.warmup + ((d.syncs.length+1)*config.sync-1)*config.stride;
  function capture() {
    const record = checkpoint(d);
    setRecords(old=>old.at(-1)?.steps===record.steps ? old : [...old,record]);
  }
  function stop() {
    clearTimeout(timer.current);
    capture();
    setEnd(0);
  }
  function trainTo(goal: number) {
    if (busy || goal <= d.steps) return;
    setEnd(goal);
    // 不让一次长训练阻塞交互；暂停和恢复不额外抽样或改变随机序列。
    function advance() {
      const toCheckpoint = interval - d.steps % interval;
      d.train(Math.min(goal-d.steps, toCheckpoint, 1000));
      setProgress(d.steps);
      if (d.steps >= goal) {
        capture();
        setEnd(0);
      } else {
        if (d.steps % interval === 0) capture();
        timer.current = setTimeout(advance,0);
      }
    }
    timer.current = setTimeout(advance,0);
  }
  const latest = records[records.length-1];
  return <>
    <section className="panel kn-analysis">
      <div className="kn-row"><h3>膝关节 DQN · 在线交互与经验回放</h3>
        <span role="status">{busy ? `训练中 · ${progress} / ${end} 步` : `已结束 ${d.episodes} 回合 · 其中 ${d.failures} 次越界`}</span>
      </div>
      <div className="kn-costs">
        <div>环境步数<strong>{d.steps}</strong></div>
        <div>经验池条数<strong>{d.pool.rows.length}</strong></div>
        <div>Adam 更新次数<strong>{d.online.updates}</strong></div>
        <div>下一步探索率<strong>{pct(d.epsilon)}</strong></div>
      </div>
      <div className="kn-row">
        <div className="kn-row">
          <button className="button" disabled={busy||d.steps>=limit} onClick={()=>trainTo(d.steps+1)}>交互 1 步</button>
          <button className="button" disabled={busy||d.steps>=config.warmup} onClick={()=>trainTo(config.warmup)}>到首次更新</button>
          <button className="button" disabled={busy||nextSync>limit} onClick={()=>trainTo(nextSync)}>到下次同步</button>
          <button className="button" disabled={busy||d.steps>=limit} onClick={()=>trainTo(Math.min(limit,d.steps+interval))}>再训练 {interval} 步</button>
          <button className="button primary" disabled={busy||d.steps>=50000} onClick={()=>trainTo(50000)}>训练至 5 万步</button>
        </div>
        <div className="kn-row">
          <button className="button" disabled={!busy} onClick={stop}>暂停</button>
          <button className="button" disabled={busy} onClick={()=>reset(config)}>重置训练</button>
        </div>
      </div>
      <p className="kn-callout dq-stats"><span>最近无扰动评估 · 第 {latest.steps} 步</span>
        <span>角度 RMSE <b>{fmt(latest.result.rmse,4)} rad</b></span>
        <span>停稳率 <b>{pct(latest.result.settled)}</b></span><span>越界率 <b>{pct(latest.result.failed)}</b></span></p>
      <fieldset className="dq-config" disabled={busy||d.steps>0}>
        {settings.map(s=><label key={s.key}>{s.label}
          <select value={config[s.key]} onChange={e=>reset({...config,[s.key]:+e.target.value})}>
            {s.values.map(v=><option key={v}>{v}</option>)}
          </select></label>)}
      </fieldset>
      <p className="kn-note">随机初始化 · γ = {config.gamma} · Adam 学习率 {config.lr}。第 {config.warmup} 步首次更新，此后每 {config.stride} 步抽取 {config.batch} 条经验。
        探索率在预热后用 {config.decay} 步从 100% 线性降至 {pct(config.floor)}。每 {interval} 步及暂停时保存检查点，单次实验上限 {limit} 步。</p>
      <p>先逐步检查抽样和同步，再训练至 5 万步。若要比较奖励权重，在下方保留所选策略，重置训练后只改一项。重置会清除经验池、训练记录与优化器状态。</p>
    </section>
    <ReplayPanel trainer={d} />
    <SyncPanel trainer={d} />
    <DqnAssessment records={records} saved={saved} save={save} busy={busy} />
  </>;
}

export function DqnLab() {
  const [session,setSession] = useState({id:0,config:dqnDefaults});
  const [saved,save] = useState<Checkpoint>();
  return <Session key={session.id} config={session.config} reset={config=>setSession(s=>({id:s.id+1,config}))}
    saved={saved} save={save} />;
}
