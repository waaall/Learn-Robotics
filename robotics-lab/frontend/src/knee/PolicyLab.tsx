// 第 09 课：分布试验与策略训练相互独立。切换训练设置重新采集首批，保留手动保存的对照。
import { useState } from "react";
import type { Lesson } from "../types";
import { PolicyGuide, PolicyUnit, Jump, Prediction } from "./PolicyGuide";
import { useRounds } from "./useRounds";
import { fmt, pct } from "./Controls";
import { PolicyIntro } from "./PolicyIntro";
import { PolicyTrace } from "./PolicyTrace";
import { PolicyAssessment, PolicyHistory } from "./PolicyAssessment";
import { policyRecord, type PolicyRecord } from "./policyEvaluation";
import { policyDefaults, PolicyTrainer, type PolicyConfig } from "./policyGradient";
import "./policy.css";

const checkpointEvery = 5, maxRounds = 500;
const settings: { key: "seed" | "sigma" | "lr"; label: string; values: number[] }[] = [
  { key: "seed", label: "训练种子", values: Array.from({length:6}, (_,i)=>policyDefaults.seed+i) },
  { key: "sigma", label: "初始标准差 σ", values: [0.1,policyDefaults.sigma,1] },
  { key: "lr", label: "Adam 学习率", values: [0.01,policyDefaults.lr,0.1] },
];

function initialize(config: PolicyConfig) {
  const trainer = new PolicyTrainer(config);
  // 先冻结第 0 轮，再采集待更新的首批。查看样本和切换模式均复用这份记录。
  return { trainer, initial: policyRecord(trainer), sample: trainer.sample() };
}

export function PolicyLab({ lesson }: { lesson: Lesson }) {
  const [{trainer, initial, sample}, setSession] = useState(()=>initialize(policyDefaults));
  const [version, restart] = useState(0);
  const [saved, keep] = useState<PolicyRecord>();
  const [reference, compare] = useState("sampled");
  const [at, choose] = useState(-1);
  const [showFirst, switchBatch] = useState(true);
  const { history: records, goal, pause, run, reset: clear } = useRounds(
    ()=>trainer.rounds ? policyRecord(trainer) : initial, n=>trainer.train(n), checkpointEvery,
  );
  const { config, rounds } = trainer;
  const busy = goal > 0;
  const current = records[at] ?? records.at(-1)!;
  const selection = { records, current, at, choose, saved };
  const update = showFirst ? trainer.firstUpdate : trainer.last;
  const recent = trainer.last ?? sample;

  function reset(next: PolicyConfig) {
    const fresh = initialize(next);
    setSession(fresh);
    clear(fresh.initial);
    choose(-1);
    switchBatch(true);
    compare(saved ? "saved" : "sampled");
    restart(n=>n+1);
  }
  function save() {
    keep(current);
    compare("saved");
  }
  function trainTo(round: number) {
    run(rounds, Math.min(round,maxRounds));
  }
  const counters = <div className="pp-counters" role="status" aria-label="连续策略训练进度">
    <span>累计采样 <b>{trainer.steps}</b> 步</span>
    <span>Adam 更新 <b>{rounds}</b> 轮</span>
    <span>评估第 <b>{current.rounds}</b> 轮</span>
    {busy && <button className="kn-link" onClick={pause}>暂停训练</button>}
  </div>;
  return <PolicyGuide lesson={lesson} counters={counters}>
    <PolicyIntro />
    <PolicyTrace key={version} batch={update ?? sample} update={update} config={config}
      latest={rounds} showFirst={showFirst} switchBatch={switchBatch}
      busy={busy} advance={()=>trainTo(1)} />
    <PolicyUnit id="train">
      <section className="panel kn-analysis">
        <div className="kn-row">
          <h3>05　从随机权重训练连续力矩策略</h3>
          <span role="status">{busy ? `正在训练 · ${rounds} / ${goal} 轮` :
            rounds ? `已完成 ${rounds} 轮更新` : "首批待更新"}</span>
        </div>
        <fieldset className="pg-settings" disabled={busy || rounds>0}>
          {settings.map(({key,label,values})=><label key={key}>{label}
            <select aria-label={label} value={config[key]} onChange={e=>reset({...config,[key]:+e.target.value})}>
              {values.map(v=><option key={v}>{v}</option>)}
            </select></label>)}
          <label>评分基线<select value={Number(config.baseline)} onChange={e=>reset({...config,baseline:e.target.value==="1"})}>
            <option value={1}>其余轨迹平均</option><option value={0}>关闭</option>
          </select></label>
        </fieldset>
        <p>每批 {recent.count} 条轨迹，执行一次 Adam。训练前改设置会重新采集首批。重置清空训练记录与优化器，保留手动保存的一份策略。
          训练与评估使用相同奖励，γ = {config.gamma}。本课不使用经验池或价值网络。</p>
        <div className="kn-row">
          <div className="kn-row">
            <button className="button" disabled={busy||rounds>=maxRounds} onClick={()=>trainTo(rounds+1)}>再训练 1 轮</button>
            <button className="button" disabled={busy||rounds+10>maxRounds} onClick={()=>trainTo(rounds+10)}>再训练 10 轮</button>
            <button className="button primary" disabled={busy||rounds>=100} onClick={()=>trainTo(100)}>训练至 100 轮</button>
            <button className="button" disabled={busy||rounds>=maxRounds} onClick={()=>trainTo(maxRounds)}>训练至 {maxRounds} 轮</button>
          </div>
          <div className="kn-row">
            <button className="button" disabled={!busy} onClick={pause}>暂停</button>
            <button className="button" disabled={busy} onClick={()=>reset(config)}>重置训练</button>
          </div>
        </div>
        <Prediction key={version} prompt="从首批采集完成到首次 Adam 更新完成，累计采样步数如何变化？"
          options={["保持不变","再增加一批"]} correct={0}
          result={<>首批的 {sample.steps} 步已计入采样。首次更新直接使用这批数据，下一轮才重新采集。</>} />
        <div className="kn-costs">
          <div>累计采样步数<strong>{trainer.steps}</strong></div>
          <div>最近一批平均回报<strong>{fmt(recent.meanReturn)}</strong></div>
          <div>最近一批越界<strong>{recent.failures}/{recent.count}</strong></div>
          <div>最近一批近限比例<strong>{pct(recent.near)}</strong></div>
        </div>
        <p className="kn-note">上方统计来自最近一批随机采样，压缩前的平均 σ 为 {fmt(recent.meanSigma)}。初态和噪声逐轮变化。每 {checkpointEvery} 轮及停止时保留一次更新后的检查点。
          先对比第 10 和 25 轮的停稳率，再查看第 100 轮。实验 03、04 可切换首批与最新批次。</p>
        <Jump to="gradient">复查单项梯度与整批更新 →</Jump>
      </section>
      <PolicyHistory {...selection} busy={busy} save={save} />
    </PolicyUnit>
    <PolicyUnit id="replay">
      <PolicyAssessment key={version} {...selection} reference={reference} compare={compare} />
    </PolicyUnit>
  </PolicyGuide>;
}
