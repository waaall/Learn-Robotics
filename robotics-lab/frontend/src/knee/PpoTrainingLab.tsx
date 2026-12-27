// 第 12 课重新采集训练：五组各自保留环境、优化器和参数。评估只读取冻结快照。
import { useState } from "react";
import { TimeSeries } from "../timeseries";
import { fmt, pct } from "./Controls";
import { JointReplay } from "./JointReplay";
import { policyDefaults } from "./policyGradient";
import { measureTraining, protocol, standardIndex, trainingSchemes, trainingSet } from "./ppoTraining";
import { useRounds } from "./useRounds";

const replayPair:[number,number]=[standardIndex(trainingSchemes),trainingSchemes.findIndex(s=>s.rule==="ratio" && !s.once)];
type Saved={seed:number;round:number;cells:string[]};
function Training({seed,reset,saved,save}:{seed:number;reset:(s:number)=>void;saved:Saved[];save:(s:Saved)=>void}) {
  const [runs]=useState(()=>trainingSet(seed));
  const {run,history,goal,pause}=useRounds(()=>measureTraining(runs),n=>{
    for(let i=0;i<n;i++) for(const r of runs) r.train();
  },2);
  const current=history.at(-1)!,round=current[0].rounds;
  const times=history.map(h=>h[0].rounds);
  const series=(read:(r:typeof current[number])=>number|undefined)=>current.map(({name},i)=>({
    name,values:history.map(h=>read(h[i])),
  }));
  return <>
    <section className="kn-analysis panel">
      <div className="kn-row"><h3>09　五种策略独立采集与训练</h3>
        <span role="status">五组已训练 {round} 轮{goal?" / "+goal:""}</span>
      </div>
      <p>每轮 {protocol.columns} 个环境各采 {protocol.length} 步。首批相同，之后五组按自己的参数和环境状态采集。
        每轮 Actor 整批更新 1 或 {protocol.passes} 次，Critic 均更新一次。固定 γ = {policyDefaults.gamma}，
        λ = {protocol.lambda}，Actor 学习率 {policyDefaults.lr}。保留原始优势，KL 仅供观测。</p>
      <div className="kn-row">
        <label>训练种子　<select value={seed} disabled={!!goal||!!round} onChange={e=>reset(+e.target.value)}>
          {Array.from({length:6},(_,i)=><option key={i}>{policyDefaults.seed+i}</option>)}</select></label>
        <button className="button" disabled={!!goal} onClick={()=>reset(seed)}>重置五组</button>
        {[1,10].map(n=><button key={n} className="button" disabled={!!goal||round+n>100} onClick={()=>run(round,round+n)}>五组更新 {n} 轮</button>)}
        <button className="button primary" disabled={!!goal||round>=100} onClick={()=>run(round,100)}>五组训练至 100 轮</button>
        <button className="button" disabled={!goal} onClick={pause}>暂停五组</button>
        <button className="button" disabled={!!goal||!round} onClick={()=>save({seed,round,
          cells:current.map(r=>fmt(r.result.meanReturn,4)+" · "+pct(r.result.settled))})}>保留评估摘要</button>
      </div>
      <div className="kn-scroll"><table aria-label="五种独立训练">
        <thead><tr><th>策略</th><th>采样步</th><th>Actor 更新</th><th>Critic 更新</th><th>解析 KL</th>
          <th>ρ 越界</th><th>平坦</th><th>平均回报</th><th>RMSE / rad</th><th>停稳率</th></tr></thead>
        <tbody>{current.map(r=><tr key={r.name}><th>{r.name}</th><td>{r.steps}</td><td>{r.updates}</td><td>{r.criticUpdates}</td>
          <td>{r.kl===undefined?"—":fmt(r.kl,6)}</td><td>{round?pct(r.outside):"—"}</td><td>{round?pct(r.flat):"—"}</td>
          <td>{fmt(r.result.meanReturn,4)}</td><td>{fmt(r.result.rmse,4)}</td><td>{pct(r.result.settled)}</td></tr>)}</tbody>
      </table></div>
      <div className="pp-two">
        <TimeSeries times={times} xUnit="轮" title="确定性平均回报" unit="回报" series={series(r=>r.result.meanReturn)}/>
        <TimeSeries times={times} xUnit="轮" title="确定性停稳率" unit="%" series={series(r=>100*r.result.settled)}/>
        <TimeSeries times={times} xUnit="轮" title="最近一批更新后的 KL" unit="nat" series={series(r=>r.kl)}/>
        <TimeSeries times={times} xUnit="轮" title="最近一批平坦区比例" unit="%" series={series(r=>r.rounds?100*r.flat:undefined)}/>
      </div>
      <p>KL 与裁剪统计比较各自本轮采集策略和更新后的策略。曲线按记录的检查点连接，每两轮及暂停、运行结束时记录。
        训练步数一致时，GAE 单次组的优化步数较少。保留摘要后重置并更换种子，再比较同一轮的结果。</p>
      <p className="kn-callout">复查种子 43 的第 100 轮：先比较无裁剪与 PPO 0.2 的平均回报，再到实验 10 保留第一个初态，比较两条轨迹末段最大角差和速度峰值。分别指出哪项判据决定了停稳结果。</p>
      {!!saved.length && <div className="kn-scroll"><table aria-label="多种子摘要">
        <thead><tr><th>种子 · 轮数</th>{current.map(r=><th key={r.name}>{r.name} · 回报 / 停稳率</th>)}</tr></thead>
        <tbody>{saved.map(s=><tr key={s.seed+"-"+s.round}><th>{s.seed} · {s.round}</th>
          {s.cells.map((c,j)=><td key={j}>{c}</td>)}</tr>)}</tbody>
      </table></div>}
    </section>
    {!goal && <JointReplay history={history} section="10" pair={replayPair}/>}
  </>;
}

export function PpoTrainingLab() {
  const [session,set]=useState({seed:policyDefaults.seed,id:0});
  const [saved,remember]=useState<Saved[]>([]);
  return <Training key={session.id} seed={session.seed} reset={seed=>set({seed,id:session.id+1})}
    saved={saved} save={s=>remember(old=>[...old.filter(v=>v.seed!==s.seed||v.round!==s.round),s])}/>;
}
