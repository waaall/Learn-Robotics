// 五个 λ 只在完整批次之间暂停。保留不同采集长度和种子的确定性评估摘要。
import { useState } from "react";
import { TimeSeries } from "../timeseries";
import { fmt, pct } from "./Controls";
import { valueIndex } from "./critic";
import { defaultLambda, lambdas } from "./gae";
import { Jump, Prediction } from "./GaeGuide";
import { metrics, returns } from "./model";
import type { Trace } from "./Recorder";
import { defaults } from "./training";
import { environmentCount, gaeComparison, lengths, snapshot, type GaeTrainer } from "./gaeTraining";
import { JointReplay } from "./JointReplay";
import { policyDefaults } from "./policyGradient";
import { useRounds } from "./useRounds";

type Settings={seed:number;length:number};
type Results=ReturnType<typeof snapshot>;
type Saved=Settings & {round:number;cells:string[]};
type Update=ReturnType<GaeTrainer["train"]>;

function GradientTrace({updates}:{updates:Update[]}) {
  const [env,select]=useState(0);
  return <>
    <div className="kn-row"><h4>第 {updates[0].round} 轮 · 整批更新</h4>
      <label>追踪首步所在列　<select value={env} onChange={e=>select(+e.target.value)}>
        {Array.from({length:environmentCount},(_,i)=><option key={i}>{i}</option>)}</select></label>
    </div>
    <div className="kn-scroll"><table aria-label="五组梯度">
      <thead><tr><th>λ</th><th>步号</th><th>力矩 / N·m</th><th>δ</th><th>Â</th><th>R̂</th><th>γᵗ Â</th>
        <th>均值偏置梯度</th><th>均值偏置更新</th><th>价值偏置梯度</th><th>价值偏置更新</th></tr></thead>
      <tbody>{updates.map((u,i)=>{
        const r=u.starts[env];
        const c=valueIndex(0).bias;
        return <tr key={i}><th>{lambdas[i]}</th><td>{r.row.frame.step}</td><td>{fmt(r.row.frame.torque,4)}</td>
          <td>{fmt(r.delta,4)}</td><td>{fmt(r.advantage,4)}</td><td>{fmt(r.target,4)}</td><td>{fmt(r.row.weight,4)}</td>
          <td>{fmt(u.gradient[0],5)}</td><td>{fmt(u.before[0],5)} → {fmt(u.after[0],5)}</td>
          <td>{fmt(u.value.gradient[c],5)}</td><td>{fmt(u.value.before[c],5)} → {fmt(u.value.after[c],5)}</td></tr>;
      })}</tbody>
    </table></div>
    <p className="kn-note">前六个读数针对该列的第一步，最后四项为整批梯度与实际 Adam 更新。后续批次按各自策略采集，不能把不同状态当成同一次动作比较。</p>
  </>;
}

// 训练状态由课时持有；切换步骤和查看检查点时不实例化新训练器。
export function useGaeTraining() {
  const [saved,remember]=useState<Saved[]>([]);
  const [runs,setRuns]=useState(()=>gaeComparison(policyDefaults.seed,0));
  const {length,config:{seed}}=runs[0];
  const [first,keep]=useState<Update[]>(), [last,latest]=useState<Update[]>();
  const [locked,lock]=useState(true);
  const [version,restart]=useState(0);
  const {run,history,goal,pause,reset:clear}=useRounds(()=>snapshot(runs),n=>{
    for(let i=0;i<n;i++){
      const updates=runs.map(r=>r.train());
      if (updates[0].round===1) keep(updates);
      if (i===n-1) latest(updates);
    }
  },length?5:2);
  const current=history.at(-1)!, round=current[0].rounds;
  function reset(settings:Settings) {
    const fresh=gaeComparison(settings.seed,settings.length);
    setRuns(fresh);
    clear(snapshot(fresh));
    keep(undefined);
    latest(undefined);
    lock(true);
    restart(n=>n+1);
  }
  function save(s:Saved) {
    remember(old=>[...old.filter(v=>v.seed!==s.seed||v.length!==s.length||v.round!==s.round),s]);
  }
  return { seed,length,run,history,goal,pause,round,current,reset,save,saved,version,first,last,locked,lock };
}

type Session={session:ReturnType<typeof useGaeTraining>};

export function GaeTrainingLab({session}:Session) {
  const {seed,length,run,history,goal,pause,round,current,reset,save,saved,first,last,locked,lock}=session;
  const steps=current.map(r=>r.steps), low=Math.min(...steps), high=Math.max(...steps);
  const selected=locked?first:last;
  const times=history.map(h=>h[0].rounds);
  const series=(read:(record:Results[number])=>number)=>current.map(({name},i)=>({
    name,values:history.map(h=>read(h[i])),
  }));
  return <section className="kn-analysis panel">
    <div className="kn-row"><h3>07　五种 λ 的独立训练</h3>
      <span role="status">五组已更新 {round} 轮{goal?" / "+goal:""}</span></div>
    <div className="kn-row">
      <span>固定分组　λ = {lambdas.join("、")}</span>
      <span>每组累计采集 <b>{low === high ? low : low+"–"+high}</b> 步</span>
    </div>
    <div className="kn-row">
      <label>训练协议　<select disabled={!!goal||round>0} value={length} onChange={e=>reset({seed,length:+e.target.value})}>
        <option value={0}>A · 完整轨迹</option>
        {lengths.map(n=><option key={n} value={n}>B · 每环境 {n} 步</option>)}</select></label>
      <label>训练种子　<select disabled={!!goal||round>0} value={seed} onChange={e=>reset({seed:+e.target.value,length})}>
        {Array.from({length:6},(_,i)=><option key={i}>{policyDefaults.seed+i}</option>)}</select></label>
      <button className="button" disabled={!!goal} onClick={()=>reset({seed,length})}>重置五组</button>
    </div>
    <p>{length ? "每轮 "+environmentCount+" 个环境各采 "+length+" 步，连续任务跨批保留关节状态与步号。到达批尾时仍对未结束的任务自举，λ = 1 也可能含后继预测。":
      "每轮采集 "+environmentCount+" 条完整轨迹，起点按第 10 课分组。λ = 0 对应 TD(0)，λ = 1 对应 MC 价值基线。提前越界会减少有效步数。"}
      五组从相同参数与首批样本开始，各自更新。重置将清空梯度、曲线和回放检查点，已保留的摘要不受影响。</p>
    <div className="kn-row">
      <button className="button" disabled={!!goal} onClick={()=>run(round,round+1)}>五组更新 1 轮</button>
      <button className="button" disabled={!!goal} onClick={()=>run(round,round+10)}>五组更新 10 轮</button>
      <button className="button primary" disabled={!!goal||round>=100} onClick={()=>run(round,100)}>五组训练至 100 轮</button>
      <button className="button" disabled={!goal} onClick={pause}>暂停五组</button>
      <button className="button" disabled={!!goal||!round} onClick={()=>save({seed,length,round,
        cells:current.map(r=>fmt(r.result.meanReturn,3)+" · "+pct(r.result.settled))})}>保留评估摘要</button>
    </div>
    {selected && <>
      <div className="kn-switch ga-switch">
        <button aria-pressed={locked} onClick={()=>lock(true)}>首批梯度</button>
        <button aria-pressed={!locked} onClick={()=>lock(false)}>最近梯度</button>
      </div>
      <GradientTrace updates={selected}/>
    </>}
    <div className="ga-two">
      <TimeSeries times={times} xUnit="轮" title="确定性平均回报" unit="回报" series={series(r=>r.result.meanReturn)}/>
      <TimeSeries times={times} xUnit="轮" title="确定性停稳率" unit="%" series={series(r=>100*r.result.settled)}/>
    </div>
    <p className="kn-note">固定 γ = {policyDefaults.gamma}，不归一化优势。策略梯度按列数平均，外层折扣按任务步号计算；价值梯度按有效步数平均。曲线和摘要固定为无扰动评估。相同轮数下不同采集长度的实际步数不同。</p>
    {!!saved.length && <div className="kn-scroll"><table aria-label="多种子摘要">
      <thead><tr><th>种子 · 协议 · 轮数</th>{lambdas.map(l=><th key={l}>λ {l} · 回报 / 停稳率</th>)}</tr></thead>
      <tbody>{saved.map((s,i)=><tr key={i}><th>{s.seed} · {s.length?"B "+s.length:"A"} · {s.round}</th>
        {s.cells.map((c,j)=><td key={j}>{c}</td>)}</tr>)}</tbody>
    </table></div>}
    {!!round && !goal && <div className="kn-row">
      <span>已记录 {history.length} 个检查点，含初始化策略。</span>
      <Jump to="replay">选择检查点并回放 →</Jump>
    </div>}
  </section>;
}

// 回放与评估表使用同一个折扣。判断只针对当前初态，保留到显示精度后再比较。
function CompareReturn({a,b}:{a:Trace;b:Trace}) {
  const score=({frames}:Trace)=>fmt(returns(frames,defaults.gamma)[0],4);
  const outcome=({frames}:Trace)=>metrics(frames).settled?"停稳":"未停稳";
  const left=score(a), right=score(b);
  return <Prediction prompt="只比较当前初态，两条轨迹的折扣回报哪条更高？（保留四位小数）"
    options={["A 较高","B 较高","两者相同"]} correct={+left>+right?0:+left<+right?1:2}
    result={<>A（{a.name}）{left}，{outcome(a)}；B（{b.name}）{right}，{outcome(b)}。
      上表按全部初态取平均，停稳另按末段角差和速度判定。</>}/>;
}

export function GaeReplay({session}:Session) {
  const {history,round,goal,pause,version}=session;
  if (goal) return <div className="kn-row panel kn-analysis">
    <p>五组正在采集训练（{round} / {goal} 轮）。暂停后可回放最新的完整检查点。</p>
    <button className="button" onClick={pause}>暂停并查看回放</button>
  </div>;
  return <>
    {!round && <div className="kn-row q-start">
      当前是第 0 轮。五组 Actor 的初始参数相同，尚未使用各组的 λ 更新。
      <Jump to="train">前往五组训练 →</Jump>
    </div>}
    <JointReplay key={version} history={history} section="08" pair={[lambdas.indexOf(defaultLambda),0]}>
      {(a,b)=><CompareReturn a={a} b={b}/>}
    </JointReplay>
  </>;
}
