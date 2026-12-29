// 第 11 课前四项：真实记录上的多步展开、加权与重复抽样。所有试算均不修改训练器。
import { useEffect, useState } from "react";
import { fmt, pct, Slider } from "./Controls";
import { defaultAction, expansion, lambdas, signal } from "./gae";
import { GaeUnit, Jump, Prediction } from "./GaeGuide";
import { fitRounds, probe, referencePairs, type ReferenceData, type RepeatedScores } from "./gaeProbe";
import { period } from "./model";

const signed=(x:number)=> (x>0?"+":"")+fmt(x,3);
type Terms=ReturnType<typeof expansion>["terms"];

function Horizon({terms,n,select}:{terms:Terms;n:number;select:(n:number)=>void}) {
  const bars=terms.slice(0,10);
  const scale=Math.max(0.001,...bars.map(b=>Math.abs(b.nStep)));
  return <figure className="ga-horizon">
    <figcaption>多步优势　<span className="kn-a">▲ 正评分</span>　<span className="kn-b">▼ 负评分</span></figcaption>
    <div className="ga-bars">
      {bars.map(({nStep:a},i)=>{
        const height=Math.abs(a)/scale*35;
        return <button key={i} aria-label={"展开 "+(i+1)+" 步"} aria-pressed={n===i+1} onClick={()=>select(i+1)}
          style={{color:a>=0?"var(--a)":"var(--b)"}}>
          <i style={{height:height+"%",top:(a<0?50:50-height)+"%"}}/>
          <b style={{top:(a<0?51+height:39-height)+"%"}}>{signed(a)}</b><span>{i+1}</span>
        </button>;
      })}
    </div>
    <small>横轴为评价步数 n。点击柱形，下方显示对应的奖励和与估值。</small>
  </figure>;
}

function WeightTable({terms}:{terms:Terms}) {
  return <div className="kn-scroll ga-table"><table aria-label="多步加权明细">
    <thead><tr><th>n</th><th>多步优势</th><th>混合权重</th><th>加权优势</th><th>TD 误差</th><th>加权 δ</th><th>δ 累计</th></tr></thead>
    <tbody>{terms.map((s,i)=><tr key={i}>
      <th>{i+1}</th><td>{fmt(s.nStep,4)}</td><td>{fmt(s.weight*100,3)}%</td><td>{fmt(s.nStep*s.weight,5)}</td>
      <td>{fmt(s.delta,4)}</td><td>{fmt(s.contribution,5)}</td><td>{fmt(s.weighted,5)}</td>
    </tr>)}</tbody>
  </table></div>;
}

type Report={mean:number;se:number;rows:ReturnType<RepeatedScores["result"]>};
function Statistics({data,at,model,setModel,lambda,single}:{
  data:ReferenceData;at:number;model:number;setModel:(i:number)=>void;lambda:number;single:number;
}) {
  const [n,count]=useState(1024);
  const [request,start]=useState<{at:number;model:number;n:number}>();
  const [report,show]=useState<Report>();
  const [percent,progress]=useState(0);
  const active=request?.at===at && request.model===model && request.n===n;
  useEffect(()=>{
    if (!request || !active) return;
    const {pairs,scores}=probe(data,at,model);
    let i=0;
    // 配对参考和误差样本使用独立随机流；切换记录时取消旧计算。
    function advance() {
      const end=Math.min(i+(i<128?32:128),referencePairs);
      pairs.advance(end-i);
      if (i<n) scores.advance(Math.min(end,n)-i);
      i=end;
      progress(Math.round(100*i/referencePairs));
      if (i<referencePairs) timer=setTimeout(advance,0);
      else {
        const {mean,se}=pairs.result().a;
        show({mean,se:se!,rows:scores.result(mean)});
      }
    }
    let timer=setTimeout(advance,0);
    return ()=>clearTimeout(timer);
  },[request,active,data,at,model,n]);
  const busy=active && !report;
  return <section className="kn-analysis panel">
    <div className="kn-row">
      <h3>04　固定动作后的偏差与方差</h3>
      <Jump to="horizon">更换起始动作 →</Jump>
    </div>
    <p>固定第 {at+1} 步动作前状态和原动作，只改变后续随机样本。另用 {referencePairs} 对分支估计优势作为参照。
      建议先用 100 轮 Critic，再切换至未训练网络，检查评分的波动与系统偏移。</p>
    <div className="kn-row">
      <label>单训检查点　<select value={model} onChange={e=>setModel(+e.target.value)}>
        {fitRounds.map((r,i)=><option key={i} value={i}>{r} 轮</option>)}</select></label>
      <label>重复采样数　<select value={n} onChange={e=>count(+e.target.value)}>
        {[16,128,1024,4096].map(k=><option key={k}>{k}</option>)}</select></label>
      <button className="button primary" disabled={busy} onClick={()=>{
        show(undefined); progress(0); start({at,model,n});
      }}>{busy?"采样中 "+percent+"%":"运行偏差与方差实验"}</button>
    </div>
    <Prediction prompt="固定首步后，λ = 0 的评分会随后续动作的随机采样而波动吗？"
      options={["会波动","保持不变"]} correct={1}
      result={<>本课动力学确定，固定首步和 Critic 后，单步 TD 误差固定。对照 λ = 0 这一行，检查标准差和均值偏移。</>}/>
    {active && report && <>
      <div className="kn-callout">分支优势估计 <b>{signed(report.mean)}</b>，配对标准误 {fmt(report.se,4)}。五组 λ 复用相同的后续动作样本。</div>
      <div className="kn-scroll"><table aria-label="重复采样误差">
        <thead><tr><th>λ</th><th>均值</th><th>样本标准差</th><th>均值 − 参考</th><th>偏差²</th><th>经验方差</th><th>参考 MSE</th></tr></thead>
        <tbody>{report.rows.map(r=><tr key={r.lambda} data-selected={lambda===r.lambda}><th>{r.lambda}</th>
          {[r.mean,r.sd!,r.bias,r.bias**2,r.variance,r.mse].map((v,i)=><td key={i}>{fmt(v,4)}</td>)}</tr>)}</tbody>
      </table></div>
      <p>样本标准差的方差分母为 N−1；为了逐项验证 MSE = 偏差² + 经验方差，后三列统一按 N 条样本取平均。
        分支均值本身有抽样误差。这里固定了首步，确定性动力学下单步 TD 无后续采样波动，但仍可能有估值误差。</p>
    </>}
    <p className="kn-note">实验 03 的原轨迹从第 {at+1} 步算至任务结束，λ = {lambda} 时单次评分为 {signed(single)}。
      本实验固定比较 λ = {lambdas.join("、")}，衡量动作评分误差，未测量策略梯度偏差。切换检查点同时影响 01–04。</p>
  </section>;
}

function Decay({lambda,gamma}:{lambda:number;gamma:number}) {
  const [hz,setHz]=useState(1/period);
  const [discount,set]=useState(gamma);
  const steps=Math.round(0.4*hz);
  return <details className="ga-details">
    <summary>工程对照 · 同样经过 0.4 秒，后续误差还占多大权重</summary>
    <div className="kn-row">
      <label>折扣 γ　<select value={discount} onChange={e=>set(+e.target.value)}>
        {[gamma,0.99].map(v=><option key={v}>{v}</option>)}</select></label>
      <label>决策频率　<select value={hz} onChange={e=>setHz(+e.target.value)}>
        {[50,100].map(v=><option key={v} value={v}>{v} Hz</option>)}</select></label>
      <b>({discount} × {lambda})^{steps} ≈ {pct((discount*lambda)**steps)}</b>
    </div>
    <p>只换算系数。实际记录的频率为 {1/period} Hz，折扣为 {gamma}。若采集段没有覆盖这么多步，该项不会显式进入本次递推。</p>
  </details>;
}

export function GaeTrace({data,lambda,adjust}:{data:ReferenceData;lambda:number;adjust:(x:number)=>void}) {
  const {path,gamma,snapshots}=data;
  const [at,seek]=useState(defaultAction-1), [length,select]=useState(3);
  const [model,setModel]=useState(snapshots.length-1);
  const items=path.slice(at).map((r,i)=>signal(r.frame,snapshots[model],i+at+1<path.length));
  const all=expansion(items,gamma,lambda);
  const n=Math.min(length,items.length);
  const {terms,mixture,weighted,reverse}=expansion(items.slice(0,n),gamma,lambda);
  const f=path[at].frame, last=terms[n-1], value=items[0].value;
  const error=Math.max(Math.abs(weighted-mixture),Math.abs(weighted-reverse[0].advantage));
  // 后两步仍能调整同一段的长度，跳回第一步只更换记录，不复制数据。
  const segment=<div className="kn-row ga-segment">
    <span>第 {f.step} 步起 · Critic 单训 {fitRounds[model]} 轮</span>
    <Slider label="片段长度 n" min={1} max={items.length} step={1} value={n} onChange={select}/>
    <Jump to="horizon">更换起点或检查点 →</Jump>
  </div>;
  return <>
    <GaeUnit id="horizon"><section className="kn-analysis panel">
      <div className="kn-row"><h3>01　同一动作，评分随评价步数变化</h3>
        <label>第 10 课 MC Critic　<select value={model} onChange={e=>setModel(+e.target.value)}>
          {fitRounds.map((r,i)=><option key={i} value={i}>单训 {r} 轮</option>)}</select></label>
      </div>
      <div className="ga-two">
        <Horizon terms={all.terms} n={n} select={select}/>
        <div className="ga-controls">
          <p>首批第 1 组轨迹 1 · 第 {f.step} 步施加 {signed(f.torque)} N·m，角速度从 {fmt(f.before.dq,4)}
            变为 {fmt(f.after.dq,4)} rad/s。固定这次动作，逐步加入后面的真实奖励。</p>
          <Slider label="起始动作步号" min={1} max={path.length} step={1} value={at+1} onChange={t=>seek(t-1)}/>
          <Slider label="评价步数 n" min={1} max={items.length} step={1} value={n} onChange={select}/>
          <div className="kn-row">
            <button className="button" onClick={()=>{seek(defaultAction-1);select(3);setModel(snapshots.length-1);}}>复现第 {defaultAction} 步</button>
            <button className="button" onClick={()=>select(items.length)}>展开至任务结束</button>
          </div>
        </div>
      </div>
      <div className="kn-costs">
        <div>折扣奖励和<strong>{fmt(last.sum,4)}</strong></div>
        <div>折扣后继估值<strong>{fmt(last.bootstrap,4)}</strong></div>
        <div>当前估值<strong>{fmt(value,4)}</strong></div>
        <div>{n} 步优势<strong>{signed(last.nStep)}</strong></div>
      </div>
      {n>1 && <Prediction key={[at,model,n].join(":")}
        prompt={"从 "+(n-1)+" 步扩展到 "+n+" 步，判断新增的第 "+(at+n)+" 步 TD 误差的符号。"}
        options={["正","负","零"]} correct={last.delta>0?0:last.delta<0?1:2}
        result={<>TD 误差为 {signed(last.delta)}，折扣后为 {signed(gamma**(n-1)*last.delta)}。
          多步优势从 {signed(terms[n-2].nStep)} 变为 {signed(last.nStep)}。首步动作未变。</>}/>}
      <p className="kn-note">图中显示前几种长度，未按 λ 混合。滑块可覆盖余下全部 {items.length} 步。这里只读第 09 课初始 Actor 的采样记录。</p>
    </section></GaeUnit>
    <GaeUnit id="expand"><section className="kn-analysis panel">
      <div className="kn-row">
        <h3>02　展开 {n} 步回报，核对抵消项</h3>
        <button className="button" onClick={()=>select(items.length)}>延长至任务结束</button>
      </div>
      {segment}
      <p>同一行的加权 TD 误差 = 折扣奖励 + 后继项 − 当前项。上一行的后继项与下一行的当前项绝对值相同、符号相反。滚动至末行，观察最后保留的后继项。</p>
      <div className="kn-scroll ga-table"><table aria-label="多步抵消过程">
        <thead><tr><th>步号</th><th>力矩 / N·m</th><th>奖励</th><th>γᵏ r</th><th>−γᵏ V</th><th>+γᵏ⁺¹ V′</th><th>γᵏ δ</th><th>累计优势</th></tr></thead>
        <tbody>{terms.map((s,k)=><tr key={k}>
          <th>{at+k+1}</th><td>{fmt(path[at+k].frame.torque)}</td><td>{fmt(items[k].reward)}</td>
          <td>{fmt(s.reward,4)}</td><td className={k?"ga-cancel":""}>{fmt(-(gamma**k)*items[k].value,4)}</td>
          <td className={k<n-1?"ga-cancel":""}>{fmt(s.bootstrap,4)}</td>
          <td>{fmt(gamma**k*s.delta,4)}</td><td>{signed(s.nStep)}</td>
        </tr>)}</tbody>
      </table></div>
      <div className="kn-math">
        <span>奖励和 + 末项 − 起始估值 = {fmt(last.sum,5)} + ({fmt(last.bootstrap,5)}) − ({fmt(value,5)})</span>
        <b>多步优势 {fmt(last.nStep,6)} · 直接累加 γᵏ δ 得 {fmt(terms.reduce((a,s,k)=>a+gamma**k*s.delta,0),6)}</b>
      </div>
      <p>{n===items.length?"到达任务末步，后继置零，结果为原回报减起始估值。":"当前片段未结束任务，最后一次转移仍保留后继估值。"}划线标出成对抵消的项。</p>
    </section></GaeUnit>
    <GaeUnit id="mix"><section className="kn-analysis panel">
      <h3>03　从多步加权到广义优势估计</h3>
      {segment}
      <div className="ga-two">
        <Slider label="混合系数 λ" min={0} max={1} step={0.01} value={lambda} onChange={adjust}/>
        <div className="kn-switch ga-switch">{lambdas.map(l=><button key={l} aria-pressed={l===lambda} onClick={()=>adjust(l)}>λ {l}</button>)}</div>
      </div>
      <div className="kn-row">
        <span>γλ = {fmt(gamma*lambda,4)}</span>
        <button className="button" disabled={items.length<5} onClick={()=>{select(5);adjust(.8);}}>五步权重示例</button>
        <button className="button" onClick={()=>select(items.length)}>使用全部剩余步</button>
      </div>
      <Prediction key={[at,n,model].join(":")} prompt="若设 λ = 1，本段最长估计还要保留末步后继估值吗？"
        options={["保留后继估值","末项置零"]} correct={items[n-1].bootstrap?0:1}
        trial={{value:lambda, target:1, action:"设为 λ = 1 验证", apply:adjust}}
        result={<>第 {at+n} 步{items[n-1].bootstrap?"仅结束当前片段，任务仍在继续":"已结束本次任务"}。
          折扣后的后继项为 {fmt(last.bootstrap,5)}，加权优势 {fmt(mixture,6)} 与最长估计 {fmt(last.nStep,6)} 一致。</>}/>
      <div className="ga-weights" aria-label="多步混合权重">{terms.map((s,i)=><span key={i}
        title={(i+1)+" 步："+pct(s.weight)} style={{width:(100*s.weight)+"%"}}>{s.weight>=.14?pct(s.weight):""}</span>)}</div>
      <WeightTable terms={terms}/>
      <div className="kn-math">
        <span>混合权重和 = {fmt(terms.reduce((a,s)=>a+s.weight,0),6)}，最后一项 λ^{n-1} = {fmt(last.weight,6)}</span>
        <b>多步加权 {fmt(mixture,6)}　逐项求和 {fmt(weighted,6)}　逆序递推 {fmt(reverse[0].advantage,6)}</b>
        <span>最大绝对差 {error.toExponential(2)}　目标 R̂ = V + Â = {fmt(reverse[0].target,6)}</span>
      </div>
      <p>若使用全部 {items.length} 步，当前 λ 的评分为 {fmt(all.weighted,5)}。λ = 0 只保留首项；λ = 1 保留当前片段的最长估计。</p>
      <div className="kn-row">
        <Decay gamma={gamma} lambda={lambda}/>
        <Jump to="diagnose">到实验 06 对比矩阵 λ →</Jump>
      </div>
    </section></GaeUnit>
    <GaeUnit id="variance">
      <Statistics key={at+":"+model} data={data} at={at} model={model} setModel={setModel} lambda={lambda} single={all.weighted}/>
    </GaeUnit>
  </>;
}
