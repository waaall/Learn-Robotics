// 第 10 课前两项实验：对齐起点、时刻和观测，比较两类条件均值。
import { useEffect, useMemo, useState } from "react";
import { TimeSeries } from "../timeseries";
import { Branches, branchSeed, type Estimates } from "./branches";
import { fmt, Slider } from "./Controls";
import { knee, step, torques } from "./model";
import type { PolicyStep } from "./policyGradient";

export function Paths({ group, path, at, choose }: {
  group: PolicyStep[][]; path: number; at: number; choose: (i:number)=>void;
}) {
  // 用同一纵轴展开展示四条轨迹，圆点取动作前读数。
  const values = group.map(rows=>rows.map(r=>r.frame.before.q));
  const low = Math.min(knee.goal,...values.flat()), high = Math.max(knee.goal,...values.flat());
  const pad = (high-low)*0.12;
  const lo = Math.min(low,knee.goal-pad), hi = Math.max(high,knee.goal+pad);
  const x = (t:number)=>50+388*t/(knee.steps-1);
  const y = (q:number)=>15+130*(hi-q)/(hi-lo);
  return <figure className="ac-plot">
    <figcaption>动作前角度 / rad　<span className="kn-a">● 轨迹 {path+1}</span>　<span className="kn-b">┄ 目标</span></figcaption>
    <svg viewBox="0 0 450 175" role="img" aria-label="同一起点的角度轨迹">
      {[hi,knee.goal,lo].map((q,i)=><g key={i}>
        <text x="41" y={y(q)+4} textAnchor="end">{fmt(q,2)}</text>
        <path d={"M50 "+y(q)+"H438"} stroke={i===1?"var(--b)":"var(--line)"} strokeDasharray={i===1?"4 3":""}/>
      </g>)}
      <path d={"M"+x(at)+" 9V151"} stroke="var(--muted)" strokeDasharray="3 4"/>
      {values.map((_,i)=>(i+path+1)%group.length).map(i=><g key={i} onClick={()=>choose(i)}
        style={{cursor:"pointer"}} color={i===path?"var(--a)":"#91a5b8"}>
        <polyline points={values[i].map((q,t)=>x(t)+","+y(q)).join(" ")} fill="none" stroke="currentColor"
          strokeWidth={i===path?2.6:1.3}/>
        {values[i][at]!==undefined && <circle cx={x(at)} cy={y(values[i][at])} r="4" stroke="white" fill="currentColor"/>}
      </g>)}
      <text x="50" y="167">第 1 步</text><text x="438" textAnchor="end" y="167">第 {knee.steps} 步</text>
    </svg>
  </figure>;
}

function Histogram({ result }: { result: Estimates }) {
  const series = [result.v.values,result.q.values];
  const low = Math.min(...series.flat()), high = Math.max(...series.flat());
  const bins = 24, span = high-low || 1;
  const counts = series.map(values=>{
    const array = Array<number>(bins).fill(0);
    for (const v of values) array[Math.min(bins-1,Math.floor((v-low)*bins/span))]++;
    return array;
  });
  const max = Math.max(...counts.flat());
  return <figure className="ac-plot">
    <figcaption>回报分布 / 次　<span className="kn-a">■ 首步采样</span>　<span className="kn-b">■ 首步固定</span></figcaption>
    <svg viewBox="0 0 450 175" role="img" aria-label="两种首步条件的回报直方图">
      <text x="32" y="20" textAnchor="end">{max}</text>
      <path d="M40 16H436M40 145H436" stroke="var(--line)"/>
      {counts.map((group,i)=>group.map((n,j)=>{
        const height = 129*n/max;
        return <rect key={j} x={40+(j+i*0.45)*396/bins} y={145-height} width={396/bins*0.45}
          height={height} fill={i?"var(--b)":"var(--a)"}><title>{n} 次</title></rect>;
      }))}
      <text x="40" y="167">{fmt(low,2)}</text><text x="436" textAnchor="end" y="167">{fmt(low+span,2)}</text>
    </svg>
  </figure>;
}

export function useBranches(params: Float64Array, row: PolicyStep, gamma: number, torque: number, seed: number, n: number) {
  const job = useMemo(()=>({params,row,gamma,torque,seed,n}),[params,row,gamma,torque,seed,n]);
  const [done,finish] = useState<{job: typeof job; data: Estimates}>();
  useEffect(()=>{
    const sim = new Branches(params,row,gamma,torque,seed);
    let count = 0;
    // 大样本分片执行。切换状态后立即停止旧试验，防止结果串行覆盖。
    function advance() {
      const size = Math.min(count<128?32:256,n-count);
      sim.advance(size);
      count += size;
      if (count<n) timer = setTimeout(advance,0);
      else finish({job,data:sim.result()});
    }
    let timer = setTimeout(advance,0);
    return ()=>clearTimeout(timer);
  },[job]);
  return done?.job===job ? done.data : undefined;
}

export function BranchLab({ row, n, setN, seed, setSeed, torque, adjust, result }: {
  row: PolicyStep; n: number; setN: (n:number)=>void; seed:number; setSeed: (n:number)=>void;
  torque?: number; adjust:(v?:number)=>void; result?: Estimates;
}) {
  const frame = row.frame, command = torque ?? frame.torque;
  const after = step(frame.before,command,frame.step-1);
  const [curve,showCurve] = useState(false);
  const stat = (v:number|null)=>v===null?"需多对样本":fmt(v,4);
  return <section className="panel kn-analysis">
    <h3>02　固定当前状态，分别估计 V、Q 与优势 A</h3>
    <p>从第 {frame.step} 步动作前的同一状态重复仿真。青色组从首步开始按策略采样，橙色组只固定首步力矩。
      从下一步起，两组共用同一列标准噪声，各自按新状态计算动作。</p>
    <div className="kn-row">
      <label>分支对数　<select value={n} onChange={e=>setN(+e.target.value)}>
        {[1,10,100,1000,4096].map(v=><option key={v}>{v}</option>)}</select></label>
      <label>分支种子　<select value={seed} onChange={e=>setSeed(+e.target.value)}>
        {[0,1,2].map(v=><option key={v}>{branchSeed+v}</option>)}</select></label>
      <button className="button" onClick={()=>adjust()} disabled={torque===undefined}>恢复原动作</button>
    </div>
    <Slider label="Q 分支首步力矩" unit="N·m" value={command} onChange={adjust} step={0.01} min={-knee.limit} max={knee.limit}/>
    <p className="kn-note">{torque===undefined?"原动作":"替换动作"} {fmt(command,5)} N·m → 角度 {fmt(after.after.q,5)} rad，
      角速度 {fmt(after.after.dq,5)} rad/s，即时奖励 {fmt(after.reward,4)}。只改变本节 Q 分支，原记录保持不变。</p>
    {!result ? <p className="ac-pending" role="status">正在仿真 {n} 对分支…</p> : <>
      <div className="kn-costs">
        <div>策略均值 V̂<strong>{fmt(result.v.mean,4)}</strong></div>
        <div>固定首步 Q̂<strong>{fmt(result.q.mean,4)}</strong></div>
        <div>优势 Q̂ − V̂<strong>{fmt(result.a.mean,4)}</strong></div>
        <div>配对标准误<strong>{stat(result.a.se)}</strong></div>
      </div>
      <div className="ac-two">
        <Histogram result={result}/>
        <div>
          <div className="kn-switch ac-switch">
            <button aria-pressed={!curve} onClick={()=>showCurve(false)}>均值收敛</button>
            <button aria-pressed={curve} onClick={()=>showCurve(true)}>首步力矩扫描</button>
          </div>
          {curve ? <TimeSeries title={"配对优势 · 前 "+result.count+" 对"} unit="回报" xUnit="N·m" times={torques}
            series={[{name:"Q̂ − V̂",values:result.curve},{name:"零线",values:torques.map(()=>0)}]}/> :
            n===1 ? <p>增加分支对数后查看累计平均。单对样本无法估计标准误。</p> :
            <TimeSeries title="累计均值" unit="回报" xUnit="对" times={result.v.running.map((_,i)=>i+1)}
              series={[{name:"V̂",values:result.v.running},{name:"Q̂",values:result.q.running}]}/>}
        </div>
      </div>
      <p>{n>1 ? "两组回报的样本标准差分别为 "+stat(result.v.sd)+"、"+stat(result.q.sd)+"。" : "单对样本无法估计标准差。"}对每对先相减，再用差值的标准差除以 √{n}，
        得到优势均值的标准误。扫描在 {torques.length} 个力矩位置取样，连线仅用于比较。两端取执行器极限，连续策略无需恰好抽到这些力矩。</p>
      <p className="kn-callout">原轨迹 G − V̂ = {fmt(row.future-result.v.mean,4)}，包含这一次后续采样的影响。
        {torque===undefined ? "同一动作" : "替换动作"}的配对平均优势为 {fmt(result.a.mean,4)}。
        {n<10?"增加样本量再比较符号。":"换一个分支种子，检查差值相对抽样波动的大小。"}</p>
    </>}
  </section>;
}
