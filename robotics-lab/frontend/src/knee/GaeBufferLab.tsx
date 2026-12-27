// 第 11 课采集工作台：按时间追加环境观测，逆序显示优势，原始记录与诊断副本分离。
import { useEffect, useState } from "react";
import { fmt, Slider } from "./Controls";
import { defaultLambda } from "./gae";
import { demoStarts, faults, RolloutBuffer, scoreBuffer, type Cell, type Edit, type Fault } from "./gaeBuffer";
import type { ReferenceData } from "./gaeProbe";
import type { State } from "./model";
import { policyDefaults } from "./policyGradient";

const height=8;
function create(data:ReferenceData,fill:boolean) {
  const starts=demoStarts();
  const buffer=new RolloutBuffer(policyDefaults.seed,data.gamma,starts.length,starts);
  return {buffer,grid:buffer.collect(data.params,fill ? height : 0)};
}
function event(cell:Cell,last:boolean) {
  const {frame}=cell.row;
  return frame.terminated?"越界":frame.truncated?"任务结束":cell.timeout?"提前重置":last?"批尾":"继续";
}
function state(s:State) {
  return [s.q,s.dq,s.prev].map(x=>fmt(x,4)).join(" / ");
}
const modes=["即时奖励","旧价值","TD 误差","优势","价值目标"] as const;

export function GaeBufferLab({data}:{data:ReferenceData}) {
  const [{buffer,grid},record]=useState(()=>create(data,true));
  const [cursor,choose]=useState({t:3,env:3});
  const [edit,modify]=useState<Edit>();
  const [fault,inject]=useState<Fault>("none");
  const [lambda,setLambda]=useState(defaultLambda);
  const [running,play]=useState(false);
  const [depth,back]=useState(height);
  const [mode,read]=useState(3);
  const full=grid.length===height;
  const {params,snapshots,gamma,updated}=data;
  const critic=snapshots.at(-1)!;
  function next() {
    if (full) return;
    const line=buffer.tick(params);
    record({buffer,grid:[...grid,line]});
    choose({t:grid.length,env:cursor.env});
    back(0);
    if (grid.length+1===height) play(false);
  }
  useEffect(()=>{
    if (!running || full) return;
    const timer=setTimeout(next,350);
    return ()=>clearTimeout(timer);
  });
  function reset(fill:boolean) {
    play(false); record(create(data,fill)); choose({t:0,env:0}); modify(undefined);
    back(fill?height:0); inject("none");
  }

  const {t,env}=cursor;
  const cell=grid[t]?.[env];
  const original=grid.length ? scoreBuffer(grid,critic,gamma,lambda) : [];
  const correct=edit ? scoreBuffer(grid,critic,gamma,lambda,"none",edit) : original;
  const trial=fault==="none" ? correct : scoreBuffer(grid,critic,gamma,lambda,fault,edit,updated);
  const result=trial[t]?.[env];
  const ready=(i:number)=>full && i>=height-depth;
  const mismatch=(i:number,j:number)=>trial[i][j].advantage-correct[i][j].advantage;
  const changed=(i:number,j:number)=>correct[i][j].advantage-original[i][j].advantage;
  const count=(difference:(i:number,j:number)=>number)=>grid.reduce((s,line,i)=>s+
    line.filter((_,j)=>Math.abs(difference(i,j))>1e-8).length,0);

  return <>
    <section className="kn-analysis panel">
      <div className="kn-row"><h3>05　多环境采集 · 时间 × 环境</h3>
        <span role="status">已采 {grid.length} / {height} 行　逆推 {depth} / {height} 行</span></div>
      <p>四列是独立单膝仿真。环境 1 从接近上限处起步，环境 2 从任务第 96 步起步，环境 3 在第 4 步后提前重置。
        初始展示完整批次。清空后从第一行采集，满批后从下往上计算。</p>
      <div className="kn-row">
        <button className="button" onClick={()=>reset(false)}>清空采集</button>
        <button className="button" disabled={full||running} onClick={next}>采集一行</button>
        <button className="button" disabled={full} onClick={()=>play(!running)}>{running?"暂停采集":"连续采集"}</button>
        <button className="button" disabled={!full} onClick={()=>back(0)}>清除递推</button>
        <button className="button" disabled={!full||depth===height} onClick={()=>{
          back(depth+1);choose({t:height-depth-1,env});read(3);
        }}>逆推一行</button>
        <button className="button" onClick={()=>{if(!full) reset(true); else back(height);}}>显示完整批次</button>
      </div>
      <div className="kn-row">
        <label>单元读数　<select value={mode} onChange={e=>read(+e.target.value)}>
          {modes.map((m,i)=><option key={i} value={i}>{m}</option>)}</select></label>
        <span>冻结 MC 网络 · 单训 100 轮　λ = {lambda}　{faults[fault]}</span>
      </div>
      <div className="kn-scroll"><table className="ga-grid" aria-label="多环境采集矩阵">
        <thead><tr><th>批内行</th>{Array.from({length:buffer.count},(_,j)=><th key={j}>环境 {j}</th>)}</tr></thead>
        <tbody>{Array.from({length:height},(_,i)=><tr key={i}><th>{i+1}</th>
          {Array.from({length:buffer.count},(_,j)=>{
            const c=grid[i]?.[j];
            if(!c) return <td key={j}>待采集</td>;
            const s=trial[i][j], tag=event(c,i===height-1);
            const display=[s.reward,s.value,s.delta,s.advantage,s.target][mode];
            return <td key={j}><button aria-label={"第 "+(i+1)+" 行环境 "+j} aria-pressed={i===t&&j===env}
              data-event={!!c.reset} data-wrong={ready(i)&&Math.abs(mismatch(i,j))>1e-8}
              onClick={()=>choose({t:i,env:j})}>
              <span>回合 {c.episode} · 步 {c.row.frame.step}　{tag}</span>
              <strong>{mode<3||ready(i)?fmt(display,3):"待递推"}</strong>
              {ready(i) && Math.abs(changed(i,j))>1e-8 && <em>奖励影响</em>}
            </button></td>;
          })}</tr>)}</tbody>
      </table></div>
      {cell && <div className="kn-math">
        <b>第 {t+1} 行 · 环境 {env} · {event(cell,t===height-1)}　角度 / 速度 / 上一力矩（rad、rad/s、N·m）</b>
        <span>动作前 {state(cell.row.frame.before)} → 动作后 {state(cell.row.frame.after)}</span>
        {cell.reset && <span>重置后的新初态 {state(cell.reset)}，与上面的后继分开存储。</span>}
        <span>u = {fmt(cell.row.u,5)}，力矩 {fmt(cell.row.frame.torque,4)} N·m，采集时 ln π = {fmt(cell.oldLog,5)}</span>
        <span>原奖励 {fmt(cell.row.frame.reward,5)}，旧 V = {fmt(original[t][env].value,5)}，有效后继 V′ = {fmt(original[t][env].next,5)}</span>
        <span>正确掩码 b = {+original[t][env].bootstrap}，c = {full?+original[t][env].carry:"待满批确认"}</span>
        {ready(t) && <span>试算掩码 b = {+result.bootstrap}，c = {+result.carry}　试算奖励 {fmt(result.reward,5)}，V = {fmt(result.value,5)}，有效 V′ = {fmt(result.bootstrap?result.next:0,5)}</span>}
        {ready(t) && <b>当前试算 Â = δ + γλc Â′ = {fmt(result.delta,5)} + ({fmt(result.tail,5)}) ≈ {fmt(result.advantage,5)}　R̂ = {fmt(result.target,5)}</b>}
      </div>}
      {full && depth===height && <details className="ga-details">
        <summary>递推后展平 · 查看 {height*buffer.count} 个样本的对应关系</summary>
        <p>按行排列，每行从环境 0 开始。索引 =（批内行号 − 1）× 环境数 + 环境编号。此处展示当前试算，不写入训练集。</p>
        <div className="kn-scroll ga-table"><table aria-label="展平后的样本">
          <thead><tr><th>索引</th><th>行</th><th>环境</th><th>回合</th><th>步号</th><th>u</th>
            <th>旧 ln π</th><th>Â</th><th>R̂</th></tr></thead>
          <tbody>{grid.flatMap((line,i)=>line.map((c,j)=><tr key={i*buffer.count+j} data-selected={t===i&&env===j}>
            <th>{i*buffer.count+j}</th><td>{i+1}</td><td>{j}</td><td>{c.episode}</td><td>{c.row.frame.step}</td>
            <td>{fmt(c.row.u,4)}</td><td>{fmt(c.oldLog,4)}</td><td>{fmt(trial[i][j].advantage,4)}</td>
            <td>{fmt(trial[i][j].target,4)}</td></tr>))}</tbody>
        </table></div>
      </details>}
    </section>
    <section className="kn-analysis panel">
      <h3>06　逆序递推与故障定位</h3>
      {!full || depth<height ? <p>完成采集与逆推，或点击「显示完整批次」后再检查传播范围。</p> : <>
        <p>在上方选择一格，给该格的奖励加一个偏移。青色标记显示正确算法下受影响的位置，红色显示当前故障造成的优势偏差。试算只使用副本。</p>
        <div className="ga-two">
          <Slider label="矩阵混合系数 λ" min={0} max={1} step={.05} value={lambda} onChange={setLambda}/>
          <Slider label={"第 "+(t+1)+" 行环境 "+env+" · 奖励偏移"} min={-10} max={10} step={1}
            value={edit?.env===env && edit.t===t ? edit.offset : 0} onChange={offset=>modify({t,env,offset})}/>
        </div>
        <div className="kn-row">
          <label>注入故障　<select value={fault} onChange={e=>inject(e.target.value as Fault)}>
            {Object.entries(faults).map(([id,title])=><option key={id} value={id}>{title}</option>)}</select></label>
          <button className="button" onClick={()=>{
            const i=grid.findIndex(line=>line.some(c=>c.timeout));
            const j=grid[i].findIndex(c=>c.timeout);
            choose({t:i,env:j});modify({t:i+1,env:j,offset:5});inject("leak");
          }}>检验重置后奖励 +5</button>
          <button className="button" onClick={()=>{inject("none");modify(undefined);}}>清除故障与偏移</button>
        </div>
        <div className="kn-costs">
          <div>正确传播影响<strong>{count(changed)} 格</strong></div>
          <div>故障偏差<strong>{count(mismatch)} 格</strong></div>
          <div>所选格 · 正确 Â<strong>{fmt(correct[t][env].advantage,4)}</strong></div>
          <div>试算 − 正确<strong>{fmt(mismatch(t,env),4)}</strong></div>
        </div>
        <p className="kn-callout">{edit ? "改动第 "+(edit.t+1)+" 行环境 "+edit.env+"，奖励偏移 "+edit.offset+"。" : "尚未修改奖励。"}
          {fault==="zero"?"只因采样结束就舍弃后继，会漏掉尚未完成任务的未来价值。":
          fault==="reset"?"环境 3 的提前重置需要原后继。使用新初态会改变本回合的估值。":
          fault==="leak"?"提前重置之前的优势不应受新回合奖励影响。错误递推仍把新回合的整段优势加了进来。":
          fault==="flat"?"按行展平后，相邻记录可能来自另一个环境。正确做法是逐列逆推后再展平。":
          fault==="updated"?"试算用第 101 轮网络替代第 100 轮旧快照。动作和奖励未变，价值及评分可能改变。":
          "任务结束 b = c = 0；批尾或外部提前重置 b = 1、c = 0；同回合内连续采样 b = c = 1。"}</p>
      </>}
    </section>
  </>;
}
