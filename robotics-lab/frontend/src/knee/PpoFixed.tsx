// 第 12 课固定批次对照：仅推进旧样本上的 Actor 更新，按更新次数保留诊断与冻结评估。
import { useState } from "react";
import { TimeSeries } from "../timeseries";
import { fmt, pct, Slider } from "./Controls";
import { RatioBins } from "./PpoPlots";
import { demoBatches, fixedSchemes, FixedComparison, frozenBatch, protocol, standardIndex } from "./ppoTraining";

function Comparison({number,reset}:{number:number;reset:(n:number)=>void}) {
  const [run]=useState(()=>new FixedComparison(frozenBatch(number)));
  const [history,save]=useState([run.initial]),[at,seek]=useState(0);
  const [selected,select]=useState(()=>standardIndex(fixedSchemes));
  // 回看历史不改变优化器状态。已有检查点只读，不重复更新。
  function go(target:number) {
    const rows=[];
    while(run.pass<target) rows.push(run.advance());
    if(rows.length) save([...history,...rows]);
    seek(target);
  }
  const records=history[at], current=records[selected];
  const times=history.map((_,i)=>i);
  const series=(read:(r:typeof current)=>number)=>records.map(({scheme},i)=>({
    name:scheme.name,values:history.map(h=>read(h[i])),
  }));
  return <section className="kn-analysis panel">
    <div className="kn-row"><h3>08　固定同一批数据，比较六种优化</h3>
      <label>冻结第　<select value={number} onChange={e=>reset(+e.target.value)}>
        {demoBatches.map(n=><option key={n}>{n}</option>)}</select>　批</label>
      <button className="button" onClick={()=>reset(number)}>重置六组</button>
    </div>
    <p>共用旧策略、Adam 历史矩和 {current.count} 条记录，固定 Critic。GAE 只走一步，其余方案重复使用整批。
      每次更新后，用当前参数重新计算同一批的诊断，并从相同初态独立评估。</p>
    <div className="kn-row">
      <button className="button primary" disabled={at>=16} onClick={()=>go(at+1)}>前进 1 次</button>
      {[protocol.passes,8,16].map(n=><button className="button" key={n} onClick={()=>go(n)}>查看第 {n} 次</button>)}
      {run.pass>0 && <Slider label="回看更新" value={at} min={0} max={run.pass} step={1} onChange={seek}/>}
    </div>
    <div className="kn-scroll"><table aria-label="六种固定批次优化">
      <thead><tr><th>方案</th><th>更新</th><th>代理损失</th><th>梯度范数</th><th>参数位移</th><th>解析 KL</th>
        <th>ρ 越界</th><th>平坦</th><th>冻结回报</th><th>RMSE / rad</th><th>停稳率</th></tr></thead>
      <tbody>{records.map((r,i)=><tr key={r.scheme.name} data-selected={i===selected}>
        <th>{r.scheme.name}</th><td>{r.updates}</td><td>{fmt(r.loss,4)}</td><td>{fmt(r.norm,4)}</td>
        <td>{fmt(r.change,5)}</td><td>{fmt(r.kl,5)}</td><td>{r.outside}</td><td>{r.flat}</td>
        <td>{fmt(r.result.meanReturn,4)}</td><td>{fmt(r.result.rmse,4)}</td><td>{pct(r.result.settled)}</td>
      </tr>)}</tbody>
    </table></div>
    <div className="kn-row">
      <label>展开方案　<select value={selected} onChange={e=>select(+e.target.value)}>
        {records.map(({scheme},i)=><option value={i} key={i}>{scheme.name}</option>)}</select></label>
      <span>当前第 {at} 次 · {current.scheme.name} 实际更新 {current.updates} 次</span>
    </div>
    <div className="pp-two">
      <RatioBins ratios={current.ratios} epsilon={current.scheme.epsilon}/>
      <div className="kn-math">
        <span>诊断 ε = {current.scheme.epsilon}　越界 {pct(current.outside/current.count)}　平坦 {pct(current.flat/current.count)}</span>
        <b>越界后仍走原分支 {current.outside-current.flat} 条</b>
        <span>解析 KL 均值 {fmt(current.kl,6)}　样本对数差均值 {fmt(current.sampledKL,6)}</span>
        <span>最小 ρ {Math.min(...current.ratios).toPrecision(4)}　最大 ρ {Math.max(...current.ratios).toPrecision(4)}</span>
      </div>
    </div>
    <div className="pp-two">
      <TimeSeries times={times} title="状态平均 KL" xUnit="次" unit="nat" series={series(r=>r.kl)}/>
      <TimeSeries times={times} title="冻结评估" xUnit="次" unit="回报" series={series(r=>r.result.meanReturn)}/>
    </div>
    <p>未裁剪两组也按 ε = 0.2 统计越界。GAE 单次行用无裁剪代理目标复测，不再更新。
      梯度范数对应表中参数的下一步梯度，位移为相对旧参数的欧氏距离。各组损失定义不同，比较控制效果请读冻结回报和停稳率。</p>
  </section>;
}

export function PpoFixed() {
  const [session,set]=useState({number:demoBatches[0],id:0});
  return <Comparison key={session.id} number={session.number} reset={number=>set({number,id:session.id+1})}/>;
}
