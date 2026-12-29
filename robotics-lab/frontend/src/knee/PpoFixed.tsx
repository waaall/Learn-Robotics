// 第 12 课固定批次对照：仅推进旧样本上的 Actor 更新，按更新次数保留诊断与冻结评估。
import { useState } from "react";
import { TimeSeries } from "../timeseries";
import { fmt, pct, Slider } from "./Controls";
import { RatioBins } from "./PpoPlots";
import { demoBatches, fixedSchemes, FixedComparison, frozenBatch, protocol, standardIndex } from "./ppoTraining";
import { Hint, Prediction } from "./PpoGuide";

const milestones = [protocol.passes, 2 * protocol.passes, 4 * protocol.passes];
const lastPass = milestones[milestones.length - 1];

function createComparison(number: number) {
  const run = new FixedComparison(frozenBatch(number));
  return { run, history: [run.initial], at: 0, selected: standardIndex(fixedSchemes) };
}

export function useFixedComparison() {
  const [session, set] = useState(() => createComparison(demoBatches[0]));
  const { run, history } = session;
  const latest = history.length - 1;

  // 只向前计算缺少的检查点。拖动回看游标和切换展开方案都不触碰优化器。
  function advance(target: number) {
    if (target <= latest || target > lastPass) return;
    const next = [...history];
    while (run.pass < target) next.push(run.advance());
    set({ ...session, history: next, at: target });
  }
  return {
    ...session, latest, advance, number: run.data.number,
    reset: (batch: number) => set(createComparison(batch)),
    seek: (at: number) => { if (history[at]) set({ ...session, at }); },
    select: (selected: number) => set({ ...session, selected }),
  };
}

export function PpoFixed({ session }: { session: ReturnType<typeof useFixedComparison> }) {
  const { number, history, latest, at, selected, select, reset, advance, seek } = session;
  const records=history[at], current=records[selected];
  const times=history.map((_,i)=>i);
  const series=(read:(r:typeof current)=>number)=>records.map(({scheme},i)=>({
    name:scheme.name,values:history.map(h=>read(h[i])),
  }));
  return <section className="kn-analysis panel">
    <div className="kn-row"><h3>08　固定同一批数据，比较六种优化</h3>
      <label>冻结第　<select aria-label="固定批次编号" value={number} onChange={e=>reset(+e.target.value)}>
        {demoBatches.map(n=><option key={n}>{n}</option>)}</select>　批</label>
      <button className="button" onClick={()=>reset(number)}>重置六组</button>
    </div>
    <Hint>{latest < 8 ? "计算至第 8 次，记录所选方案的解析 KL，再回看第 4 次。" :
      at === 4 ? <>第 4 次与第 8 次的解析 KL 分别为 {fmt(current.kl,5)} 和 {fmt(history[8][selected].kl,5)} nat。对照下方曲线，检查冻结回报的变化。</> :
        "回看第 4 次，与第 8 次的解析 KL 和冻结回报对照。回看不会撤销更新。"}</Hint>
    <p>共用旧策略、Adam 历史矩和 {current.count} 条记录，固定 Critic。GAE 只走一步，其余方案重复使用整批。
      切换批次或重置六组会清除本实验的检查点。</p>
    <div className="pp-checkpoints">
      <div className="kn-row" role="status">
        <b>已计算至第 {latest} 次 · 当前查看第 {at} 次</b>
        <span>{at < latest ? "正在回看，续算从最新参数开始。" : "当前为最新检查点。"}</span>
      </div>
      <div className="q-choices">
        <button className="button primary" disabled={latest >= lastPass} onClick={() => advance(latest + 1)}>
          {latest < lastPass ? `计算第 ${latest + 1} 次更新` : "已达计算上限"}
        </button>
        {milestones.filter(n => n !== latest + 1).map(n => n > latest ?
          <button className="button" key={n} onClick={() => advance(n)}>计算至第 {n} 次</button> :
          <button className="button" key={n} disabled={n === at} onClick={() => seek(n)}>回看第 {n} 次</button>)}
      </div>
      {latest > 0 && <div className="pp-history">
        <Slider label="回看更新" value={at} min={0} max={latest} step={1} onChange={seek}/>
        <button className="kn-link" disabled={at === latest} onClick={() => seek(latest)}>回到最新检查点</button>
      </div>}
    </div>
    {at > 0 && <p className="kn-callout">相对第 0 次，{current.scheme.name} 的代理损失变化
      {" "}<b>{fmt(current.loss - history[0][selected].loss, 5)}</b>，冻结平均回报变化
      {" "}<b>{fmt(current.result.meanReturn - history[0][selected].result.meanReturn, 4)}</b>。
      前者取自固定批次，后者来自独立闭环评估。</p>}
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
    <Prediction prompt="继续优化这一批时，哪些数据会更新？"
      options={["旧动作和优势", "当前 Actor 参数与诊断值"]} correct={1}
      result="旧动作、旧密度与优势保持不变。重新采集从实验 09 开始，使用独立的训练器。" />
  </section>;
}
