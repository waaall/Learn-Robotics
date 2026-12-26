// 查看真实采集、抽样和同步记录。检视只做前向计算，不重新抽取经验。
import { useState } from "react";
import { TimeSeries } from "../timeseries";
import { fmt, pct, Slider } from "./Controls";
import { inspectTD, type Dqn, type Inspection } from "./dqn";
import { speedCounts } from "./dqnEvaluation";
import { knee, torques, type State } from "./model";
import { best } from "./valueNet";

function state(s: State) {
  return `角度 ${fmt(s.q, 4)} rad · 速度 ${fmt(s.dq, 4)} rad/s · 上一力矩 ${s.prev} N·m`;
}

function Transition({ detail, gamma }: { detail: Inspection; gamma: number }) {
  const { row, q, next, future, y, delta, loss } = detail;
  const { action, frame } = row;
  const stop = frame.terminated;
  return <>
    <div className="dq-flow">
      <div><b>动作前 · 转移 #{row.id}</b><span>{state(frame.before)}</span></div>
      <div><b>{frame.torque} N·m · {row.explore ? "随机探索" : "最高估值"}</b>
        <span>采集时 ε = {fmt(row.epsilon)}　奖励 {fmt(frame.reward,5)}</span></div>
      <div><b>动作后 · {stop ? "越界终止" : frame.truncated ? "记录截断" : "继续"}</b><span>{state(frame.after)}</span></div>
    </div>
    <div className="kn-scroll"><table aria-label="当前状态与后继状态的九档估值">
      <thead><tr><th>力矩 / N·m</th>{torques.map(t => <th key={t}>{t}</th>)}</tr></thead>
      <tbody>
        <tr><th>在线 · 当前状态</th>{Array.from(q,(v,i) => <td key={i} data-selected={i===action}>{fmt(v,4)}</td>)}</tr>
        <tr><th>目标 · 后继状态</th>{Array.from(next,(v,i) =>
          <td key={i} data-selected={!stop && i===best(next)}>{stop ? "—" : fmt(v,4)}</td>)}</tr>
      </tbody>
    </table></div>
    <div className="kn-math">
      <span>目标 y = {fmt(frame.reward,5)} {stop ? "（越界，无后继项）" : `+ ${gamma} × (${fmt(future,5)}) ≈ ${fmt(y,5)}`}</span>
      <b>TD 误差 δ = {fmt(y,5)} − ({fmt(q[action],5)}) ≈ {fmt(delta,5)}　单项 Huber 损失 {fmt(loss,6)}</b>
    </div>
    <p className="kn-note">第一行标出采集时实际执行的动作，第二行标出目标网络的最高档。{stop ? "越界惩罚已计入奖励，不能用重置状态补算未来回报。" :
      frame.truncated ? "记录达到时限时仍按重置前的后继状态计算价值。" :
      "第 07 课的残差是预测减目标，等于这里的 −δ。"} 该项对所选输出的导数为 {fmt(Math.max(-1,Math.min(1,-delta)),5)}，批量平均前计。</p>
  </>;
}

export function ReplayPanel({ trainer: d }: { trainer: Dqn }) {
  const [source, setSource] = useState("batch");
  const rows = { last: d.last, terminal: d.terminal, cutoff: d.cutoff };
  const keys = [
    { key: "batch", label: "最近抽样首条", ready: !!d.latest },
    { key: "last", label: "最新交互", ready: !!d.last },
    { key: "terminal", label: "最近越界", ready: !!d.terminal },
    { key: "cutoff", label: "最近截断", ready: !!d.cutoff },
  ];
  const active = keys.find(s=>s.key===source && s.ready)?.key ?? "last";
  const row = rows[active as keyof typeof rows];
  const detail = active === "batch" ? d.latest?.detail : row && inspectTD(row,d.online,d.target,d.config.gamma);
  return <section className="panel kn-analysis">
    <div className="kn-row"><h3>01　从一条经验到一个训练目标</h3>
      <div className="kn-switch dq-tabs">{keys.map(s =>
        <button key={s.key} disabled={!s.ready} aria-pressed={s.ready && s.key===active}
          onClick={() => setSource(s.key)}>{s.label}</button>)}</div>
    </div>
    {!detail ? <p>点击“交互 1 步”查看第一条记录。点击“到首次更新”，比较抽样记录的编号与最新环境步数。每步仿真只记录实际执行的那一档力矩及其结果。</p> : <>
      <p>{active==="batch" ? `第 ${d.online.updates} 次更新前的实值。最近批次前六条编号：${d.batch.slice(0,6).map(r=>r.id).join("、")}。` :
        "保留采集时的状态、动作和奖励，用当前两套权重重新估值。该记录不一定在最近批次或当前经验池内。"}</p>
      <Transition detail={detail} gamma={d.config.gamma} />
      {active==="batch" && d.latest && <p className="kn-callout">本批 {d.batch.length} 项平均损失 {fmt(d.lastLoss!,6)}。经过整批 Adam 更新，这一档预测从 {fmt(detail.q[detail.row.action],5)} 变为 {fmt(d.latest.after,5)}。
        该变化包括其他样本与共享权重的影响。</p>}
    </>}
    <details className="dq-details"><summary>经验池与最近完整回合 · 目标附近的速度分布</summary>
      <div className="kn-scroll"><table aria-label="目标附近的样本分布">
        <thead><tr><th>来源</th><th>总步数</th><th>角度合格</th><th>正向超速</th><th>速度合格</th><th>负向超速</th><th>两项同时合格 / 总步数</th></tr></thead>
        <tbody>{[d.pool.rows,d.lastEpisode].map((items,i) => {
          const c = speedCounts(items);
          return <tr key={i}><th>{i ? "最近完整回合" : "经验池"}</th><td>{c.size}</td><td>{c.near}</td>
            <td>{c.positive}</td><td>{c.slow}</td><td>{c.negative}</td><td>{c.size ? pct(c.slow/c.size) : "—"}</td></tr>;
        })}</tbody>
      </table></div>
      <p className="kn-note">按动作前状态统计。角度偏差绝对值不超过 {knee.angleTol} rad 后，再按 ±{knee.speedTol} rad/s 分组。
        训练回合包含探索，合格帧可能不连续，不能用这个占比替代停稳率。</p>
    </details>
  </section>;
}

export function SyncPanel({ trainer: d }: { trainer: Dqn }) {
  const [selected, setSelected] = useState(1);
  const events = d.syncs;
  const event = events[selected-1];
  return <section className="panel kn-analysis">
    <div className="kn-row"><h3>02　固定同一批经验，隔离目标同步的影响</h3>
      <span>每 {d.config.sync} 次参数更新硬同步一次 · 已同步 {events.length} 次</span></div>
    {!event ? <p>初始化时两套权重相同。点击“到下次同步”，先完成在线网络更新，再固定在线网络，比较复制权重前后的训练目标。</p> : <>
      <p>固定首次抽取的 {d.probe.length} 条转移。每个横坐标是一次同步时的累计更新次数。两次计算之间只复制权重，没有额外的梯度更新。</p>
      {events.length>1 && <TimeSeries title="固定批次平均损失" unit="Huber" xUnit="次更新"
        times={events.map(e=>e.update)} series={[
          { name:"同步前", values: events.map(e=>e.oldLoss) },
          { name:"同步后", values: events.map(e=>e.newLoss) },
        ]} />}
      {events.length>1 && <Slider label="查看第几次同步" min={1} max={events.length} step={1} value={selected} onChange={setSelected} />}
      <div className="kn-row">
        <h4>环境第 {event.step} 步 · 更新 {event.update} 次 · 抽样首条 #{event.before.row.id}</h4>
        <button className="kn-link" onClick={()=>setSelected(events.length)}>定位最近同步</button>
      </div>
      <div className="kn-scroll"><table aria-label="固定样本同步对照">
        <thead><tr><th>记录</th><th>在线估值</th><th>奖励</th><th>后继最大值</th><th>首条目标 y</th><th>首条 δ</th><th>整批平均损失</th></tr></thead>
        <tbody>{[event.before,event.after].map((r,i) => <tr key={i}><th>{i?"同步后":"同步前"}</th>
          <td>{fmt(r.q[r.row.action],5)}</td><td>{fmt(r.row.frame.reward,5)}</td><td>{r.row.frame.terminated?"—":fmt(r.future,5)}</td>
          <td>{fmt(r.y,5)}</td><td>{fmt(r.delta,5)}</td><td>{fmt(i ? event.newLoss : event.oldLoss,5)}</td></tr>)}</tbody>
      </table></div>
      <p className="kn-callout">同一批经验，平均损失变化 {fmt(event.newLoss-event.oldLoss,5)}。同步瞬间在线策略未变。
        这批早期转移用于排查目标漂移，不能作为独立验证集，也未必代表当前策略访问的状态。</p>
    </>}
  </section>;
}
