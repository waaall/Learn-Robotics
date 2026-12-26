// 检查点回放：所有候选策略共用初态、外力和评估计分，不触发经验写入。
import { useMemo, useState } from "react";
import { TimeSeries } from "../timeseries";
import { fmt, HoldCriterion } from "./Controls";
import { extraStarts, type Checkpoint } from "./dqnEvaluation";
import { knee, metrics, pulse, rollout, weights, type Policy } from "./model";
import { baseline, cases, continuous, evaluate } from "./training";
import { Recorder } from "./Recorder";

type Candidate = { name: string; policy: Policy };

function Scores({ policies, disturbed, extra }: { policies: Candidate[]; disturbed: boolean; extra: boolean }) {
  const starts = extra ? extraStarts : cases;
  return <div className="kn-scroll"><table aria-label={extra ? "额外初态评估" : "固定初态评估"}>
    <thead><tr><th>冻结策略</th><th>平均回报</th><th>角度 RMSE / rad</th><th>停稳</th><th>越界</th></tr></thead>
    <tbody>{policies.map((p,i) => {
      const stats = evaluate(p.policy, disturbed, weights, undefined, starts);
      return <tr key={i} data-selected={!i}><th>{p.name}</th><td>{fmt(stats.meanReturn,3)}</td>
        <td>{fmt(stats.rmse,4)}</td><td>{stats.settled*starts.length}/{starts.length}</td>
        <td>{stats.failed*starts.length}/{starts.length}</td></tr>;
    })}</tbody>
  </table></div>;
}

export function configLabel({ config: c, steps }: Checkpoint) {
  return `${steps} 步 · 种子 ${c.seed} · 同步 ${c.sync} · 池 ${c.capacity} · 速度 ${c.speed} · 变化 ${c.change}`;
}

type Props = {
  records: Checkpoint[]; saved?: Checkpoint; save: (record: Checkpoint) => void; busy: boolean;
};

export function DqnAssessment({ records, saved, save, busy }: Props) {
  const [chosen, setChosen] = useState(-1);
  const [reference, setReference] = useState("initial");
  const [start, setStart] = useState(0);
  const [disturbed, setDisturbed] = useState(false);
  const [extra, setExtra] = useState(false);
  const current = records[chosen < 0 ? records.length-1 : chosen];
  const initial = records[0];
  const policies = useMemo(() => [
    { id: "current", name: `DQN · ${current.steps} 步`, policy: current.policy },
    { id: "initial", name: "随机初始化", policy: initial.policy },
    { id: "quantized", name: "量化 PD", policy: baseline },
    { id: "continuous", name: "连续 PD", policy: continuous },
    ...(saved ? [{ id: "saved", name: "保留的 DQN", policy: saved.policy }] : []),
  ], [current,initial,saved]);
  const other = policies.find(p=>p.id===reference) ?? policies[1];
  const [a,b] = [policies[0],other].map(p => ({name:p.name,frames:rollout(p.policy,cases[start],weights,disturbed)}));
  return <>
    <section className="panel kn-analysis">
      <div className="kn-row"><h3>03　冻结权重 · 关闭探索</h3>
        <label>检查点　<select value={chosen} onChange={e=>setChosen(+e.target.value)}>
          <option value={-1}>最新记录</option>
          {records.map((r,i)=><option key={r.steps} value={i}>{r.steps} 步</option>)}
        </select></label>
        <button disabled={busy} className="button" onClick={()=>{save(current);setReference("saved");}}>保留所选策略作对照</button>
      </div>
      {records.length > 1 && <TimeSeries title="无扰动停稳率" unit="%" xUnit="环境步"
        times={records.map(r=>r.steps)} series={[{name:"固定初态",values:records.map(r=>100*r.result.settled)}]} />}
      <p className="kn-note">检查点只影响本区和下方回放。续训始终从最新参数开始。检查点记录的批损失对应更新前的随机样本，不同批次不宜直接比较。</p>
      <div className="kn-row"><b>当前：{configLabel(current)}</b>
        <span>最后一批损失 {current.loss===undefined ? "—" : fmt(current.loss,6)}</span></div>
      {saved && <p className="kn-note">已保留：{configLabel(saved)}。重置训练后仍可对照，离开本课后清除。</p>}
      <div className="kn-row">
        <label><input type="checkbox" checked={disturbed} onChange={e=>setDisturbed(e.target.checked)} />
          评估时施加 {pulse.torque} N·m 外力矩 · 第 {pulse.start+1} 步起持续 {pulse.steps} 步</label>
        <label><input type="checkbox" checked={extra} onChange={e=>setExtra(e.target.checked)} /> 追加 {extraStarts.length} 组独立抽样初态</label>
      </div>
      <h4>{cases.length} 组固定初态 · {disturbed?"有扰动":"无扰动"}</h4>
      <Scores policies={policies} disturbed={disturbed} extra={false} />
      {extra && !busy && <>
        <h4>{extraStarts.length} 组额外初态 · 与训练使用不同的随机序列</h4>
        <Scores policies={policies} disturbed={disturbed} extra />
        <p className="kn-note">初态分布与随机重置相同，目标角和动力学不变。若用这些结果调参，应另取新样本作最终测试。</p>
      </>}
      <p className="kn-note">所有策略统一按原奖励计分，含速度权重 {weights.speed}、动作变化权重 {weights.change}，各回放最长 {knee.steps} 步。
        两种 PD 仅用于对照。量化 PD 使用相同九档，连续 PD 的输出范围相同但不受档位限制。</p>
      <HoldCriterion />
    </section>
    <Recorder title="04　闭环回放与末段力矩" a={a} b={b} key={`${current.steps}-${start}-${reference}-${disturbed}`}
      controls={<>
        <label>评估初态　<select value={start} onChange={e=>setStart(+e.target.value)}>
          {cases.map((s,i)=><option value={i} key={i}>{s.q} rad · {s.dq} rad/s</option>)}
        </select></label>
        <label>对照策略　<select value={reference} onChange={e=>setReference(e.target.value)}>
          {policies.slice(1).map(p=><option key={p.id} value={p.id}>{p.name}</option>)}
        </select></label>
        {[a,b].map((item,i)=>{
          const m = metrics(item.frames);
          // 按动作后的状态检查整个停稳窗口，避免仅用最后一帧判断。
          const tail = item.frames.slice(-knee.holdSteps);
          const error = Math.max(...tail.map(f=>Math.abs(f.after.q-knee.goal)));
          const speed = Math.max(...tail.map(f=>Math.abs(f.after.dq)));
          return <div key={i}>
            <h4 className={i?"kn-b":"kn-a"}>{i?"B":"A"}　{m.failed?"越界":m.settled?"停稳":"未停稳"} · RMSE {fmt(m.rmse,4)} rad</h4>
            <p>末 {tail.length} 步 · 最大绝对偏差 {fmt(error,4)} rad{error>knee.angleTol?"（超差）":""}，
              速度峰值 {fmt(speed,4)} rad/s{speed>knee.speedTol?"（超速）":""}</p>
            <p className="kn-note">力矩 / N·m：{tail.map(f=>Number(fmt(f.torque,2))).join("，")}</p>
          </div>;
        })}
      </>}>{()=>null}</Recorder>
  </>;
}
