// 第 06 课：固定仿真标签训练网络。训练器只在点击训练时更新，检查点独立用于回放。
import { useEffect, useMemo, useRef, useState } from "react";
import { fmt, HoldCriterion, pct } from "./Controls";
import { contrast } from "./coverage";
import { knee, metrics, rollout, type Frame, type Policy } from "./model";
import { NetworkProbe } from "./NetworkProbe";
import { Recorder } from "./Recorder";
import { cases, defaults, evaluate } from "./training";
import { referenceEpisodes, useReference } from "./useReference";
import { netDefaults, ValueNet } from "./valueNet";
import { makeDataset, sampling, type Dataset } from "./valueSamples";
import "./network.css";

function checkpoint(trainer: ValueNet, data: Dataset) {
  const net = new ValueNet(trainer.options);
  net.params.set(trainer.params);
  return {
    net, epoch: trainer.epochs, updates: trainer.updates,
    train: net.measure(data.train), validation: net.measure(data.validation), feedback: evaluate(net.policy()),
  };
}

type Session = { data: Dataset; policy: Policy; frames: Frame[] };

function Experiment({ data, policy, frames }: Session) {
  const [trainer, setTrainer] = useState(() => new ValueNet());
  const [records, setRecords] = useState(() => [checkpoint(trainer, data)]);
  const [index, setIndex] = useState(0);
  const [mismatch, setMismatch] = useState(false);
  const [start, setStart] = useState(0);
  const [remaining, setRemaining] = useState(0);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(() => () => clearTimeout(timer.current), []);
  const current = records[index];
  const { net, epoch } = current;
  const latest = records[records.length - 1];
  const busy = remaining > 0;
  const config = trainer.options;
  function restart(changes: Partial<typeof config> = {}) {
    const fresh = new ValueNet({ ...config, ...changes });
    setTrainer(fresh);
    setRecords([checkpoint(fresh, data)]);
    setIndex(0);
    setMismatch(false);
  }
  function train(count: number) {
    // 每批最多推进五轮，避免较慢设备长时间无法响应。回看旧记录不改变续训起点。
    let left = count;
    function run() {
      const n = Math.min(left, 5);
      for (let i = 0; i < n; i++) trainer.epoch(data.train);
      left -= n;
      if (left) timer.current = setTimeout(run, 0);
      else {
        setRecords([...records, checkpoint(trainer, data)]);
        setIndex(records.length);
      }
      setRemaining(left);
    }
    setRemaining(count);
    timer.current = setTimeout(run, 0);
  }
  const reference = useMemo(() => evaluate(policy), [policy]);
  const a = rollout(net.policy(mismatch), cases[start]), b = rollout(policy, cases[start]);
  const result = mismatch ? evaluate(net.policy(true)) : current.feedback;
  const validation = mismatch ? net.measure(data.validation, true) : current.validation;
  const label = mismatch ? "漏缩放" : "正常";
  return <>
    <section className="panel kn-analysis">
      <div className="kn-row"><h3>动作价值网络　3 → {net.width} → 9</h3>
        <span className="kn-counter">{net.params.length} 个参数 · 查看第 <b>{epoch}</b> 轮 · {label}输入</span></div>
      <div className="kn-row">
        <div className="kn-row">
          {[1, 10, 40].map(count => <button className={count === 10 ? "button primary" : "button"}
            key={count} disabled={busy} onClick={() => train(count)}>训练 {count} 轮</button>)}
          <button className="button" disabled={busy} onClick={() => restart()}>重置网络</button>
        </div>
        <span role="status">{busy ? `还有 ${remaining} 轮` : `续训起点：第 ${latest.epoch} 轮 · ${latest.updates} 次更新`}</span>
      </div>
      <p className="kn-note">先检查随机初始化的输出，再训练 10 轮、追加 40 轮。下方记录可切换检查点，继续训练始终使用最新参数。第 05 课的默认策略在本课单独复现。</p>
    </section>
    <NetworkProbe net={net} policy={policy} frames={frames} sample={data.train[0]} mismatch={mismatch} />
    <section className="panel kn-analysis">
      <div className="kn-row"><h3>02　固定目标训练与留出验证</h3>
        <span>{data.train.length} 个训练状态 · {data.validation.length} 个验证状态</span>
      </div>
      <p>一轮遍历全部训练状态，每 {config.batch} 个状态更新一次参数。每次训练结束后，比较训练损失、验证集回报预测误差和动作一致率。最后三列来自 {cases.length} 组固定初态的闭环回放。</p>
      <div className="kn-row">
        <label>网络种子　<select disabled={busy} value={config.seed} onChange={e => restart({ seed: +e.target.value })}>
          {[42, 43, 44].map(v => <option key={v}>{v}</option>)}
        </select></label>
        <label>Adam 学习率　<select disabled={busy} value={config.lr} onChange={e => restart({ lr: +e.target.value })}>
          {[0.001, netDefaults.lr, 0.02].map(v => <option key={v}>{v}</option>)}
        </select></label>
        <label><input type="checkbox" disabled={busy} checked={config.weighted}
          onChange={e => restart({ weighted: e.target.checked })} /> 按回报量级缩放残差</label>
      </div>
      <p className="kn-note">修改参数将重置网络和记录，保留样本与原表。{config.weighted && "每行残差除以 1 加该行平均回报的绝对值，降低大幅负回报样本的权重。"}两列 RMSE 始终按未缩放的回报计算。</p>
      <div className="kn-scroll"><table aria-label="正常输入下的训练记录">
        <thead><tr><th>轮次</th><th>训练损失</th><th>训练 RMSE</th><th>验证 RMSE</th><th>动作一致率</th><th>角度 RMSE / rad</th><th>停稳</th><th>越界</th></tr></thead>
        <tbody>{[...records].reverse().map((r, i) => <tr key={r.epoch} data-selected={current === r}>
          <th><button className="kn-link" aria-pressed={current === r} onClick={() => setIndex(records.length-1-i)}>第 {r.epoch} 轮</button></th>
          <td>{fmt(r.train.loss, 4)}</td><td>{fmt(r.train.rmse)}</td><td>{fmt(r.validation.rmse)}</td>
          <td>{pct(r.validation.agreement)}</td><td>{fmt(r.feedback.rmse, 4)}</td>
          <td>{pct(r.feedback.settled)}</td><td>{pct(r.feedback.failed)}</td>
        </tr>)}
        <tr><th>冻结原表</th><td colSpan={4}>仅比较闭环行为</td>
          <td>{fmt(reference.rmse, 4)}</td><td>{pct(reference.settled)}</td><td>{pct(reference.failed)}</td></tr></tbody>
      </table></div>
      <p className="kn-note">点击轮次查看该组权重。表中均使用正常输入；一致率比较网络与 {sampling.horizon} 步仿真回报的最高档。原表训练 {referenceEpisodes} 回合，种子 {defaults.seed}。网络额外使用仿真分支，双方采样预算不同。</p>
      <div className="kn-row"><h4>第 {epoch} 轮 · 推理对照</h4>
        <label><input type="checkbox" checked={mismatch} onChange={e => setMismatch(e.target.checked)} /> 仅推理时漏除速度尺度 {knee.speedScale}</label>
      </div>
      <div className="kn-costs">
        <div>验证 RMSE<strong>{fmt(validation.rmse)}</strong></div>
        <div>动作一致率<strong>{pct(validation.agreement)}</strong></div>
        <div>闭环停稳率<strong>{pct(result.settled)}</strong></div>
        <div>越界率<strong>{pct(result.failed)}</strong></div>
      </div>
      <p className="kn-callout">{mismatch ? "网络接收的角速度数值翻倍。原始状态、仿真标签、训练参数和原表不变。对照上表同一轮次，再检查前向读数和下方轨迹。" :
        "若验证误差下降而停稳率降低，切换两次训练记录，对照末段角速度、力矩切换与估值差。检查点的选择应同时考虑轨迹和越界情况。"}</p>
    </section>
    <Recorder title="03　闭环回放" a={{ name: `第 ${epoch} 轮 · ${label}输入`, frames: a }} b={{ name: "冻结原表", frames: b }}
      resetKey={(epoch * cases.length + start) * 2 + Number(mismatch)}
      controls={<>
        <label>评估初态　<select aria-label="评估初态" value={start} onChange={e => setStart(+e.target.value)}>
          {cases.map((s, i) => <option key={i} value={i}>{s.q} rad · {s.dq} rad/s</option>)}
        </select></label>
        {[a,b].map((rows, i) => {
          const m = metrics(rows);
          return <div key={i}><h4 className={i ? "kn-b" : "kn-a"}>{i ? "B　原表" : "A　网络"} · {m.failed ? "越界" : m.settled ? "停稳" : "未停稳"}</h4>
            <p>角度 RMSE {fmt(m.rmse, 4)} rad</p>
            <p className="kn-note">末 {Math.min(rows.length, knee.holdSteps)} 步力矩 / N·m：{rows.slice(-knee.holdSteps).map(f => f.torque).join("，")}</p></div>;
        })}
        <HoldCriterion />
      </>}>{() => null}</Recorder>
  </>;
}

export function NetworkLab() {
  const { generated, progress } = useReference();
  const session = useMemo(() => {
    if (!generated) return null;
    const policy = generated.trainer.policy();
    const trace = rollout(policy);
    const pair = contrast(trace);
    return { policy, frames: pair.length ? pair : trace.slice(-2), data: makeDataset(policy) };
  }, [generated]);
  return session ? <Experiment {...session} /> : <section className="panel kn-analysis">
    <p role="status">正在复现第 05 课默认策略并生成仿真标签：{progress} / {referenceEpisodes} 回合</p>
  </section>;
}
