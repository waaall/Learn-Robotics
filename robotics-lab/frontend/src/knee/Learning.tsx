// 第 04 课：小批量推进在线采样。冻结策略只用于回放和独立评估，不改变训练随机序列。
import { useEffect, useMemo, useState } from "react";
import { TimeSeries } from "../timeseries";
import { fmt, HoldCriterion, keys, pct, Slider, terms, type Score } from "./Controls";
import { knee, metrics, period, pulse, rollout, weights } from "./model";
import { baseline, cases, continuous, defaults, evaluate, pdGains, Trainer } from "./training";
import { Recorder } from "./Recorder";
import { UpdatePanel } from "./UpdatePanel";
import { SettleMap } from "./SettleMap";
import type { Source } from "./coverage";

const before = new Trainer().policy();
const baselines = [
  { name: "量化 PD", policy: baseline },
  { name: "连续 PD", policy: continuous },
  { name: "全零 Q 表", policy: before },
];
type Reference = typeof baselines[number];

function checkpoint(trainer: Trainer) {
  const result = evaluate(trainer.policy());
  return { step: trainer.updates, error: result.rmse, settled: result.settled };
}

type Progress = ReturnType<typeof checkpoint>[];
const batch = 250;

function ProgressChart({ history }: { history: Progress }) {
  const [showError, setShowError] = useState(false);
  return <section className="panel kn-analysis">
    <div className="kn-row">
      <h3>训练进度 · 无扰动冻结评估</h3>
      <button className="kn-link" onClick={() => setShowError(!showError)}>
        {showError ? "显示停稳率" : "显示均方根误差"}
      </button>
    </div>
    <TimeSeries title={showError ? "平均均方根误差" : "停稳率"} unit={showError ? "rad" : "%"}
      times={history.map(point => point.step)} xUnit="步"
      series={[{ name: `${cases.length} 组固定初态`,
        values: history.map(point => showError ? point.error : point.settled * 100) }]} />
    <p className="kn-note">横轴为累计训练转移数。每批结束时冻结 Q 表重新评估，不累计回放步数。回合可能提前结束，
      比较不同配置时还需核对实际采样量。</p>
  </section>;
}

function Assessment({ trainer, score, disturbance, start, references }: {
  trainer: Trainer; score: Score; disturbance: boolean; start: number; references: Reference[];
}) {
  const candidates = [{ name: "当前 Q 表", policy: trainer.policy() }, ...references].map(({name, policy}) => ({
    name,
    group: evaluate(policy, disturbance, score.w, score.gamma),
    single: metrics(rollout(policy, cases[start], score.w, disturbance)),
  }));
  const current = candidates[0].group;
  const snapshot = references.length > baselines.length ? candidates.at(-1)!.group : null;
  const lateWeight = score.gamma ** (knee.steps - knee.holdSteps);
  return <section className="panel kn-analysis">
    <div className="kn-row">
      <h3>策略对照 · {disturbance ? "外力扰动" : "无扰动"}</h3>
      <span>冻结评估 · 探索率 0</span>
    </div>
    <div className="kn-scroll"><table>
      <thead><tr><th>策略</th><th colSpan={4}>固定的 {cases.length} 组初态</th><th colSpan={3}>当前选定初态</th></tr>
        <tr><th>同一力矩上限</th><th>平均 G₀</th><th>平均 RMSE / rad</th><th>停稳率</th><th>越界率</th>
          <th>超调 / rad</th><th>调节时间 / s</th><th>饱和率</th></tr></thead>
      <tbody>{candidates.map(({ name, group, single: result }, i) => {
        const { rmse, settled, failed, meanReturn } = group;
        return <tr key={name} data-selected={!i}>
          <th>{name}</th><td>{fmt(meanReturn, 2)}</td><td>{fmt(rmse, 4)}</td>
          <td>{pct(settled)}</td><td>{pct(failed)}</td><td>{fmt(result.overshoot)}</td>
          <td>{result.failed ? "越界" : result.settling === null ? "未停稳" : fmt(result.settling, 2)}</td>
          <td>{pct(result.saturation)}</td>
        </tr>;
      })}</tbody>
    </table></div>
    {snapshot && <p className="kn-callout">
      相对快照，当前策略平均回报变化 <b>{fmt(current.meanReturn - snapshot.meanReturn)}</b>，
      停稳率变化 <b>{fmt(100 * (current.settled - snapshot.settled), 1)} 个百分点</b>。
      {current.meanReturn > snapshot.meanReturn && current.settled < snapshot.settled &&
        <>本次回报上升，但停稳率下降。可切换到力矩曲线，检查末段的换向频率和角速度。</>}
    </p>}
    <p>末段停稳窗口从 {fmt((knee.steps - knee.holdSteps) * period, 2)} s 开始，此后第一笔奖励在 G₀ 中的权重为
      {" "}{score.gamma}<sup>{knee.steps - knee.holdSteps}</sup> ≈ <b>{lateWeight.toPrecision(3)}</b>。
      若折扣较强，早期跟踪改善可能抵消末段振荡增加的代价。</p>
    <HoldCriterion />
    <p>RMSE 为角度均方根误差，先计算每条记录的误差再取平均。越界轨迹按实际长度统计，提前终止可能缩短误差累计时间。
      各策略的 G₀ 统一采用当前权重和折扣。固定初态用于课堂对照，不能据此推断新目标或实机表现。</p>
    <p className="kn-callout">两种 PD 使用相同增益 Kp = {pdGains.kp}、Kd = {pdGains.kd}，不加重力补偿。
      量化 PD 输出与 Q 表相同的九档力矩，连续 PD 可输出档位之间的值。PD 仅用于评估，不提供训练动作。</p>
  </section>;
}

type Params = typeof defaults;
export function Learning({ score, publish }: { score: Score; publish: (s: Source | null) => void }) {
  const [options, setOptions] = useState(defaults);
  const [usePrevious, setPrevious] = useState(false);
  const w = usePrevious ? score.w : weights;
  const [trainer, setTrainer] = useState(() => new Trainer());
  const [history, setHistory] = useState<Progress>(() => [checkpoint(trainer)]);
  const [remaining, setRemaining] = useState(0);
  const [start, setStart] = useState(0);
  const [ref, setRef] = useState(0);
  const [saved, setSaved] = useState<(Reference & { note: string }) | null>(null);
  const references = saved ? [...baselines, saved] : baselines;
  const [disturbance, setDisturbance] = useState(false);
  const running = remaining > 0;
  const locked = running || trainer.updates > 0;

  // 切换参数后显式新建训练器，避免不同奖励与折扣下的估值混入同一张表。
  function init(params: Params, previous = usePrevious) {
    const fresh = new Trainer(params, previous ? score.w : weights);
    setOptions(params);
    setPrevious(previous);
    setTrainer(fresh);
    setHistory([checkpoint(fresh)]);
  }

  function record() {
    const point = checkpoint(trainer);
    setHistory(old => [...old, point]);
  }

  // 只保留一份冻结快照。清空训练器或更换超参数后仍可在同一初态下回放。
  function saveReference() {
    setSaved({
      name: `快照 · ${trainer.episodes} 回合`,
      note: `${trainer.updates} 步，种子 ${options.seed}，α ${options.alpha}，ε ${options.epsilon}，γ ${options.gamma}；`
        + keys.map(k => terms[k] + " " + w[k]).join("，"),
      policy: trainer.policy(),
    });
    setRef(baselines.length);
  }

  useEffect(() => {
    if (!remaining) return;
    const timer = setTimeout(() => {
      const count = Math.min(batch, remaining);
      trainer.train(count);
      const point = checkpoint(trainer);
      setHistory(old => [...old, point]);
      setRemaining(remaining - count);
    }, 0);
    return () => clearTimeout(timer);
  }, [trainer, remaining]);

  const reference = references[ref];
  const version = trainer.updates;
  useEffect(() => {
    publish(version ? { trainer, w, disturbance, options } : null);
  }, [publish, trainer, w, disturbance, options, version]);
  // 评估策略按快照版本重建，课程页面的后台状态轮询不触发重新训练。
  const records = useMemo(() => {
    const policy = trainer.policy();
    return cases.map(s => rollout(policy, s, w, disturbance));
  }, [trainer, version, w, disturbance]);
  const a = { name: "当前 Q 表", frames: records[start] };
  const b = { name: reference.name, frames: rollout(reference.policy, cases[start], w, disturbance) };

  const controls = <>
    <div className="kn-row">
      <h4>在线 Q-learning</h4>
      <button className="kn-link" disabled={running} onClick={() => init(options)}>清空 Q 表</button>
    </div>
    <div className="kn-counter" role="status">
      <b>{trainer.episodes}</b> 回合　<b>{trainer.updates}</b> 次更新
    </div>
    <div className="kn-actions">
      <button className="button" disabled={running} onClick={() => { trainer.learn(); record(); }}>学习 1 步</button>
      {[100, 1000, 5000].map(count => <button key={count}
        className={count === 5000 ? "button primary" : "button"} disabled={running}
        onClick={() => setRemaining(count)}>训练 {count} 回合</button>)}
    </div>
    {running && <button className="kn-link" onClick={() => setRemaining(0)}>停止本批训练 · 剩余 {remaining} 回合</button>}
    <details className="kn-config">
      <summary>训练参数　α {options.alpha} · ε {options.epsilon} · γ {options.gamma}</summary>
      <fieldset disabled={locked}>
        <label><input type="checkbox" checked={usePrevious} onChange={e =>
          init({ ...options, gamma: e.target.checked ? score.gamma : defaults.gamma }, e.target.checked)} />
          载入第 03 课的权重与折扣</label>
        <Slider label="学习率 α" min={0.01} max={1} step={0.01} value={options.alpha}
          onChange={alpha => init({ ...options, alpha })} />
        <Slider label="探索率 ε" min={0} max={1} step={0.01} value={options.epsilon}
          onChange={epsilon => init({ ...options, epsilon })} />
        <Slider label="折扣因子 γ" min={0} max={1} step={0.01} value={options.gamma}
          onChange={gamma => init({ ...options, gamma })} />
        <Slider label="训练种子" min={1} max={100} step={1} value={options.seed}
          onChange={seed => init({ ...options, seed })} />
        <button className="kn-link" onClick={() => init(defaults, false)}>恢复默认参数</button>
      </fieldset>
      <p className="kn-note">{keys.map(k => terms[k] + " " + w[k]).join(" · ")}。
        {locked ? "清空 Q 表后可更改参数。" : "参数仅用于新训练。"}</p>
    </details>
    <div className="kn-eval">
      <h4>冻结回放</h4>
      <label>初态<select aria-label="评估初态" value={start} onChange={e => setStart(+e.target.value)}>
        {cases.map((s, i) => <option key={i} value={i}>{s.q} rad · {s.dq} rad/s</option>)}
      </select></label>
      <label>对照 B<select value={ref} onChange={e => setRef(+e.target.value)}>
        {references.map((r, i) => <option value={i} key={r.name}>{r.name}</option>)}
      </select></label>
      <button className="kn-link" onClick={saveReference} disabled={!version || running}>
        {saved ? "用当前策略替换对照快照" : "将当前策略保留为对照快照"}
      </button>
      {saved && <p className="kn-note">快照：{saved.note}。清空 Q 表后仍可对照。</p>}
      <label><input type="checkbox" checked={disturbance} onChange={e => setDisturbance(e.target.checked)} />
        {fmt(pulse.start * period, 2)} s 施加 {pulse.torque} N·m，持续 {Math.round(pulse.steps * period * 1000)} ms</label>
    </div>
    <p className="kn-note">下一课可分析当前 Q 表。重新进入本课从零训练，回放不更新 Q 表。</p>
  </>;

  const report = <>
      <UpdatePanel trainer={trainer} options={options} />
      <Assessment trainer={trainer} references={references} score={{ w, gamma: options.gamma }} disturbance={disturbance} start={start} />
    </>;
  const progress = history.length > 1 && <ProgressChart history={history} />;
  return <Recorder title="关节控制 · 冻结策略评估" a={a} b={b} controls={controls} resetKey={version}>
    {(cursor, seek) => <>
      {report}
      <SettleMap records={records} selected={start} cursor={cursor}
        inspect={(index, step) => { setStart(index); seek(step); }} />
      {progress}
    </>}
  </Recorder>;
}
