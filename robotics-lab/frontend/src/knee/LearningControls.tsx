// 训练指令修改 Q 表；评估指令只读取当前表或已保存的策略副本。
import { fmt, keys, Slider, terms, type Score } from "./Controls";
import { period, pulse } from "./model";
import { cases, defaults } from "./training";
import { guideBatch, trainingBatches, type LearningSession } from "./useLearning";

type TrainingProps = { lab: LearningSession; score: Score };

function TrainingOptions({ lab, score }: TrainingProps) {
  const { options, usePrevious, w, locked, init } = lab;
  return <details className="kn-config">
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
  </details>;
}

function Snapshot({ lab, primary = false }: { lab: LearningSession; primary?: boolean }) {
  const { saved, saveReference, trainer, running } = lab;
  return <button className={primary ? "button primary" : "button"} onClick={saveReference} disabled={!trainer.updates || running || lab.atSnapshot}>
    {saved ? "用当前策略替换对照快照" : "将当前策略保留为对照快照"}
  </button>;
}

export function TrainingActions({ lab, score, single = false }: TrainingProps & { single?: boolean }) {
  const { running, init, options, trainer, learn, setRemaining } = lab;
  return <div className="q-actions">
    <div className="kn-row">
      <div className="kn-row">
        <button className="button primary" disabled={running} onClick={learn}>学习 1 步</button>
        {!single && trainingBatches.map(count => <button key={count}
          className="button" disabled={running} onClick={() => setRemaining(count)}>训练 {count} 回合</button>)}
        {!single && <Snapshot lab={lab} />}
      </div>
      <button className="kn-link" disabled={running || !trainer.updates} onClick={() => init(options)}>清空 Q 表</button>
    </div>
    <TrainingOptions lab={lab} score={score} />
  </div>;
}

// 第一段以固定的累计回合数为目标，单步或暂停后继续时不额外增加已完成的部分。
export function ComparisonActions({ lab, score, diagnose }: TrainingProps & { diagnose: () => void }) {
  const { trainer, saved, running, setRemaining, init, options } = lab;
  const first = trainer.episodes < guideBatch;
  const anchor = saved?.sameRun && saved.episodes >= guideBatch ? saved : null;
  const needSnapshot = !first && !anchor;
  const target = first ? guideBatch : (anchor?.episodes ?? trainer.episodes) + guideBatch;
  const count = target > trainer.episodes ? target - trainer.episodes : guideBatch;
  const compared = !first && !needSnapshot && trainer.episodes >= target;
  return <section className="panel kn-analysis q-comparison">
    <h3>继续训练对回报和停稳率的影响</h3>
    <p>{compared ? "对照两次评估的平均回报和停稳率，再检查末段各步的角度和角速度。" :
      <>先训练至 {guideBatch} 回合并保留快照，预测停稳率的变化方向，再追加 {guideBatch} 回合。</>}
      每次都用相同的 {cases.length} 组初态评估。</p>
    <div className="kn-row">
      <div className="kn-row">
        {compared && <button className="button primary" disabled={running} onClick={diagnose}>进入末段诊断 →</button>}
        <button className={needSnapshot || compared ? "button" : "button primary"} disabled={running || needSnapshot} onClick={() => setRemaining(count)}>
          {first ? "训练至" : "继续训练"} {first ? guideBatch : count} 回合
        </button>
        {(!first || saved) && <Snapshot lab={lab} primary={needSnapshot} />}
        <button className="kn-link" disabled={running || !trainer.updates} onClick={() => init(options)}>清空 Q 表</button>
      </div>
      <span>{saved ? saved.name : first ? "尚未保留快照" : "请先保留快照，再继续训练"}</span>
    </div>
    {saved && <p className="kn-note">{saved.sameRun ? "快照" : "上次训练的快照"}：{saved.note}。
      {needSnapshot && "本步需用当前策略替换已有快照。如需保留原快照，请切换到自由实验继续训练。"}</p>}
    <TrainingOptions lab={lab} score={score} />
  </section>;
}

export function EvaluationControls({ lab, guided }: { lab: LearningSession; guided: boolean }) {
  const { start, setStart, ref, setRef, references, disturbance, setDisturbance, saved } = lab;
  return (
    <div className="kn-eval">
      <h4>冻结回放</h4>
      <p className="kn-note">探索率为 0。切换初态、扰动或时间步均不更新 Q 表。</p>
      <label>初态<select aria-label="评估初态" value={start} onChange={e => setStart(+e.target.value)}>
        {cases.map((s, i) => <option key={i} value={i}>{s.q} rad · {s.dq} rad/s</option>)}
      </select></label>
      <label>对照 B<select value={ref} onChange={e => setRef(+e.target.value)}>
        {references.map((r, i) => <option value={i} key={r.name}>{r.name}</option>)}
      </select></label>
      {!guided && saved && <p className="kn-note">快照：{saved.note}。清空 Q 表后仍可对照。</p>}
      <label><input type="checkbox" checked={disturbance} onChange={e => setDisturbance(e.target.checked)} />
        {fmt(pulse.start * period, 2)} s 施加 {pulse.torque} N·m，持续 {Math.round(pulse.steps * period * 1000)} ms</label>
      {guided && <p className="kn-note">先比较 A、B 的角度和角速度，再用下方的末段记录判定轨迹 A 是否停稳。</p>}
    </div>
  );
}
