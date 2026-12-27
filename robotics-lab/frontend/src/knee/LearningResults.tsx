// 第 04 课的冻结评估与趋势图。回放和对照均不推进训练随机序列。
import { useState } from "react";
import { TimeSeries } from "../timeseries";
import { fmt, HoldCriterion, pct } from "./Controls";
import { knee, metrics, period, rollout } from "./model";
import { cases, evaluate, pdGains } from "./training";
import { guideBatch, type LearningSession, type Progress } from "./useLearning";

export function ProgressChart({ history }: { history: Progress }) {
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

// 记录预测后仍可直接训练；只在同一快照的下一批结束后核对方向。
function Prediction({ lab, change }: { lab: LearningSession; change: number }) {
  const [choice, setChoice] = useState<number | null>(null);
  if (!lab.saved?.sameRun || lab.saved.episodes < guideBatch || lab.running) return null;
  if (!lab.atSnapshot) {
    if (choice === null) return null;
    return <p role="status">{choice === Math.sign(change) ? "与预测一致" : "与预测不同"}：
      相对快照，停稳率{change > 0 ? "上升" : change < 0 ? "下降" : "持平"}。</p>;
  }
  return <div className="q-choices">
    <b>预测继续训练后的停稳率</b>
    {["下降", "持平", "上升"].map((text, i) =>
      <button className="button" key={text} aria-pressed={choice === i - 1}
        onClick={() => setChoice(i - 1)}>{text}</button>)}
    {choice !== null && <span>已记录预测，可继续训练。</span>}
  </div>;
}

export function Assessment({ lab, guided }: { lab: LearningSession; guided: boolean }) {
  const { trainer, w, options: { gamma }, disturbance, start, references, saved } = lab;
  const candidates = [{ name: "当前 Q 表", policy: trainer.policy() }, ...references].map(({name, policy}) => ({
    name,
    group: evaluate(policy, disturbance, w, gamma),
    single: metrics(rollout(policy, cases[start], w, disturbance)),
  }));
  const current = candidates[0].group;
  // 第 0 行始终是当前表；引导对照取自保留的快照，尚未保存时用全零表。
  const reference = candidates[1 + lab.comparisonIndex];
  const snapshot = saved && reference.group;
  const lateWeight = gamma ** (knee.steps - knee.holdSteps);
  const full = <>
    <div className="kn-scroll"><table aria-label="冻结策略对照">
      <thead><tr><th>策略</th><th colSpan={4}>固定的 {cases.length} 组初态</th><th colSpan={3}>当前选定初态 {start + 1}</th></tr>
        <tr><th>同一力矩上限</th><th>平均 G₀</th><th>平均 RMSE / rad</th><th>停稳率</th><th>越界率</th>
          <th>超调 / rad</th><th>调节时间 / s</th><th>饱和率</th></tr></thead>
      <tbody>{candidates.map(({ name, group, single: result }, i) => {
        const { rmse, settled, failed, meanReturn } = group;
        return <tr key={name} data-selected={!i}>
          <th>{name}</th><td>{fmt(meanReturn)}</td><td>{fmt(rmse, 4)}</td>
          <td>{pct(settled)}</td><td>{pct(failed)}</td><td>{fmt(result.overshoot)}</td>
          <td>{result.failed ? "越界" : result.settling === null ? "未停稳" : fmt(result.settling, 2)}</td>
          <td>{pct(result.saturation)}</td>
        </tr>;
      })}</tbody>
    </table></div>
    <p>RMSE 为角度均方根误差，先计算每条记录的误差再取平均。越界轨迹按实际长度统计，提前终止可能缩短误差累计时间。
      各策略的 G₀ 统一采用当前权重和折扣。固定初态用于课堂对照，不能据此推断新目标或实机表现。</p>
    <p className="kn-callout">两种 PD 使用相同增益 Kp = {pdGains.kp}、Kd = {pdGains.kd}，不加重力补偿。
      量化 PD 输出与 Q 表相同的九档力矩，连续 PD 可输出档位之间的值。PD 仅用于评估，不提供训练动作。</p>
  </>;

  return <section className="panel kn-analysis">
    <div className="kn-row">
      <h3>策略对照 · {disturbance ? "外力扰动" : "无扰动"}</h3>
      <span>冻结评估 · 探索率 0</span>
    </div>
    {guided ? <div className="kn-scroll q-summary"><table aria-label="训练前后关键指标">
      <thead><tr><th>策略</th><th>平均回报 G₀</th><th>停稳数</th><th>停稳率</th></tr></thead>
      <tbody>{[reference, candidates[0]].map(({name, group}, i) => <tr key={name} data-selected={i === 1}>
        <th>{name}</th><td>{fmt(group.meanReturn)}</td>
        <td>{Math.round(group.settled * cases.length)}/{cases.length}</td><td>{pct(group.settled)}</td>
      </tr>)}</tbody>
    </table></div> : full}
    {guided && saved && <Prediction key={saved.note + disturbance} lab={lab} change={current.settled - reference.group.settled} />}
    {snapshot && (!guided || !lab.atSnapshot) && <p className="kn-callout">
      相对快照，当前策略平均回报变化 <b>{fmt(current.meanReturn - snapshot.meanReturn)}</b>，
      停稳率变化 <b>{fmt(100 * (current.settled - snapshot.settled), 1)} 个百分点</b>。
      {current.meanReturn > snapshot.meanReturn && current.settled < snapshot.settled &&
        <>本次回报上升，但停稳率下降。可在{guided ? "「末段诊断」" : "冻结回放"}中切换到力矩曲线，检查末段换档频率和角速度。</>}
    </p>}
    <p>末段停稳窗口从 {fmt((knee.steps - knee.holdSteps) * period, 2)} s 开始，此后第一笔奖励在 G₀ 中的权重为
      {" "}{gamma}<sup>{knee.steps - knee.holdSteps}</sup> ≈ <b>{lateWeight.toPrecision(3)}</b>。
      若折扣较强，早期跟踪改善可能抵消末段振荡增加的代价。</p>
    <HoldCriterion />
    {guided && <details><summary>展开全部指标、全零表与两种 PD 基线</summary>
      <div className="q-full">{full}</div></details>}
  </section>;
}
