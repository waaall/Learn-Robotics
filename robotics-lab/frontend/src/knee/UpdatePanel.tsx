// 第 04 课的训练记录独立于冻结评估，避免用回放动作解释探索样本。
import { fmt } from "./Controls";
import { initial, knee, torques, type State } from "./model";
import { defaults, resetRange, Trainer } from "./training";
import { angleBins, speedBins } from "./bins";

function stateText(state: State) {
  return `q = ${fmt(state.q, 4)} rad，角速度 = ${fmt(state.dq, 4)} rad/s，上一力矩 = ${state.prev} N·m`;
}

export function UpdatePanel({ trainer, options }: { trainer: Trainer; options: typeof defaults }) {
  const last = trainer.last;
  const state = last?.frame.before ?? initial();
  const row = trainer.values(state);
  const visits = trainer.visits(state);
  const { alpha, gamma } = options;
  const f = last?.frame;
  return <section className="panel kn-analysis">
    <div className="kn-row">
      <h3>{last ? `最近一次训练更新 · 第 ${trainer.updates} 步` : "训练起点 · 全零 Q 表"}</h3>
      {last && <b className="kn-a">{last.explore ? "随机探索" : "最大估值选择"} · {last.frame.torque} N·m</b>}
    </div>
    <p>动作前：{stateText(state)}。</p>
    {last && f ? <>
      <p>动作后：{stateText(f.after)}。
        {f.terminated ? `角度越界，附加 ${knee.failure} 的代价，后继项置零。` :
          f.truncated ? "记录时间截断，保留重置前的后继最大估值。" : "回合继续。"}</p>
      <div className="kn-math">
        <span>目标 y　≈ {fmt(f.reward, 5)} + {fmt(gamma, 2)} × ({fmt(last.future, 5)}) = <b>{fmt(last.target, 5)}</b></span>
        <span>误差 δ　≈ {fmt(last.target, 5)} − ({fmt(last.old, 5)}) = <b>{fmt(last.delta, 5)}</b></span>
        <span>新 Q　 ≈ {fmt(last.old, 5)} + {fmt(alpha, 2)} × ({fmt(last.delta, 5)}) = <b>{fmt(last.value, 5)}</b></span>
      </div>
    </> : <p>执行「学习 1 步」后，此处将显示一次实际采样的奖励、后继最大估值和更新过程。上方曲线仅用于评估，不写入 Q 表。</p>}
    <div className="kn-scroll"><table aria-label="动作前状态对应的 Q 表行">
      <thead><tr><th>力矩 / N·m</th>{torques.map(t => <th key={t}>{t}</th>)}</tr></thead>
      <tbody>
        <tr><th>更新后估值</th>{row.map((value, i) =>
          <td key={i} data-selected={last?.action === i}>{fmt(value, 3)}</td>)}</tr>
        <tr><th>访问次数</th>{visits.map((n, i) =>
          <td key={i} data-selected={last?.action === i}>{n}</td>)}</tr>
      </tbody>
    </table></div>
    <p className="kn-note">表格对应最近一次更新前的状态，高亮列为本次动作。估值为零且访问次数为零表示尚未采样。</p>
    <details>
      <summary>状态分箱、探索与终止条件</summary>
      <p>角度偏差 q − q* 按 ±({angleBins.join("，")}) rad 分箱，角速度按 ±({speedBins.join("，")}) rad/s 分箱，
        零点两侧对称。表格有 {2 * angleBins.length + 1} × {2 * speedBins.length + 1} × {torques.length} 行，
        第三维为上一力矩，每行有 {torques.length} 个可选动作。</p>
      <p>首回合从零位静止开始，随后在 [0, {resetRange.maxAngle}) rad 内均匀抽取初角，
        在 [−{resetRange.maxSpeed}, {resetRange.maxSpeed}) rad/s 内均匀抽取初始角速度。ε 只控制训练时的均匀探索概率。
        训练和评估在最大值并列时均随机选择，评估采用独立的固定随机序列。</p>
      <p>每个决策步末检查工作区间 [{fmt(knee.minQ)}, {fmt(knee.maxQ)}] rad。
        超出区间立即终止；达到 {knee.steps} 步仅截断，使用末状态估值。</p>
    </details>
  </section>;
}
