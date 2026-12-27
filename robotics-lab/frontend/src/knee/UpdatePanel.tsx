// 第 04 课的训练记录独立于冻结评估。示意图、代入式和表格读取同一次实际采样。
import { useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { fmt, Slider } from "./Controls";
import { KneeFigure } from "./KneeFigure";
import { initial, knee, period, torques, type State } from "./model";
import { defaults, resetRange, type Trainer, type Update } from "./training";
import { angleBins, speedBins } from "./bins";
import { initialDemo } from "./useLearning";

function stateText(state: State) {
  return `q = ${fmt(state.q, 4)} rad，角速度 = ${fmt(state.dq, 4)} rad/s，上一力矩 = ${state.prev} N·m`;
}

// 仅在本次转移上替换学习率，不调用采样器，也不写入训练参数或表格。
function Trial({ update, alpha }: { update: Update; alpha: number }) {
  const [rate, setRate] = useState(alpha);
  return <div className="q-trial">
    <Slider label="独立试算 · 学习率 α" value={rate} min={0} max={1} step={0.01} onChange={setRate} />
    <output>试算 Q = <b>{fmt(update.old + rate * update.delta, 5)}</b>　已写入 {fmt(update.value, 5)}</output>
    <span>不修改 Q 表</span>
  </div>;
}

export function UpdatePanel({ trainer, options, controls, notes }: {
  trainer: Trainer; options: typeof defaults; controls: ReactNode; notes?: ReactNode;
}) {
  const last = trainer.last;
  const f = last?.frame;
  const state = f?.before ?? initial();
  const pose = f?.after ?? state;
  const row = trainer.values(state);
  const best = Math.max(...row);
  const visits = trainer.visits(state);
  const { alpha, gamma } = options;
  const viewport = useRef<HTMLDivElement>(null);
  const selected = useRef<HTMLTableCellElement>(null);
  // 窄屏只移动表格内部的水平滚动条，保持当前操作和推导的纵向位置。
  useLayoutEffect(() => {
    const box = viewport.current;
    const cell = selected.current;
    if (!box || box.scrollWidth <= box.clientWidth) return;
    box.scrollLeft = cell ? cell.offsetLeft - (box.clientWidth - cell.offsetWidth) / 2 : 0;
  }, [trainer.updates]);
  return <section className="panel kn-analysis q-update">
    <div className="kn-row">
      <h3>在线训练 · {last ? `最近一次训练更新 · 第 ${trainer.updates} 步` : "从全零 Q 表开始"}</h3>
      <span className="q-label">训练采样　/　写入 Q 表</span>
    </div>
    {controls}
    <div className="q-split">
      <div className="q-pose">
        <div className="kn-row">
          <b>{f ? `回合内第 ${f.step} 步 · 动作后` : "初始状态"}</b>
          <span>每步 {period * 1000} ms</span>
        </div>
        <KneeFigure q={pose.q} dq={pose.dq} torque={pose.prev} goal={knee.goal} />
      </div>
      <div className="q-sample">
        {last && <h4 className="kn-a">{last.explore ? "随机探索" : "最大估值选择"} · {last.frame.torque} N·m
          <span>即时奖励 r = {fmt(last.frame.reward, 5)}</span></h4>}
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
          {trainer.updates === 1 && <p className="kn-note">本次训练首步为 {f.torque} N·m，全零表冻结评估首步为
            {" "}{initialDemo.frames[0].torque} N·m。两次采样使用独立的随机序列，计算时只代入训练记录。</p>}
        </> : <>
          <h4>追踪一次实际更新</h4>
          <p>点击「学习 1 步」，观察力矩作用后的角度、角速度和即时奖励。用奖励和下一行的最大估值计算目标，
            再按学习率 α 修正本行选中档位的估值。</p>
          <p className="kn-note">本次按训练探索率 ε = {options.epsilon} 选档，采样结果写入下表。</p>
        </>}
        {notes}
      </div>
    </div>
    <div className="kn-scroll" ref={viewport}><table aria-label="动作前状态对应的 Q 表行">
      <thead><tr><th>力矩 / N·m</th>{torques.map((t, i) =>
        <th key={t} ref={last?.action === i ? selected : null} data-selected={last?.action === i}>{t}</th>)}</tr></thead>
      <tbody>
        {last && <tr><th>更新前估值</th>{row.map((value, i) =>
          <td key={i} data-selected={last.action === i}>{last.action === i ? fmt(last.old, 5) : fmt(value)}</td>)}</tr>}
        <tr><th>{last ? "更新后估值" : "初始估值"}</th>{row.map((value, i) =>
          <td key={i} data-selected={last?.action === i}>{fmt(value, last?.action === i ? 5 : 3)}</td>)}</tr>
        <tr><th>访问次数</th>{visits.map((n, i) =>
          <td key={i} data-selected={last?.action === i}>{n}</td>)}</tr>
      </tbody>
    </table></div>
    <p className="kn-note">表格对应动作前的状态，高亮列为本次动作。估值为零且访问次数为零表示尚未采样。</p>
    {last && <p>若再次遇到这一行，关闭探索后可选的最大估值档位为
      {" "}<b>{torques.filter((_, i) => row[i] === best).join("、")} N·m</b>。
      {last.value < best ? "本次动作的更新值低于行内最大值。" : "本次动作仍在最大值档位中。"}</p>}
    {last && <Trial key={trainer.updates} update={last} alpha={alpha} />}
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
