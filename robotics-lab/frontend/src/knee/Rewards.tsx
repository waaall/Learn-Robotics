// 第 03 课：固定三条物理轨迹，只重算奖励、折扣和排序，避免混淆重计分与重新训练。
import { useState } from "react";
import { examples, knee, metrics, period, rescore, returns, rollout, weights } from "./model";
import { fmt, HoldCriterion, keys, pct, Slider, terms, type Score } from "./Controls";
import { Recorder } from "./Recorder";
import { defaults } from "./training";

export const initialScore: Score = { w: weights, gamma: defaults.gamma };
const recordings = examples.map(({ name, description, policy }) => {
  const frames = rollout(policy);
  return { name, description, frames, result: metrics(frames) };
});

function scoreTraces({ w, gamma }: Score) {
  return recordings.map(record => {
    const frames = rescore(record.frames, w);
    const values = returns(frames, gamma);
    return { ...record, frames, values, total: values[0] };
  });
}
type Recordings = ReturnType<typeof scoreTraces>;

function Rankings({ traces, focus, choose }: { traces: Recordings; focus: number; choose: (index: number) => void }) {
  const best = Math.max(...traces.map(t => t.total));
  const winners = traces.filter(t => t.total === best);
  const time = (s: number | null) => s === null ? "—" : fmt(s, 2);
  return <section className="panel kn-analysis">
    <div className="kn-row"><h3>固定轨迹 · 评分与运动质量</h3>
      <b className="kn-a">{winners.length > 1 ? "并列最高" : "最高回报"}：{winners.map(t => t.name).join("、")}</b>
    </div>
    <div className="kn-scroll"><table>
      <thead><tr><th>选择轨迹 A</th><th>回报 G₀</th><th>首次到达 / s</th><th>调节时间 / s</th>
        <th>超调 / rad</th><th>均方根误差 / rad</th><th>力矩饱和率</th></tr></thead>
      <tbody>{traces.map(({ name, description, result, total }, i) => (
        <tr key={name} data-selected={focus === i}>
          <th><button className="kn-link" onClick={() => choose(i)} aria-pressed={focus === i}>{name}</button>
            <small>{description}</small></th>
          <td><b>{fmt(total)}</b></td>
          <td>{time(result.first)}</td><td>{time(result.settling)}</td>
          <td>{fmt(result.overshoot)}</td><td>{fmt(result.rmse)}</td><td>{pct(result.saturation)}</td>
        </tr>
      ))}</tbody>
    </table></div>
    <HoldCriterion />
    <p className="kn-callout">切换「仅位置」与「默认权重」，比较回报排序。两种比例微分（PD）控制器都按位置误差和角速度计算力矩，
      均未使用重力补偿。改变评分参数不会改变这些既有轨迹。第 04 课可选用本课设置重新训练。</p>
  </section>;
}

function Calculation({ trace, cursor, gamma }: { trace: Recordings[number]; cursor: number; gamma: number }) {
  const i = Math.max(0, cursor - 1);
  const frame = trace.frames[i];
  const last = i + 1 === trace.frames.length;
  const next = trace.values[i + 1] ?? 0;
  const error = knee.goal - frame.after.q;
  const termsRaw = { position: error, speed: frame.after.dq, effort: frame.torque, change: frame.torque - frame.before.prev };
  const scales = { position: knee.angleScale, speed: knee.speedScale, effort: knee.limit, change: knee.limit };
  return <section className="panel kn-analysis">
    <div className="kn-row">
      <h3>{trace.name} · 第 {frame.step} 步的奖励分解</h3>
      <span>动作后 {fmt(frame.step * period, 2)} s</span>
    </div>
    <p>移动时间轴或点选曲线，查看对应的决策步。每项代价 = 权重 × (物理量 / 参考尺度)²。</p>
    <div className="kn-costs">
      {keys.map(k => <div key={k}>
        <span>{terms[k]}代价</span><strong>{fmt(frame.cost[k], 5)}</strong>
        <small>{fmt(termsRaw[k])} / {scales[k]} {k === "position" ? "rad" : k === "speed" ? "rad/s" : "N·m"}</small>
      </div>)}
    </div>
    <p>即时奖励 r = −Σ代价 = <b>{fmt(frame.reward, 5)}</b>。该步对 G₀ 的贡献为
      {" "}{fmt(gamma ** i, 5)} × ({fmt(frame.reward, 5)}) = <b>{fmt((gamma ** i) * frame.reward, 5)}</b>。</p>
    <p>从本步起的记录回报 G<sub>{i}</sub> = r + γG<sub>{i + 1}</sub> = {fmt(frame.reward, 5)}
      {" "}+ {fmt(gamma, 2)} × ({fmt(next, 5)}) ≈ <b>{fmt(trace.values[i], 5)}</b>。</p>
    <p className="kn-note">{last ? "当前为最后一步。" : ""}此处只统计记录窗口内的奖励，末步以后的回报记为 0。
      第 04 课中，外部时间截断仍需估计后续价值。</p>
  </section>;
}

export function Rewards({ score, setScore }: { score: Score; setScore: (s: Score) => void }) {
  const [focus, choose] = useState(0);
  const { gamma, w } = score;
  const traces = scoreTraces(score);
  const a = traces[focus], b = traces[focus === 0 ? 1 : 0];
  const controls = <>
    <div className="kn-row"><h4>奖励权重</h4>
      <button className="kn-link" onClick={() => setScore({ ...score, w: weights })}>默认权重</button>
    </div>
    <div className="kn-row">
      <button className="button" onClick={() => setScore({ ...score, w: { position: 1, speed: 0, effort: 0, change: 0 } })}>仅位置</button>
      <label>轨迹 A　<select value={focus} onChange={e => choose(+e.target.value)}>
        {traces.map((t, i) => <option value={i} key={t.name}>{t.name}</option>)}
      </select></label>
    </div>
    {keys.map(k => <Slider key={k} value={w[k]} label={terms[k]} min={0}
      max={k === "position" ? 3 : 1} step={k === "position" ? 0.1 : 0.01}
      onChange={value => setScore({ gamma, w: { ...w, [k]: value } })} />)}
    <Slider value={gamma} label="折扣因子 γ" min={0} max={1} step={0.01} onChange={gamma => setScore({ w, gamma })} />
    <div className="kn-row"><b>回报 G₀</b><strong className="kn-a">A {fmt(a.total, 2)}</strong>
      <strong className="kn-b">B {fmt(b.total, 2)}</strong></div>
    <p className="kn-note">1 秒后奖励的权重为 {pct(gamma ** (1 / period))}。</p>
  </>;
  return <Recorder title="奖励分解 · 轨迹重计分" a={a} b={b} controls={controls}>
    {cursor => <>
      <Rankings traces={traces} focus={focus} choose={choose} />
      <Calculation trace={a} cursor={cursor} gamma={gamma} />
    </>}
  </Recorder>;
}
