// 第 09 课：从实际采样路径选取某一步，沿回报、对数密度与参数梯度追踪同一条记录。
import { useState } from "react";
import { fmt, Slider } from "./Controls";
import { adam } from "./adam";
import { logScale } from "./gaussian";
import { knee } from "./model";
import { inputCount, type PolicyBatch, type PolicyConfig, type PolicyStep, type PolicyUpdate } from "./policyGradient";
import { inspectSample, inspectUpdate } from "./policyProbe";
import { Jump, PolicyUnit, Prediction } from "./PolicyGuide";

const f = (v: number) => fmt(v, 6);
const inputs = ["偏置", "角度权重", "速度权重", "上一力矩权重"];
const names = ["均值", "对数尺度"].flatMap(head => inputs.map(label => head + label));
type Distribution = { mu: number; sigma: number };

// 在压缩前的同一横坐标上比较两个密度。竖线始终跟随旧样本，不随新均值移动。
function DensityPlot({ before, after, u }: { before: Distribution; after?: Distribution; u: number }) {
  const series = after ? [before, after] : [before];
  const lo = Math.min(u, ...series.map(d=>d.mu-3.5*d.sigma));
  const hi = Math.max(u, ...series.map(d=>d.mu+3.5*d.sigma));
  const x = (v: number) => 36 + 342 * (v-lo)/(hi-lo);
  const peak = 1 / (Math.min(...series.map(d=>d.sigma)) * Math.sqrt(2*Math.PI));
  const y = (v: number, {mu,sigma}: Distribution) =>
    136 - 107 * Math.exp(-0.5*((v-mu)/sigma)**2) / (sigma*Math.sqrt(2*Math.PI)*peak);
  return <figure className="pg-density">
    <figcaption>压缩前的密度 p(u)　<span className="kn-b">采样时</span>{after && <span className="kn-a">　更新后</span>}</figcaption>
    <svg viewBox="0 0 414 166" role="img" aria-label="固定旧样本的高斯密度对照">
      <path d="M36 29H378" stroke="var(--line)" />
      <path d="M36 29V136H378" stroke="var(--muted)" fill="none" />
      <text x="29" y="34" textAnchor="end">{fmt(peak,1)}</text>
      <text x="29" y="140" textAnchor="end">0</text>
      {[lo, (lo+hi)/2, hi].map(v=><text key={v} x={x(v)} y="155" textAnchor="middle">{fmt(v,2)}</text>)}
      <path d={`M${x(u)} 20V136`} stroke="var(--ink)" strokeDasharray="3 3" />
      <text x={Math.max(64, Math.min(350, x(u)))} y="14" textAnchor="middle">u = {fmt(u,4)}</text>
      {series.map((d,i)=>{
        const color = i ? "var(--a)" : "var(--b)";
        const points = Array.from({length:161}, (_,k)=>{
          const v = lo + (hi-lo)*k/160;
          return `${x(v)},${y(v,d)}`;
        });
        return <g key={i}>
          <polyline points={points.join(" ")} stroke={color} fill="none" strokeWidth="2.5" strokeDasharray={after&&!i?"5 3":undefined}/>
          <circle cx={x(u)} cy={y(u,d)} r={i?3.5:5} fill={color} />
        </g>;
      })}
    </svg>
  </figure>;
}

type TraceProps = {
  batch: PolicyBatch; update?: PolicyUpdate; config: PolicyConfig;
  busy: boolean; advance: () => void;
};

function Gradient({batch, update, row, config, busy, advance}: TraceProps & {row: PolicyStep}) {
  const [index, choose] = useState(0);
  const [epsilon, change] = useState(1e-5);
  const [rate, setRate] = useState(0.001);
  const { u, output, weight } = row;
  const { mu, sigma, x, raw } = output;
  const info = inspectSample(batch, row, index, epsilon, rate);
  const next = update && inspectUpdate(update, row, index);
  const scale = index >= inputCount;
  const score = scale ? info.score.raw : info.score.mu;
  const summands = (offset: number) => x.map((v,i)=>`(${f(batch.before[i+offset])} × ${f(v)})`).join(" + ");
  return <section className="panel kn-analysis">
    <div className="kn-row">
      <h3>04　单项梯度与整批更新</h3>
      <label>检查参数　<select aria-label="检查参数" value={index} onChange={e=>choose(+e.target.value)}>
        {names.map((name,i)=><option key={name} value={i}>{name}</option>)}
      </select></label>
    </div>
    <div className="pg-sample">
      <DensityPlot before={output} after={next?.next} u={u} />
      <div>
        <h4>同一状态、同一采样值</h4>
        <p>均值 μ = {f(mu)}，标准差 σ = {f(sigma)}。<br/>
          z = {f(info.score.z)}，u = μ + σz ≈ {f(u)}。<br/>
          a = tanh(u) ≈ {f(Math.tanh(u))}，执行 {f(row.frame.torque)} N·m。</p>
        <p>图中纵轴是 u 的密度。训练用归一化动作 a 的对数密度，换元后 ln π = ln p(u) − ln(1 − a²) ≈ <b>{f(info.log)}</b>。</p>
        {next && <p className="kn-a">更新后 μ = {f(next.next.mu)}，σ = {f(next.next.sigma)}。固定旧 u 重算 ln π = <b>{f(next.log)}</b>。</p>}
      </div>
    </div>
    <details className="pg-details">
      <summary>展开前向计算：三项观测与两个输出</summary>
      <p>角度偏差、角速度与上一力矩分别除以 {knee.angleScale} rad、{knee.speedScale} rad/s、{knee.limit} N·m。第一项 1 对应偏置。</p>
      <div className="kn-math">
        <span>μ = {summands(0)} ≈ {f(mu)}</span>
        <span>h = {summands(inputCount)} ≈ {f(raw)}</span>
        <span>ln σ = clip(h, {logScale.min}, {logScale.max}) ≈ {f(output.logSigma)}</span>
      </div>
    </details>
    <h4>固定 u 和评分，仅对分布参数求导</h4>
    <p>固定的是已执行的样本。试算新参数时，标准化距离 z = (u − μ) / σ 会变化，变换修正项保持不变。</p>
    <div className="kn-math">
      <span>单项损失 = −w × ln π = −({f(weight)}) × ({f(info.log)}) ≈ {f(info.loss)}</span>
      <span>∂ ln π / ∂μ = z / σ ≈ {f(info.score.mu)}　　∂ ln π / ∂ ln σ = z² − 1 ≈ {f(info.score.logSigma)}</span>
      {!info.score.active && <span>尺度输出达到或超出限幅，∂ ln π / ∂h 在本实现中取 0。</span>}
      <b>{names[index]}梯度 = −w × {scale?"∂ ln π / ∂h":"∂ ln π / ∂μ"} × 输入
        = −({f(weight)}) × ({f(score)}) × ({f(x[index%inputCount])}) ≈ {f(info.local)}</b>
    </div>
    <div className="kn-row">
      <label>中心差分 ε　<select value={epsilon} onChange={e=>change(+e.target.value)}>
        {[1e-5, 0.01, 0.5].map(v=><option key={v}>{v}</option>)}
      </select></label>
      <span>数值梯度 <b>{f(info.numerical)}</b>　绝对差 {Math.abs(info.numerical-info.local).toExponential(2)}</span>
    </div>
    <p className="kn-note">只移动所选参数，分别得到损失 {fmt(info.plus,8)} 和 {fmt(info.minus,8)}。相减后除以 2ε。
      大步长可能跨过尺度限幅点。试算不改变训练权重。</p>
    <div className="kn-row">
      <h4>单项试算 · 只改{names[index]}</h4>
      <label>试算学习率　<select aria-label="试算学习率" value={rate} onChange={e=>setRate(+e.target.value)}>
        {[0.0001,0.001,0.01].map(v=><option key={v}>{v}</option>)}
      </select></label>
    </div>
    <p>仅用这一项做普通梯度下降。正评分时，提高该动作的对数密度可降低损失；负评分时方向相反。
      梯度只描述局部变化。固定首批轨迹 1 的首步，选均值偏置，将试算学习率从 0.001 改为 0.01，比较损失。</p>
    <Prediction key={[index,rate,info.loss,info.trialLoss].join(":")} prompt="按当前试算学习率只改这一个参数，单项损失如何变化？"
      options={["降低", "升高", "不变"]} correct={info.trialLoss < info.loss ? 0 : info.trialLoss > info.loss ? 1 : 2}
      result={<>损失从 {f(info.loss)} 变为 {f(info.trialLoss)}。比较新旧均值与固定样本的距离，并核对标准差。</>} />
    <div className="kn-math">
      <span>副本参数 = {f(batch.before[index])} − {rate} × ({f(info.local)}) ≈ {f(info.trialValue)}</span>
      <b>ln π：{f(info.log)} → {f(info.trialLog)}　　单项损失：{f(info.loss)} → {f(info.trialLoss)}</b>
    </div>
    <h4>实际训练 · 每条轨迹内求和，再对 {batch.count} 条轨迹取平均</h4>
    <div className="kn-math">
      <span>当前项 {f(info.local)} ÷ {batch.count} ≈ {f(info.contribution)}，其他项合计 {f(info.others)}</span>
      <b>整批梯度 ≈ {f(batch.gradient[index])}　　参数原值 {f(batch.before[index])}</b>
      {update && next && <>
        <span>第 {update.round} 轮校正一阶矩 {f(next.m)}，校正二阶矩 {f(next.v)}</span>
        <span>Adam 改变量 = −{config.lr} × ({f(next.m)}) / (√{f(next.v)} + {adam.eps}) ≈ {f(next.delta)}</span>
        <b>参数新值 {f(update.after[index])}</b>
      </>}
    </div>
    {next ? <p className="kn-callout">本项权重 w = {f(weight)}，整批更新后该样本的对数密度变化 {f(next.log-info.log)}。
      {weight*(next.log-info.log)<0 ? "变化方向与单项优化的局部方向相反。":"可切换另一条轨迹检查变化方向。"}
      其他样本也参与同一次更新，图中的两条曲线使用全部参数。</p> :
      <div className="kn-row"><p>首批已采集 {batch.steps} 步。执行一次整批 Adam 更新后，实验 05 将从第 1 轮续训。</p>
        <button className="button primary" disabled={busy} onClick={advance}>更新 1 轮</button></div>}
    {next && <Jump to="train">查看训练进度与检查点 →</Jump>}
  </section>;
}

export function PolicyTrace({ latest, showFirst, switchBatch, ...props }: TraceProps & {
  latest: number; showFirst: boolean; switchBatch: (first: boolean) => void;
}) {
  const { batch, update, config } = props;
  const [groupIndex,setGroup] = useState(0);
  const [pathIndex,setPath] = useState(0);
  const [cursor,seek] = useState(0);
  const group = batch.trajectories[groupIndex], path = group[pathIndex];
  const t = Math.min(cursor, path.length-1);
  const row = path[t], start = path[0].frame.before;
  // 这组起点回报的经验离散程度使用全部轨迹；留一基线仍排除所选轨迹。
  const mean = group.reduce((sum,p)=>sum+p[0].future,0)/group.length;
  const spread = Math.sqrt(group.reduce((sum,p)=>sum+(p[0].future-mean)**2,0)/group.length);
  const record = `第 ${update?.round ?? 1} 批 · 第 ${groupIndex+1} 组 · 轨迹 ${pathIndex+1} · 第 ${t+1} 步`;
  const batches = latest > 1 && <div className="kn-switch">
    <button aria-pressed={showFirst} onClick={()=>switchBatch(true)}>首批</button>
    <button aria-pressed={!showFirst} onClick={()=>switchBatch(false)}>最新批次</button>
  </div>;
  function selectPath(i: number) {
    setPath(i);
    seek(Math.min(t,group[i].length-1));
  }
  return <>
    <PolicyUnit id="paths">
      <section className="panel kn-analysis">
        <div className="kn-row">
          <h3>03　同一起点的轨迹与相对评分</h3>
          {batches}
          <label>起点组　<select value={groupIndex} onChange={e=>{setGroup(+e.target.value);seek(0);}}>
            {batch.trajectories.map((_,i)=><option key={i} value={i}>第 {i+1} 组</option>)}
          </select></label>
        </div>
        <p>第 {update?.round ?? 1} 轮用同一套参数采集 {config.groups} 组，每组 {config.paths} 条轨迹。第 {groupIndex+1} 组从
          角度 {f(start.q)} rad、速度 {f(start.dq)} rad/s 出发。每条轨迹独立采样力矩，后续状态可以不同。前两项实验的动作与参数不传入训练。</p>
        <p className="kn-note">本组起点回报均值 {f(mean)}，标准差 {f(spread)}（方差分母为 {group.length}）。
          这里统计整条轨迹的回报波动，动作分布的 σ 衡量单步采样的离散程度。</p>
        <div className="pg-step">
          <Slider label="轨迹步号" min={1} max={path.length} step={1} value={t+1} onChange={v=>seek(v-1)} />
          <button className="button" onClick={()=>seek(0)}>回到首步</button>
        </div>
        <Prediction key={record} prompt={`轨迹 ${pathIndex+1} 第 ${t+1} 步的权重 w 是正、负还是零？`}
          options={["正", "负", "零"]} correct={row.weight>0?0:row.weight<0?1:2}
          result={<>G = {f(row.future)}，b = {f(row.base)}。本步外层折扣 {fmt(row.discount,8)} 为正，权重与 G − b 同号。</>} />
        <div className="kn-scroll"><table aria-label="同组轨迹的相对评分">
          <thead><tr><th>选取样本</th><th>总步数</th><th>力矩 / N·m</th><th>即时奖励</th><th>后续回报 G</th><th>基线 b</th><th>G − b</th></tr></thead>
          <tbody>{group.map((p,i)=>{
            const r = p[t];
            return <tr key={i} data-selected={i===pathIndex}>
              <th><button className="kn-link" aria-pressed={i===pathIndex} onClick={()=>selectPath(i)}>轨迹 {i+1}</button></th>
              <td>{p.length}{p.at(-1)!.frame.terminated?" · 越界":""}</td>
              {r ? <><td>{f(r.frame.torque)}</td><td>{f(r.frame.reward)}</td><td>{f(r.future)}</td>
                <td>{f(r.base)}</td><td>{f(r.future-r.base)}</td></> : <td colSpan={5}>已结束，后续回报按 0 计</td>}
            </tr>;
          })}</tbody>
        </table></div>
        <p>{config.baseline ? "基线取同组其余轨迹同一时刻的平均回报，不含自身。它只按起点和时间分组，未估计当前状态的价值。" :
          "已关闭基线，直接用回报计算权重。"} 只累计本课 {knee.steps} 步窗口内的奖励，越界当步计入惩罚。</p>
        <div className="kn-math">
          <span>轨迹 {pathIndex+1} · 第 {t+1} 步　G = {f(row.frame.reward)} + {config.gamma} × ({f(path[t+1]?.future ?? 0)}) ≈ {f(row.future)}</span>
          {config.baseline && <span>b = ({group.filter((_,i)=>i!==pathIndex).map(p=>f(p[t]?.future ?? 0)).join(" + ")}) / {group.length-1} ≈ {f(row.base)}</span>}
          <b>从起点计的权重 w = {config.gamma}<sup>{t}</sup> × ({f(row.future)} − ({f(row.base)})) ≈ {f(row.weight)}</b>
        </div>
        <p className="kn-note">第 {t+1} 步对应 t = {t}，外层折扣为 {f(row.discount)}。回报 G 已含当前奖励。
          外层折扣将它换算到起点。实验 04 使用选中行的动作与评分。</p>
        <Jump to="gradient">用轨迹 {pathIndex+1} 第 {t+1} 步核对梯度 →</Jump>
      </section>
    </PolicyUnit>
    <PolicyUnit id="gradient">
      <div className="kn-row pg-record">
        <b>{record}</b>
        {batches}
        <label>轨迹　<select aria-label="梯度样本轨迹" value={pathIndex} onChange={e=>selectPath(+e.target.value)}>
          {group.map((_,i)=><option key={i} value={i}>轨迹 {i+1}</option>)}
        </select></label>
        <button className="button" onClick={()=>seek(0)}>回到首步</button>
        <Jump to="paths">更换起点与步号 →</Jump>
      </div>
      <Gradient {...props} row={row} />
    </PolicyUnit>
  </>;
}
