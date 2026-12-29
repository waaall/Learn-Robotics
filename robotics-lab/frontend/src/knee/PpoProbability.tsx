// 第 12 课的独立概率实验：离散样本重加权、高斯换元和分布差异。
import { useMemo, useState } from "react";
import { TimeSeries } from "../timeseries";
import { fmt, pct, Slider } from "./Controls";
import { logDensity, logJacobian, torqueOf } from "./gaussian";
import type { ScoredStep } from "./gaeBuffer";
import { distributionProbe, importance, lottery, repeats } from "./ppoProbe";
import { standard, type Gaussian } from "./ppoObjective";
import { Bells } from "./PpoPlots";
import { Hint, Prediction } from "./PpoGuide";

export function ImportanceLab() {
  const [config,set]=useState(lottery);
  const stats=useMemo(()=>importance(config),[config]);
  const columns=[["old","旧权重"],["current","新权重"],["values","动作评价"]] as const;
  return <section className="kn-analysis panel">
    <h3>02　重要性采样 · 用旧策略的抽样估计新期望</h3>
    <Hint>{stats.old[2] !== .01 ? "选择「稀有动作 C」，将单次样本数调到 10，观察首次抽到 C 的次数。" :
      <>首次抽到 C 共 {stats.counts[2]} 次，重加权标准差为 {fmt(stats.weighted.sd!,3)}。
        将样本数改为 {config.n === 4096 ? 10 : 4096}，对照相同种子下的波动。</>}</Hint>
    <p>用三种离散动作先做一次可枚举的检查。拖动权重后，同一分布内自动除以权重总和得到概率。
      只从旧分布采样，比较直接平均和逐项乘新旧概率比的结果。</p>
    <div className="pp-three">
      {config.values.map((_,i)=><div key={i} className="pp-stack">
        <b>动作 {String.fromCharCode(65+i)}　{pct(stats.old[i])} → {pct(stats.current[i])}</b>
        {columns.map(([k,label])=><Slider key={k} label={label+" "+String.fromCharCode(65+i)} value={config[k][i]}
          min={k==="values"?-10:1} max={k==="values"?10:100} step={1}
          onChange={v=>set({...config,[k]:config[k].map((x,j)=>i===j?v:x)})}/>)}
      </div>)}
    </div>
    <div className="kn-row">
      <label>单次样本数　<select value={config.n} onChange={e=>set({...config,n:+e.target.value})}>
        {[10,100,1000,4096].map(n=><option key={n}>{n}</option>)}</select></label>
      <label>采样种子　<select value={config.seed} onChange={e=>set({...config,seed:+e.target.value})}>
        {[42,43,44,45].map(n=><option key={n}>{n}</option>)}</select></label>
      <button className="button" onClick={()=>set({...lottery,n:config.n,seed:config.seed,old:[69,30,1]})}>稀有动作 C</button>
      <button className="button" onClick={()=>set(lottery)}>恢复三动作算例</button>
    </div>
    <Prediction key={stats.ratios[2]} prompt="动作 C 的新旧概率比与 1 相比"
      options={["小于 1", "等于 1", "大于 1"]} correct={Math.sign(stats.ratios[2] - 1) + 1}
      result={<>新概率 {pct(stats.current[2])} 除以旧概率 {pct(stats.old[2])}，得到 {fmt(stats.ratios[2],4)}。
        本次抽到 C 共 {stats.counts[2]} 次。切换样本数，比较重复试验的标准差。</>} />
    <div className="kn-scroll"><table aria-label="离散重加权">
      <thead><tr><th>动作</th><th>旧 p</th><th>新 q</th><th>比值 q / p</th><th>评价 f</th><th>新期望分项 q f</th><th>首次抽到</th><th>加权贡献</th></tr></thead>
      <tbody>{stats.old.map((p,i)=><tr key={i}><th>{String.fromCharCode(65+i)}</th>
        <td>{fmt(p,4)}</td><td>{fmt(stats.current[i],4)}</td><td>{fmt(stats.ratios[i],4)}</td><td>{config.values[i]}</td>
        <td>{fmt(stats.current[i]*config.values[i],4)}</td><td>{stats.counts[i]} 次</td>
        <td>{fmt(stats.counts[i]*stats.ratios[i]*config.values[i]/config.n,4)}</td></tr>)}</tbody>
    </table></div>
    <div className="pp-two">
      <TimeSeries title="首次试验 · 累计平均" unit="评价" xUnit="次" times={stats.direct.map((_,i)=>i+1)}
        series={[{name:"直接",values:stats.direct},{name:"重加权",values:stats.corrected},
          {name:"新期望",values:stats.direct.map(()=>stats.truth)}]}/>
      <div className="kn-math">
        <b>旧期望 {fmt(stats.base,4)}　新期望 {fmt(stats.truth,4)}</b>
        <span>首次直接平均 {fmt(stats.direct.at(-1)!,4)}　重加权 {fmt(stats.corrected.at(-1)!,4)}</span>
        <span>{repeats} 次试验 · 直接平均的均值 {fmt(stats.plain.mean,4)}，标准差 {fmt(stats.plain.sd!,4)}</span>
        <span>重加权的均值 {fmt(stats.weighted.mean,4)}，标准差 {fmt(stats.weighted.sd!,4)}</span>
        <span>离散 KL（旧 ‖ 新）= Σ p ln(p/q) ≈ {fmt(stats.kl,5)}</span>
      </div>
    </div>
    <p>稀有动作的权重较大。若一次都没抽到 C，其贡献为零；若恰好多抽几次，估计可能明显偏高。增大样本数再比较重复试验的标准差。</p>
  </section>;
}

function Parameters({current,set,old}:{current:Gaussian;set:(c:Gaussian)=>void;old:Gaussian}) {
  return <div className="pp-stack">
    <Slider label="当前均值 μ" min={Math.min(-2,Math.floor(current.mu))} max={Math.max(2,Math.ceil(current.mu))} step={.01} value={current.mu} onChange={mu=>set({...current,mu})}/>
    <Slider label="当前标准差 σ" min={.1} max={1.5} step={.01} value={current.sigma} onChange={sigma=>set({...current,sigma})}/>
    <div className="kn-row">
      <button className="button" onClick={()=>set({mu:old.mu,sigma:old.sigma})}>与旧策略重合</button>
      <span>旧 μ = {fmt(old.mu,4)}　旧 σ = {fmt(old.sigma,4)}</span>
    </div>
  </div>;
}

export function RatioLab({item,initial}:{item:ScoredStep;initial:Gaussian}) {
  const {u,output:old}=item.row;
  const [current,set]=useState(initial);
  const log=logDensity(u,current.mu,current.sigma);
  const correction=-logJacobian(u);
  const ratio=Math.exp(log-item.oldLog);
  return <section className="kn-analysis panel">
    <h3>03　连续动作 · 在同一个 u 上重算密度</h3>
    <Hint>{current.mu === old.mu && current.sigma === old.sigma ?
      "分布已重合。只移动当前均值，核对压缩前后两组对数密度差。" :
      <>当前对数密度差为 {fmt(log-item.oldLog,5)}。点击「与旧策略重合」，观察密度比和原力矩。</>}</Hint>
    <p>沿用实验 01 的第 {item.time} 行、环境 {item.env}。旧样本 u = {fmt(u,5)}，归一化动作 a = {fmt(Math.tanh(u),5)}，
      原力矩 {fmt(torqueOf(u),5)} N·m。只试调当前分布，不重新抽动作。</p>
    <div className="pp-two"><Bells old={old} current={current} u={u}/>
      <div className="pp-stack"><Parameters current={current} set={set} old={old}/>
        <button className="button" onClick={()=>set(initial)}>恢复所选检查点</button>
      </div>
    </div>
    <div className="kn-math">
      <span>旧 ln p(u) = {fmt(item.oldLog-correction,6)}，当前 ln p(u) = {fmt(log-correction,6)}</span>
      <span>共同修正 −ln(1 − a²) = {fmt(correction,6)}　→　旧 ln π = {fmt(item.oldLog,6)}，当前 ln π = {fmt(log,6)}</span>
      <b>ρ = exp({fmt(log,6)} − ({fmt(item.oldLog,6)})) ≈ {ratio<1e-4 || ratio>1e4 ? ratio.toExponential(5) : fmt(ratio,6)}</b>
      <span>关闭探索时的力矩中位数：{fmt(torqueOf(old.mu),4)} → {fmt(torqueOf(current.mu),4)} N·m。历史动作不变。</span>
    </div>
    <p>同一变换下密度比中的雅可比项相消。若把密度从归一化动作换成物理力矩，两边还会同时除以力矩上限，密度比仍然相同。</p>
  </section>;
}

export function KlLab({item}:{item:ScoredStep}) {
  const {output:old,u}=item.row;
  const [current,set]=useState<Gaussian>({mu:old.mu+old.sigma,sigma:old.sigma});
  const [n,count]=useState(1000), [seed,change]=useState(42);
  const report=useMemo(()=>distributionProbe(old,current,n,seed),[old,current,n,seed]);
  const rho=Math.exp(logDensity(u,current.mu,current.sigma)-item.oldLog);
  // 分解高斯 KL，分别显示尺度比和新均值下的期望平方距离。
  const logScale=Math.log(current.sigma/old.sigma);
  const squared=old.sigma**2+(old.mu-current.mu)**2;
  return <section className="kn-analysis panel">
    <h3>07　KL 散度 · 比较整条分布</h3>
    <Hint>{current.mu === old.mu && current.sigma === old.sigma ?
      "两条曲线重合。点击「同点等密度」，观察原动作处的两个圆点和曲线峰值的位置。" :
      Math.abs(rho-1) < 1e-9 ?
        <>所选动作的 ρ ≈ 1，整条分布的 KL 为 {report.exact.toPrecision(4)} nat。改变样本数，比较抽样估计与解析值。</> :
        "先点击「与旧策略重合」，记录 ρ 和旧到新 KL。"}</Hint>
    <p>独立试算环境 {item.env}、第 {item.time} 行的动作前状态。初始只将均值右移一个旧标准差。点击「同点等密度」，将均值关于原样本镜像，再比较单点 ρ 与整体 KL。</p>
    <div className="pp-two"><Bells old={old} current={current} u={u}/>
      <div className="pp-stack"><Parameters current={current} old={old} set={set}/>
        <div className="kn-row">
          <button className="button" onClick={()=>set({mu:2*u-old.mu,sigma:old.sigma})}>同点等密度</button>
          <button className="button" onClick={()=>set({mu:old.mu+old.sigma,sigma:old.sigma})}>均值右移 1σ</button>
        </div>
      </div>
    </div>
    <Prediction prompt="同一动作处的密度相等，能否据此判定两个分布重合？"
      options={["可以", "不能"]} correct={1}
      result={<>单点密度只约束一个位置。当前 ρ = {fmt(rho,5)}，旧到新 KL = {fmt(report.exact,5)} nat。
        分别点击「与旧策略重合」和「同点等密度」，比较两项读数。</>} />
    <div className="kn-costs">
      <div>所选动作 ρ<strong>{rho<1e-4 || rho>1e4?rho.toExponential(2):fmt(rho,5)}</strong></div>
      <div>KL（旧 ‖ 新）<strong>{fmt(report.exact,5)}</strong></div>
      <div>KL（新 ‖ 旧）<strong>{fmt(report.reverse,5)}</strong></div>
      <div>旧分布抽样估计<strong>{fmt(report.sample,5)}</strong></div>
    </div>
    <div className="kn-math">
      <span>按旧分布平均：(u − μ₁)² 的期望 = σ₀² + (μ₀ − μ₁)² = {fmt(old.sigma**2,6)} + {fmt((old.mu-current.mu)**2,6)} = {fmt(squared,6)}</span>
      <b>KL（旧 ‖ 新）= ln(σ₁ / σ₀) + 期望平方距离 / (2σ₁²) − ½
        ≈ {fmt(logScale,6)} + {fmt(squared/(2*current.sigma**2),6)} − 0.5 = {fmt(report.exact,6)} nat</b>
    </div>
    <div className="kn-row">
      <label>KL 样本数　<select value={n} onChange={e=>count(+e.target.value)}>
        {[10,100,1000,4096].map(k=><option key={k}>{k}</option>)}</select></label>
      <button className="button" onClick={()=>change(seed+1)}>更换抽样 · 种子 {seed}</button>
      <span>ρ 超出 [{1-standard.epsilon}, {1+standard.epsilon}]：{pct(report.outside)}</span>
    </div>
    <TimeSeries title="旧分布采样 · 对数密度差" unit="nat" xUnit="条" times={report.running.map((_,i)=>i+1)}
      series={[{name:"累计平均",values:report.running},{name:"解析 KL",values:report.running.map(()=>report.exact)}]}/>
    <p>解析值按旧分布积分。有限样本均值可能为负。这里只抽动作，没有这些新动作的 GAE 优势，因此只能统计密度比越界；实际平坦区比例由实验 08 的真实样本计算。</p>
  </section>;
}
