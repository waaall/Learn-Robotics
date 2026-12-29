// 同一组噪声经高斯采样和力矩映射后分别分箱，用颜色追踪落入指定区间的同一批样本。
import { useMemo, useState } from "react";
import { fmt, Slider } from "./Controls";
import { logDensity, nearLimit, normal, torqueOf } from "./gaussian";
import { knee, torques } from "./model";
import { defaults, random } from "./training";
import { Prediction } from "./PolicyGuide";

const initial = { mu: 0.4, sigma: 0.3, seed: defaults.seed };
const sampleCount = 4096;
const percent = (v: number) => `${fmt(v*100,2)}%`;

// 在力矩坐标上用中点法求面积。logDensity 对应归一化动作，换成物理单位需再除以力矩上限。
function intervalMass(low: number, high: number, mu: number, sigma: number) {
  const parts = 128;
  const width = (high-low)/parts;
  let sum = 0;
  for (let i = 0; i < parts; i++) {
    const u = Math.atanh((low + (i + 0.5)*width) / knee.limit);
    sum += Math.exp(logDensity(u, mu, sigma)) / knee.limit;
  }
  return sum * width;
}

type Sample = { u: number; torque: number; inside: boolean };

function Histogram({ samples, axis, extent, title }: {
  samples: Sample[]; axis: "u" | "torque"; extent: number; title: string;
}) {
  const bins = Array.from({ length: 40 }, () => ({ count: 0, inside: 0 }));
  const width = 2 * extent / bins.length;
  for (const sample of samples) {
    const i = Math.min(bins.length-1, Math.floor((sample[axis]+extent)/width));
    bins[i].count++;
    if (sample.inside) bins[i].inside++;
  }
  // 高度按频率除以各自的箱宽归一化。橙色部分只累计命中区间的样本，避免跨箱误计。
  const peak = Math.max(...bins.map(b => b.count));
  const height = (n: number) => 108*n/peak;
  const bar = 300/bins.length;
  return <div>
    <h4>{title}　<small>箱宽 {Number(fmt(width))}</small></h4>
    <svg viewBox="0 0 378 157" role="img" aria-label={title}>
      {[0,0.5,1].map(v => <g key={v}>
        <path d={`M52 ${122-108*v}H352`} stroke="var(--line)" />
        <text x="44" y={126-108*v} textAnchor="end">{v ? fmt(v*peak/(samples.length*width)) : 0}</text>
      </g>)}
      {bins.map(({ count, inside },i) => <g key={i}>
        <title>{fmt(i*width-extent,2)} 至 {fmt((i+1)*width-extent,2)}：{count} 项，其中 {inside} 项落在橙色区间</title>
        <rect x={52+i*bar} y={122-height(count)} width={bar} height={height(count)} fill="var(--a)" />
        <rect x={52+i*bar} y={122-height(inside)} width={bar} height={height(inside)} fill="#ce7232" />
      </g>)}
      {[-1,-0.5,0,0.5,1].map(v => <text key={v} x={202+150*v} y="146" textAnchor="middle">{extent*v}</text>)}
    </svg>
  </div>;
}

export function PolicyDistribution({ low, high }: { low: number; high: number }) {
  const [mu, setMu] = useState(initial.mu);
  const [sigma, setSigma] = useState(initial.sigma);
  const [seed, setSeed] = useState(initial.seed);
  const noise = useMemo(() => {
    const draw = random(seed);
    return Array.from({ length: sampleCount }, () => normal(draw));
  }, [seed]);
  const samples = noise.map(z => {
    const u = mu + sigma*z;
    const torque = torqueOf(u);
    return { u, torque, inside: torque >= low && torque < high };
  });
  const { u, torque } = samples[0];
  const logP = logDensity(u,mu,sigma);
  const extent = Math.ceil(Math.max(...samples.map(s => Math.abs(s.u))));
  const hits = samples.filter(s => s.inside).length;
  const near = samples.filter(s => nearLimit(s.torque)).length;
  const mass = intervalMass(low, high, mu, sigma);
  const probability = mass < 0.00001 ? "小于 0.001%" : "约 " + fmt(100*mass,3) + "%";
  function reset() {
    setMu(initial.mu);
    setSigma(initial.sigma);
    setSeed(initial.seed);
  }
  return <section className="panel kn-analysis">
    <div className="kn-row">
      <h3>02　从高斯分布到连续力矩</h3>
      <div className="kn-row">
        <button className="button" onClick={() => setSeed(seed+1)}>换一批噪声</button>
        <button className="button" onClick={reset}>恢复初始分布</button>
      </div>
    </div>
    <p>DQN 在 {torques.length} 列估值中选一档。连续策略用同样的观测计算均值 μ 和对数标准差 ln σ，再采样力矩。
      先手动设置分布，观察同一批标准正态噪声 z 的变换。此处的滑块不更新网络。</p>
    <div className="pi-pair">
      <Slider label="均值 μ" min={-1.5} max={1.5} step={0.05} value={mu} onChange={setMu} />
      <Slider label="标准差 σ" min={0.05} max={1.6} step={0.05} value={sigma} onChange={setSigma} />
    </div>
    <Prediction key={mu + ":" + sigma} prompt="固定 μ 和 σ，换一批噪声后，哪一项必定保持不变？"
      options={["命中次数", "理论区间概率"]} correct={1}
      trial={{value:seed, target:seed+1, action:"换样验证", apply:setSeed}}
      result={<>区间 [{low}, {high}) N·m 的理论概率仍{probability}。新一批 {sampleCount} 次采样命中 {hits} 次，频率为 {percent(hits/sampleCount)}。</>} />
    <div className="kn-math">
      <span>种子 {seed} · 样本 1　u = μ + σz = {mu} + {sigma} × ({fmt(noise[0],6)}) ≈ {fmt(u,6)}</span>
      <b>a = tanh(u) ≈ {fmt(Math.tanh(u),6)}　→　τ = {knee.limit}a ≈ {fmt(torque,6)} N·m</b>
      <span>ln π(a) ≈ {fmt(logP,6)}　·　p<sub>τ</sub>(τ) = π(a) / {knee.limit} ≈ {fmt(Math.exp(logP)/knee.limit,6)} (N·m)⁻¹</span>
    </div>
    <div className="pi-pair">
      <Histogram samples={samples} axis="u" extent={extent} title="压缩前 · u" />
      <Histogram samples={samples} axis="torque" extent={knee.limit} title="执行力矩 · τ / N·m" />
    </div>
    <p className="kn-note">纵轴为样本密度（箱内频率 ÷ 箱宽），每张图独立缩放。两图的
      <b className="kn-b">橙色</b>标记同一组样本：u 在 [{fmt(Math.atanh(low/knee.limit),4)}, {fmt(Math.atanh(high/knee.limit),4)}) 内，
      映射到 [{low}, {high}) N·m。连续分布恰好取某一点的概率为零，区间概率由密度曲线下的面积给出。</p>
    <p className="kn-callout">区间频率 <b>{hits} / {samples.length} ≈ {percent(hits/samples.length)}</b>，
      理论概率（数值积分）{probability}。
      近限比例（|τ| 达到上限的 95% 及以上）<b>{percent(near/samples.length)}</b>。
      固定 μ，把 σ 调到 1，再比较中间区间与近限样本的占比。</p>
  </section>;
}
