// 第 12 课读数图：旧、新密度共享横轴；目标曲线按真实分段点绘制，不对折点做平滑。
import { fmt } from "./Controls";
import { standard, surrogate, type Gaussian } from "./ppoObjective";

export function Bells({old,current,u}:{old:Gaussian;current:Gaussian;u:number}) {
  const curves=[old,current];
  const low=Math.min(u,...curves.map(c=>c.mu-3.6*c.sigma));
  const high=Math.max(u,...curves.map(c=>c.mu+3.6*c.sigma));
  const x=(v:number)=>34+(v-low)/(high-low)*422;
  const density=(v:number,c:Gaussian)=>Math.exp(-.5*((v-c.mu)/c.sigma)**2)/(Math.sqrt(2*Math.PI)*c.sigma);
  const peak=Math.max(...curves.map(c=>density(c.mu,c)));
  const y=(v:number,c:Gaussian)=>172-142*density(v,c)/peak;
  return <figure className="pp-plot">
    <figcaption>压缩前的高斯密度　<span className="kn-a">━ 采集时</span>　<span className="kn-b">┄ 当前</span></figcaption>
    <svg viewBox="-10 0 500 210" role="img" aria-label="同一原始动作在新旧高斯分布中的位置">
      {[30,101,172].map((h,i)=><g key={h}>
        <path d={"M34 "+h+"H456"} stroke="var(--line)"/>
        <text x="31" textAnchor="end" y={h-4}>{fmt(peak*(1-i/2),2)}</text></g>)}
      <path d={"M"+x(u)+" 19V178"} stroke="var(--ink)" strokeDasharray="3 3"/>
      <text x={Math.max(55,Math.min(427,x(u)))} textAnchor="middle" y="14">u = {fmt(u)}</text>
      {curves.map((c,i)=>{
        const path=Array.from({length:201},(_,j)=>{
          const v=low+(high-low)*j/200;
          return (j?"L":"M")+x(v)+" "+y(v,c);
        }).join(" ");
        return <g key={i} color={i?"var(--b)":"var(--a)"}>
          <path d={path+"V172H34Z"} fill="currentColor" opacity=".075"/>
          <path d={path} stroke="currentColor" fill="none" strokeWidth="2.5" strokeDasharray={i?"7 3":undefined}/>
          <circle cx={x(u)} cy={y(u,c)} r={i?4:6} stroke="white" fill="currentColor"/>
          <text fill="currentColor" x={x(c.mu)} y={i?202:187} textAnchor="middle">μ {fmt(c.mu)}</text>
        </g>;
      })}
    </svg>
  </figure>;
}

export function ClipPlot({a,r,epsilon}:{a:number;r:number;epsilon:number}) {
  const method={...standard,epsilon};
  const get=(v:number)=>surrogate(v,a,method);
  const max=Math.max(2,r*1.12), limit=Math.max(1,Math.abs(a)*max);
  const x=(v:number)=>44+410*v/max, y=(v:number)=>114-92*v/limit;
  const lo=1-epsilon,hi=1+epsilon;
  const item=get(r);
  return <figure className="pp-plot">
    <figcaption>单项目标　<span style={{color:"#516486"}}>┄ 无裁剪</span>　<span className="kn-b">┄ 直接裁剪</span>　<span className="kn-a">━ PPO</span></figcaption>
    <svg viewBox="-30 0 520 252" role="img" aria-label="三类目标函数与当前位置的切线">
      <rect x={x(lo)} width={x(hi)-x(lo)} y="12" height="202" fill="#d7ebe9"/>
      {[limit,0,-limit].map(v=><g key={v}><path d={"M44 "+y(v)+"H454"} stroke="#afc2ce"/>
        <text x="39" y={y(v)+4} textAnchor="end">{fmt(v,1)}</text></g>)}
      {[0,lo,hi,max].map(v=><g key={v}><path d={"M"+x(v)+" 12V215"} stroke="var(--line)"/>
        <text x={x(v)} y={max>4 && v===lo?248:232} textAnchor="middle">{fmt(v,2)}</text></g>)}
      {(["raw","bounded","objective"] as const).map((key,i)=><polyline key={key}
        points={[0,lo,hi,max].map(v=>x(v)+","+y(get(v)[key])).join(" ")} fill="none"
        stroke={["#516486","var(--b)","var(--a)"][i]} strokeWidth={[6,4,2.5][i]} strokeDasharray={["4 6","10 4","none"][i]}/>)}
      <line x1={x(r)} x2={x(r)} y1="12" y2="215" stroke="var(--ink)" strokeDasharray="2 3"/>
      <line x1={x(r)-25} x2={x(r)+25} y1={y(item.objective-item.slope*max*25/410)}
        y2={y(item.objective+item.slope*max*25/410)} stroke="var(--ink)" strokeWidth="2"/>
      <circle cx={x(r)} cy={y(item.objective)} r="5" fill="var(--ink)" stroke="white"/>
    </svg>
    <small>横轴为密度比 ρ，阴影标出裁剪区间。黑线为所选分支斜率，折点处显示区间内侧。</small>
  </figure>;
}

export function RatioBins({ratios,epsilon}:{ratios:Float64Array;epsilon:number}) {
  const bins=Array<number>(21).fill(0);
  // 单独把恰等于闭区间上限的点归入左箱。
  for(const r of ratios) bins[Math.min(20,Math.floor(r*10)-Number(r===1+epsilon))]++;
  const peak=Math.max(...bins);
  return <figure className="pp-plot">
    <figcaption>密度比直方图 · 最高 {peak} 条　<span className="kn-b">橙色：区间外</span></figcaption>
    <svg viewBox="0 0 480 147" role="img" aria-label="当前方案的动作密度比直方图">
      {bins.map((count,i)=>{
        const height=100*count/peak;
        return <rect key={i} x={21+i*21} width={19} height={height} y={108-height}
          fill={Math.abs((i+.5)/10-1)>epsilon?"var(--b)":"var(--a)"}>
          <title>{i===20?"≥ 2":fmt(i/10,1)+" 至 "+fmt((i+1)/10,1)}：{count} 条</title>
        </rect>;
      })}
      <path d="M21 109H462" stroke="var(--muted)"/>
      {[0,1-epsilon,1,1+epsilon,2].map(v=><text key={v} x={21+v*210} textAnchor="middle" y={epsilon<.2 && v===1?142:126}>{v===2?"≥2":fmt(v,1)}</text>)}
    </svg>
  </figure>;
}
