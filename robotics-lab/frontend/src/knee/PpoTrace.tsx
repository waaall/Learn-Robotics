// 从真实采样记录读出动作和密度。批次与更新次数可切换，手动试算不写入参数。
import { memo, useMemo, useState } from "react";
import { fmt, pct, Slider } from "./Controls";
import { policyDefaults } from "./policyGradient";
import { evaluateItem, standard, surrogate } from "./ppoObjective";
import { examples, trace } from "./ppoProbe";
import { demoBatches, firstCheck, frozenBatch, protocol, type FrozenBatch } from "./ppoTraining";
import { Bells, ClipPlot } from "./PpoPlots";
import { ImportanceLab, RatioLab, KlLab } from "./PpoProbability";
import { Hint, Jump, PpoUnit, Prediction } from "./PpoGuide";
import { GradientLab, Parameter } from "./PpoGradient";

function FirstStep({data}:{data:FrozenBatch}) {
  const [i,set]=useState(0);
  const result=useMemo(()=>firstCheck(data),[data]);
  const {gae,ppo,gradient,ratios}=result;
  const difference=(a:Float64Array,b:Float64Array)=>Math.max(...a.map((v,k)=>Math.abs(v-b[k])));
  return <section className="kn-analysis panel">
    <div className="kn-row"><h3>04　复算第 11 课与 PPO 的首次更新</h3>
      <Parameter index={i} choose={set}/></div>
    <Hint>切换「检查参数」，逐项核对两行。当前梯度相差 {Math.abs(gae.gradient[i]-gradient[i]).toExponential(2)}。
      {data.number === demoBatches[0] ? <Jump to="sample">回到实验 01 选择第 10 批 →</Jump> :
        "本批保留了此前的 Adam 历史矩，再比较两行的更新后参数。"}</Hint>
    <p>重新生成第 {data.number} 批。两条路径从同一份采集参数和相同 Adam 历史出发。第 11 课直接乘对数密度梯度，PPO 先求密度比再求导。此处固定在本批第一次更新，不受实验 01 的更新次数影响。</p>
    <div className="kn-scroll"><table aria-label="首次更新梯度核对">
      <thead><tr><th>路径</th><th>整批梯度</th><th>更新前</th><th>更新后</th><th>变化量</th></tr></thead>
      <tbody>{([["第 11 课 GAE",gae.gradient,gae.after],["PPO-Clip",gradient,ppo.params]] as const).map(([name,g,p])=>{
        const value=p[i];
        return <tr key={name}><th>{name}</th><td>{fmt(g[i],8)}</td>
          <td>{fmt(gae.before[i],8)}</td><td>{fmt(value,8)}</td><td>{fmt(value-gae.before[i],8)}</td></tr>;
      })}</tbody>
    </table></div>
    <div className="kn-math">
      <span>全部 {ratios.length} 个初始 ρ 的范围 [{fmt(Math.min(...ratios),6)}, {fmt(Math.max(...ratios),6)}]</span>
      <b>所有参数 · 梯度最大绝对差 {difference(gae.gradient,gradient).toExponential(2)}　更新后最大绝对差 {difference(gae.after,ppo.params).toExponential(2)}</b>
    </div>
    <p>两种损失值无需相同。ρ = 1 时，∂ρ/∂θ = ∂ ln π/∂θ，逐项梯度一致。第 12 课保留 γᵗ 外层折扣，整批仍除以 {protocol.columns} 个环境。</p>
  </section>;
}

function Clipping({advantage,ratio,source}:{advantage:number;ratio:number;source:string}) {
  const sampleA=2, sampleR=1.4;
  const [a,adjust]=useState(sampleA), [r,move]=useState(sampleR), [epsilon,width]=useState(standard.epsilon);
  // 代入大优势或极端比值后保留滑轨范围，拖动时不改变刻度。
  const [extent,scale]=useState({a:5,r:2});
  function setPoint(advantage:number,ratio:number) {
    scale({a:Math.max(5,Math.ceil(Math.abs(advantage))),r:Math.max(2,Math.ceil(ratio))});
    adjust(advantage);
    move(ratio);
  }
  const terms=surrogate(r,a,{rule:"ppo",epsilon});
  const lo=1-epsilon,hi=1+epsilon;
  const slopes=[-1,1].map(sign=>surrogate(r+sign*1e-8,a,{rule:"ppo",epsilon}).slope);
  return <section className="kn-analysis panel">
    <h3>05　裁剪区间与取小值的作用</h3>
    {a === 0 || r === lo || r === hi ?
      <Hint>{a === 0 ? "优势为零，任选一个非零优势算例。" :
        `当前位于折点，左斜率为 ${fmt(slopes[0],2)}，右斜率为 ${fmt(slopes[1],2)}。切换到另一个折点，比较两侧斜率。`}</Hint> :
      <Prediction key={[Math.abs(a),r,epsilon].join(":")}
        prompt={`固定 ρ = ${fmt(r,3)}，将优势从 ${fmt(a,3)} 反号后，斜率如何变化？`}
        options={["斜率为零", "斜率非零"]} correct={terms.flat ? 0 : 1}
        trial={{value:a,target:-a,action:"反号验证",apply:adjust}}
        result={<>优势 {fmt(-a,3)} → {fmt(a,3)}，斜率 {fmt(surrogate(r,-a,{rule:"ppo",epsilon}).slope,3)} → {fmt(terms.slope,3)}。再比较两个折点的左右斜率。</>} />}
    <div className="pp-two">
      <ClipPlot a={a} r={r} epsilon={epsilon}/>
      <div className="pp-stack">
        <Slider label="优势 Â" min={-extent.a} max={extent.a} step={.1} value={a} onChange={adjust}/>
        <Slider label="动作密度比 ρ" min={0} max={extent.r} step={.01} value={r} onChange={move}/>
        <Slider label="裁剪参数 ε" min={.1} max={.4} step={.05} value={epsilon} onChange={width}/>
        <div className="kn-row">
          <button className="button" onClick={()=>setPoint(advantage,ratio)}>代入实验 01</button>
          <button className="button" onClick={()=>adjust(-a)}>优势反号</button>
          <button className="button" onClick={()=>move(lo)}>下折点</button>
          <button className="button" onClick={()=>move(hi)}>上折点</button>
        </div>
        <p className="kn-note">可代入的记录：{source}，Â = {fmt(advantage, 4)}，ρ = {fmt(ratio, 5)}。
          代入时保留上方设置的 ε。</p>
      </div>
    </div>
    <div className="kn-row">
      <span>四种算例 · 恢复 ε = {standard.epsilon}</span>
      {[sampleA,-sampleA].flatMap(value=>[sampleR,2-sampleR].map(point=>
        <button className="button" key={value+":"+point} onClick={()=>{width(standard.epsilon);setPoint(value,point);}}>
          Â {value} · ρ {fmt(point,1)}</button>))}
    </div>
    <div className="kn-costs">
      <div>ρ Â<strong>{fmt(terms.raw,4)}</strong></div><div>clip(ρ) Â<strong>{fmt(terms.bounded,4)}</strong></div>
      <div>取小值 L<strong>{fmt(terms.objective,4)}</strong></div>
      <div>左 / 右斜率<strong>{fmt(slopes[0],2)} / {fmt(slopes[1],2)}</strong></div>
    </div>
    <p className="kn-callout">Â = {fmt(a,5)}，ρ = {fmt(r,5)}。{a===0?"优势为零，两项均无梯度。":
      slopes[0]!==slopes[1]?"左右导数不同。实现约定恰在折点时沿未裁剪分支计算。":
      terms.flat?"当前样本沿有利方向超出区间，取常数项，单项梯度为零。":
      terms.outside?"当前样本沿不利方向超出区间。直接裁剪的斜率为零，PPO 仍取原目标，保留修正梯度。":
      "两条分支的值一致，目标对 ρ 的导数为 Â。"}这里展示最大化目标；反向传播最小化它的负值。</p>
  </section>;
}

// 密度比超出区间后，按真实优势和分支判断平坦项。点击分组可定位一条代表记录。
function RatioBreakdown({ data, ratios, select }: {
  data: FrozenBatch; ratios: Float64Array; select: (index: number) => void;
}) {
  const groups = [
    { name: "区间内", count: 0, index: -1 },
    { name: "越界 · 平坦", count: 0, index: -1 },
    { name: "越界 · 保留斜率", count: 0, index: -1 },
  ];
  ratios.forEach((ratio, i) => {
    const term = surrogate(ratio, data.batch[i].advantage);
    const group = groups[!term.outside ? 0 : term.flat ? 1 : 2];
    if (!group.count) group.index = i;
    group.count++;
  });
  const outside = groups[1].count + groups[2].count;
  return <div className="pp-breakdown">
    <div className="kn-row"><b>本批密度比 · ρ 越界 {outside} / {ratios.length}（{pct(outside / ratios.length)}）</b>
      <span className="kn-note">选择分组，定位一条对应记录</span></div>
    <div className="pp-bar" aria-hidden="true">
      {groups.map(g => <span key={g.name} style={{ flex: g.count }} />)}
    </div>
    <div className="pp-segments">{groups.map(g =>
      <button key={g.name} disabled={!g.count} onClick={() => select(g.index)}>
        {g.name} <b>{g.count}</b> 条
      </button>)}</div>
  </div>;
}

export const PpoTrace = memo(function PpoTrace() {
  const [number,setNumber]=useState(demoBatches[0]), [pass,update]=useState(1);
  const [index,select]=useState(protocol.columns);
  const data=useMemo(()=>frozenBatch(number),[number]);
  const history=useMemo(()=>trace(data,protocol.passes),[data]);
  const {state,d}=history[pass];
  const item=data.batch[index],{row}=item;
  const v=evaluateItem(item,state.params,standard);
  const key=[number,pass,index].join("-");
  const source = `第 ${number} 批 · 第 ${item.time} 行 · 环境 ${item.env} · ${pass ? "更新 " + pass + " 次后" : "更新前"}`;
  return <>
    <PpoUnit id="sample">
    <section className="kn-analysis panel">
      <div className="kn-row">
        <h3>01　同一个力矩，更新前后的密度</h3>
        <div className="kn-switch pp-switch">{demoBatches.map(n=><button key={n} aria-pressed={number===n} onClick={()=>{
          setNumber(n);update(n===demoBatches[0]?1:2);select(protocol.columns);
        }}>第 {n} 批</button>)}</div>
      </div>
      <Prediction key={number + ":" + index} prompt="回到更新前，这条动作的密度比 ρ 为多少？"
        options={["0", "1", "取决于优势"]} correct={1}
        trial={{value:pass,target:0,action:"回看更新前",apply:update}}
        result={<>更新前两份参数相同，ρ = {fmt(v.ratio,5)}。同一个力矩在首次更新后，ρ = {fmt(history[1].d.ratios[index],5)}。</>} />
      <div className="pp-two">
        <Bells old={row.output} current={v.output} u={row.u}/>
        <div className="pp-stack">
          <p>在原动作 u 处，将当前策略的密度除以采集时的密度，得到密度比 ρ。图中两个圆点对应同一个已执行的力矩。</p>
          <span className="kn-note">{source}　任务第 {row.frame.step} 步 · 种子 {policyDefaults.seed}</span>
          <div className="kn-row pp-sample">
            <span>原动作力矩 <b>{fmt(row.frame.torque,4)} N·m</b></span>
            <span>优势 Â <b>{fmt(item.advantage,4)}</b></span>
          </div>
          <Slider label="回看更新次数（0 为更新前）" min={0} max={protocol.passes} step={1} value={pass} onChange={update}/>
          <div className="kn-row">
            <Slider label="批内行号" min={1} max={protocol.length} step={1} value={item.time}
              onChange={t=>select((t-1)*protocol.columns+item.env)}/>
            <Slider label="环境编号" min={0} max={protocol.columns-1} step={1} value={item.env}
              onChange={j=>select((item.time-1)*protocol.columns+j)}/>
          </div>
        </div>
      </div>
      <div className="kn-math">
        <span>旧 ln π = {fmt(item.oldLog,6)}　当前 ln π = {fmt(v.log,6)}　ρ = exp(当前 − 旧) = {fmt(v.ratio,6)}</span>
        <b>{v.flat?"位于裁剪平坦区 · 下一次单项策略梯度为零":v.outside?"比值越界 · 仍保留修正梯度":"比值在区间内 · 使用原目标"}</b>
      </div>
      <RatioBreakdown data={data} ratios={d.ratios} select={select} />
      {d.outside > 0 ? <div className="kn-row"><span>定位本批越界样本</span>{examples(data,d.ratios).map(([name,i])=>
        <button key={name} className="button" onClick={()=>select(i)}>{name}</button>)}</div> :
        <p>当前检查点没有密度比越界的样本。调整回看次数，再比较越界与平坦区的数量。</p>}
      <p className="kn-note">首批原始优势均为负。切到第 {demoBatches[1]} 批并回看第 2 次更新后，可查看正、负优势的四类越界记录。此前各批按第 11 课训练，每批更新一次。</p>
    </section>
    </PpoUnit>
    <PpoUnit id="importance"><ImportanceLab /></PpoUnit>
    <PpoUnit id="ratio"><RatioLab key={"ratio"+key} item={item} initial={v.output} /></PpoUnit>
    <PpoUnit id="first"><FirstStep data={data} /></PpoUnit>
    <PpoUnit id="clip"><Clipping advantage={item.advantage} ratio={v.ratio} source={source} /></PpoUnit>
    <PpoUnit id="gradient"><GradientLab /></PpoUnit>
    <PpoUnit id="kl"><KlLab key={"kl"+key} item={item} /></PpoUnit>
  </>;
});
