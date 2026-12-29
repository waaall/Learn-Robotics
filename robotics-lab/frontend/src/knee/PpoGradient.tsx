// 第 12 课单项梯度核验：四条更新路径从相同参数与历史矩分叉，均不修改主轨迹。
import { useMemo, useState } from "react";
import { adam } from "./adam";
import { fmt, Slider } from "./Controls";
import { inputCount, policyDefaults } from "./policyGradient";
import { evaluateItem, standard } from "./ppoObjective";
import { branches, examples, inspectGradient, trace } from "./ppoProbe";
import { demoBatches, frozenBatch, protocol } from "./ppoTraining";
import { Hint, Prediction } from "./PpoGuide";

const features=["偏置","角差","速度","上一力矩"];
export function Parameter({index,choose}:{index:number;choose:(i:number)=>void}) {
  return <label>检查参数　<select value={index} onChange={e=>choose(+e.target.value)}>
    {Array.from({length:inputCount*2},(_,i)=><option key={i} value={i}>
      {i<inputCount?"μ":"ln σ 原值"} · {features[i%inputCount]}</option>)}</select></label>;
}

export function GradientLab() {
  // 从含有四类越界记录的批次中自动定位样本，再沿原轨迹追踪同一行。
  const initial=2;
  const data=useMemo(()=>frozenBatch(demoBatches[1]),[]);
  const history=useMemo(()=>trace(data,protocol.passes),[data]);
  const choices=examples(data,history[initial].d.ratios);
  const [index,select]=useState(()=>choices.find(([,i])=>data.batch[i].advantage>0 && history[initial].d.ratios[i]>1)?.[1]??0);
  const [pass,set]=useState(initial),[i,choose]=useState(0),[rate,change]=useState(.001);
  const {state}=history[pass], item=data.batch[index];
  const g=inspectGradient(data.batch,index,state,i);
  const forks=branches(data.batch,index,state,rate);
  const x=g.v.output.x[i%inputCount], score=i<inputCount?g.score.mu:g.score.raw;
  return <section className="kn-analysis panel">
    <h3>06　单项梯度为零时的参数变化</h3>
    <Hint>{g.v.flat ? <>当前单项处于平坦区，所选参数的整批梯度为 {fmt(g.total,6)}。用下表比较单项 SGD 与整批 SGD 更新后的 ρ。</> :
      "将分叉前的更新次数设为 2，选「正优势 · 高于上限」，再核对单项梯度与中央差分。"}</Hint>
    <p>独立重放第 {data.number} 批。按钮按第 {initial} 次更新后的比值分类，切换检查点时固定同一条记录。
      当前第 {item.time} 行，环境 {item.env}，Â = {fmt(item.advantage,5)}，外层折扣 {fmt(item.row.discount,5)}。</p>
    <div className="kn-switch pp-switch">{choices.map(([label,j])=>
      <button key={j} aria-pressed={index===j} onClick={()=>select(j)}>{label}</button>)}</div>
    <div className="pp-two">
      <div className="kn-scroll"><table aria-label="同一动作逐次更新">
        <thead><tr><th>已更新</th><th>ρ</th><th>目标对 ρ 斜率</th><th>分支</th></tr></thead>
        <tbody>{history.map(({state:s},k)=>{
          const v=evaluateItem(item,s.params,standard);
          return <tr key={k} data-selected={pass===k}><th>{k}</th><td>{fmt(v.ratio,6)}</td>
            <td>{fmt(v.slope,5)}</td><td>{v.flat?"平坦":v.outside?"修正":"区间内"}</td></tr>;
        })}</tbody>
      </table></div>
      <div className="pp-stack">
        <Slider label="分叉前已更新次数" min={0} max={protocol.passes} step={1} value={pass} onChange={set}/>
        <Parameter index={i} choose={choose}/>
        <div className="kn-math">
          <span>z = {fmt(g.score.z,5)}，∂ ln π / ∂μ = {fmt(g.score.mu,5)}，对尺度原值求导 = {fmt(g.score.raw,5)}{g.score.active?"":"（已限幅）"}</span>
          <b>单项损失梯度 = −折扣 × 斜率 × ρ × 得分 × 特征</b>
          <span>= {fmt(g.factor,6)} × {fmt(score,6)} × {fmt(x,6)} ≈ {fmt(g.local,7)}</span>
        </div>
      </div>
    </div>
    <div className="kn-math">
      <span>扰动 h = {g.eps}　左差分 {fmt(g.left,7)}　右差分 {fmt(g.right,7)}　中央差分 {fmt(g.numerical,7)}</span>
      <b>整批梯度 {fmt(g.total,7)} = 单项 / {protocol.columns}（{fmt(g.contribution,7)}）+ 其他项（{fmt(g.total-g.contribution,7)}）</b>
    </div>
    <div className="kn-row">
      <h4>从所选检查点分别再走一步</h4>
      <label>SGD 学习率　<select value={rate} onChange={e=>change(+e.target.value)}>
        {[.0001,.001,.01].map(n=><option key={n}>{n}</option>)}</select></label>
      <span>Adam 学习率 {policyDefaults.lr}</span>
    </div>
    {g.v.flat && <Prediction key={index + ":" + pass}
      prompt="当前单项进入平坦区。整批 Adam 更新后，该动作的密度比一定保持不变吗？"
      options={["一定不变", "仍可能变化"]} correct={1}
      result="其他样本可以通过共享参数影响这条记录，Adam 也保留了历史矩。比较下表的单项 SGD、整批 SGD 和单项 Adam。"/>}
    <div className="kn-scroll"><table aria-label="四条梯度分叉">
      <thead><tr><th>路径</th><th>梯度范数</th><th>所选参数变化</th><th>下一步 ρ</th><th>ρ 变化</th></tr></thead>
      <tbody>{forks.map(({name,next,norm,v})=><tr key={name}><th>{name}</th><td>{fmt(norm,6)}</td>
        <td>{fmt(next.params[i]-state.params[i],7)}</td><td>{fmt(v.ratio,6)}</td><td>{fmt(v.ratio-g.v.ratio,6)}</td></tr>)}</tbody>
    </table></div>
    <details><summary>核对 Adam 历史矩与偏差修正</summary>
      <div className="kn-math">
        <span>更新前已执行 {state.step} 步，m = {fmt(state.first[i],7)}，v = {fmt(state.second[i],7)}</span>
        {forks.filter(f=>f.next.step>state.step).map(({name,next})=><span key={name}>{name}：
          m = {fmt(next.first[i],7)}，v = {fmt(next.second[i],7)}，
          修正后 m̂ = {fmt(next.first[i]/(1-adam.b1**next.step),7)}，v̂ = {fmt(next.second[i]/(1-adam.b2**next.step),7)}</span>)}
      </div>
    </details>
    <p>单项路径仅移除其他样本的本次梯度，保留原分母及此前的整批历史矩。当所选项处于平坦区时，先对照两条 SGD 路径检查参数共享，再对照两条单项路径检查历史矩。分叉结果不写回训练。</p>
  </section>;
}
