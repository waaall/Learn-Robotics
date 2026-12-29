// 固定策略下的价值拟合与单步自举。验证轨迹只用于读数与梯度试算。
import { useState, type ReactNode } from "react";
import { AcUnit, Jump, Prediction } from "./ActorCriticGuide";
import { TimeSeries } from "../timeseries";
import { FrozenExperiment, referenceStep } from "./actorCritic";
import { fmt, Slider } from "./Controls";
import { criticDefaults, features, inspectValue, label, predict, valueIndex, type Target } from "./critic";
import { knee } from "./model";
import { policyDefaults, type PolicyBatch, type PolicyStep } from "./policyGradient";
import { useRounds } from "./useRounds";

// 与讲义中的后继偏移练习共用一个试算量，判定随当前记录是否终止而变。
const shift = 3;
function TDProbe({ row, params, gamma, seek, end, mode, rounds, initial }: {
  mode:Target; rounds:number; initial:Float64Array;
  row:PolicyStep; params:Float64Array; gamma:number; seek:(t:number)=>void; end:number;
}) {
  const [offset,change] = useState(0);
  const { frame, future } = row;
  const original = label(row,params,gamma);
  const before = label(row,initial,gamma);
  const { mask, next, td, value, delta } = label(row,params,gamma,offset);
  return <section className="panel kn-analysis">
    <h3>04　一步 TD 误差与后继估值偏差</h3>
    <div className="kn-row">
      <span>读取实验 03 · <b>{mode.toUpperCase()} 单训 {rounds} 轮</b> · 切换记录会清除偏移</span>
      <Jump to="critic">切换或训练 Critic →</Jump>
    </div>
    <div className="kn-row">
      <span>固定原动作的即时奖励与当前估值，仅试算后继估值变化。</span>
      <div className="kn-row">
        <button className="button" onClick={()=>seek(referenceStep-1)}>返回第 {referenceStep} 步</button>
        <button className="button" onClick={()=>seek(end-1)}>查看末步</button>
      </div>
    </div>
    <Prediction key={mode+":"+rounds} prompt={"假设后继估值在原值上增加 "+shift+"，本步 TD 误差如何变化？"}
      options={["保持不变","增加 "+fmt(shift*gamma,2),"增加 "+shift]} correct={mask}
      trial={mask ? {value:offset, target:shift, action:"偏移验证", apply:change} : undefined}
      result={mask ? <>后继项保留，δ 增加 {gamma} × {shift} = {fmt(shift*gamma,2)}，从 {fmt(original.delta,4)} 变为 {fmt(delta,4)}。</>
        : <>任务已经结束，后继掩码为 0。只保留本步奖励，TD 与 MC 评分一致。</>}/>
    <div className="kn-costs">
      <div>即时奖励 r<strong>{fmt(frame.reward,4)}</strong></div>
      <div>当前 Vφ<strong>{fmt(value,4)}</strong></div>
      <div>有效后继估值<strong>{fmt(next,4)}</strong></div>
      <div>TD 误差 δ<strong>{fmt(delta,4)}</strong></div>
    </div>
    {mask ? <>
      <Slider label="后继估值偏移" min={-30} max={30} step={0.1} value={offset} onChange={change}/>
      <div className="kn-row"><span>偏移前 δ = {fmt(original.delta,4)}；使 δ 过零所需偏移 = {fmt(-original.delta/gamma,4)}</span>
        <button className="button" onClick={()=>change(shift)}>后继估值 +{shift}</button>
        <button className="button" onClick={()=>change(0)}>清除偏移</button></div>
    </> : <p className="kn-callout">{frame.terminated?"关节越界，奖励包含失败惩罚":"已完成有限任务的最后一步"}。后继项置零，保留最后一次奖励。</p>}
    <div className="kn-math">
      <span>y = r + γ m V′ = {fmt(frame.reward,4)} + {gamma} × {mask} × ({fmt(next,4)}) ≈ {fmt(td,4)}</span>
      <b>δ = y − Vφ = {fmt(td,4)} − ({fmt(value,4)}) ≈ {fmt(delta,4)}</b>
      <span>MC 评分 = G − Vφ ≈ {fmt(future-value,4)}；两种评分之差 δ − (G − Vφ) ≈ {fmt(td-future,4)}</span>
    </div>
    {rounds>0 && <div className="kn-scroll">
      <h4>{mode.toUpperCase()} 单训前后 · 同一动作，不含试算偏移</h4>
      <table aria-label="单训前后的 TD 误差">
        <thead><tr><th>单训轮次</th><th>当前 V</th><th>有效后继 V′</th><th>δ</th><th>使 δ 为零的偏移</th></tr></thead>
        <tbody>{[before,original].map((r,i)=><tr key={i}><th>{i?rounds:0}</th>
          <td>{fmt(r.value,4)}</td><td>{fmt(r.next,4)}</td><td>{fmt(r.delta,4)}</td>
          <td>{mask?fmt(-r.delta/gamma,4):"后继项已切断"}</td></tr>)}</tbody>
      </table>
    </div>}
    <p>当前 TD 评分{delta>0?"为正，单项策略梯度倾向于提高":delta<0?"为负，单项策略梯度倾向于降低":"为零，单项策略梯度不改变"}该样本的对数密度。
      其余样本与 Adam 的历史矩也影响整批结果。切换至末步再检查两种评分。</p>
  </section>;
}

// 固定训练集只由批次决定。更换验证记录或进入另一个实验不会重建优化器。
export function useCriticTraining(batch:PolicyBatch) {
  const {seed,gamma} = policyDefaults;
  function create() {
    const exp = new FrozenExperiment(batch,seed,gamma);
    // 两个网络从同一组初值开始；保留参数副本用于对照，不重新训练。
    return {exp,initial:exp.models.mc.params.slice()};
  }
  const [{exp,initial},set] = useState(create);
  const [version,restart] = useState(0);
  const {history,goal,run,pause,reset:clear} = useRounds(()=>exp.measure(),n=>exp.train(n));
  function reset() {
    const fresh = create();
    set(fresh);
    clear(fresh.exp.measure());
    restart(n=>n+1);
  }
  return {exp,initial,history,goal,run,pause,reset,version,rounds:history.at(-1)!.round};
}

export function CriticLab({ session, path, row, reference, record, shared, seek }: {
  session: ReturnType<typeof useCriticTraining>; path: PolicyStep[]; row: PolicyStep; reference?:number;
  record:string; shared:ReactNode; seek:(t:number)=>void;
}) {
  const {exp,initial,history,goal,run,pause,reset} = session;
  const {gamma} = policyDefaults;
  const [mode,select] = useState<Target>("mc");
  const [unit,choose] = useState(0);
  const {params,rounds} = exp.models[mode];
  const update = exp.updates[mode];
  const y = label(row,params,gamma);
  const probe = inspectValue(row,params,y[mode],unit);
  const {w,v} = valueIndex(unit);
  const {frame} = row;
  return <>
    <AcUnit id="critic">
      {shared}
    <section className="panel kn-analysis">
      <div className="kn-row"><h3>03　冻结 Actor，单独训练 Critic</h3>
        <span role="status">独立拟合 {rounds} 轮{goal?" / "+goal:""}</span></div>
      <p>策略固定为第 0 轮。另采 {exp.training.length} 个有效步，重复拟合两份相同初始化的网络。
        MC 使用整段回报 G，TD 每轮用更新前的网络重算一步目标。实验 01 原批次的 {exp.validation.length} 步只用于验证。</p>
      <div className="kn-row">
        <button className="button" disabled={!!goal} onClick={()=>run(rounds,rounds+1)}>单训 1 轮</button>
        <button className="button" disabled={!!goal} onClick={()=>run(rounds,rounds+10)}>单训 10 轮</button>
        <button className="button primary" disabled={!!goal||rounds>=100} onClick={()=>run(rounds,100)}>单训至 100 轮</button>
        <button className="button" disabled={!goal} onClick={pause}>暂停单训</button>
        <button className="button" onClick={reset}>重置单训</button>
      </div>
      <Prediction prompt="只运行单训后，实验 05 的初始策略与价值参数会变化吗？"
        options={["都不变","只改价值参数","两者都变"]} correct={0}
        result="本实验只拟合自己的两份 Critic。实验 05 使用独立的初始化和训练数据。"/>
      <div className="ac-two">
        <TimeSeries title="验证集对 G 的 RMSE" unit="回报" xUnit="轮" times={history.map(r=>r.round)}
          series={(["mc","td"] as const).map((key,i)=>({name:i?"TD":"MC",values:history.map(r=>r[key])}))}/>
        <TimeSeries title="所选验证轨迹" unit="回报" xUnit="步" times={path.map(r=>r.frame.step)}
          series={[...(["mc","td"] as const).map(key=>({
            name:key.toUpperCase(),values:path.map(r=>predict(exp.models[key].params,features(r.frame.before,r.frame.step))) })),
            {name:"G",values:path.map(r=>r.future)}]}/>
      </div>
      <div className="kn-row">
        <span>验证 RMSE　初始 {fmt(history[0].mc)}　当前 MC {fmt(history.at(-1)!.mc)} · TD {fmt(history.at(-1)!.td)}</span>
        <div className="kn-switch ac-switch">{(["mc","td"] as const).map(m=><button key={m} aria-pressed={mode===m}
          onClick={()=>select(m)}>检查 {m.toUpperCase()}</button>)}</div>
      </div>
      <div className="kn-costs">
        <div>第 {frame.step} 步 · G<strong>{fmt(row.future)}</strong></div>
        <div>分支 V̂<strong>{reference===undefined?"计算中":fmt(reference)}</strong></div>
        <div>{mode.toUpperCase()} 预测 Vφ<strong>{fmt(y.value)}</strong></div>
        <div>预测 − 分支均值<strong>{reference===undefined?"—":fmt(y.value-reference)}</strong></div>
      </div>
      <div className="kn-row">
        <span>验证误差同时包含估值误差与单次回报的随机波动。</span>
        <Jump to="branches">调整分支对数 →</Jump>
        <Jump to="td">用当前 {mode.toUpperCase()} 网络试算 TD 误差 →</Jump>
      </div>
      <h4>验证样本的梯度试算 · 不更新参数</h4>
      <Slider label="隐藏单元 j" min={1} max={criticDefaults.width} step={1} value={unit+1} onChange={i=>choose(i-1)}/>
      <div className="kn-math">
        <b>4 输入 → {criticDefaults.width} 个 ReLU 单元 → 1 个价值输出</b>
        <span>x = ({probe.x.slice(1).map(x=>fmt(x,4)).join(", ")})，hⱼ = {fmt(probe.h[unit],5)}，输出权重 vⱼ = {fmt(params[v],5)}</span>
        <span>e = Vφ − y = {fmt(probe.value,4)} − ({fmt(y[mode],4)}) ≈ {fmt(probe.error,4)}，½e² ≈ {fmt(probe.loss,4)}</span>
        <span>∂ℓ/∂vⱼ = e hⱼ ≈ {fmt(probe.g[v],6)}　中心差分 {fmt(probe.dv,6)}</span>
        <span>∂ℓ/∂Wⱼ₁ = e vⱼ 1[zⱼ &gt; 0] x₁ ≈ {fmt(probe.g[w],6)}　中心差分 {fmt(probe.dw,6)}</span>
      </div>
      <p className="kn-note">中心差分步长 {probe.eps}，两侧使用同一目标。第一个输入是归一化角度误差，最后一个是剩余比例
        {" "}{knee.steps-frame.step+1}/{knee.steps}。ReLU 未激活时该单元两处导数均为零。</p>
      {update && <p className="kn-callout">实际训练集第 {update.round} 轮 · 更新前半平方损失均值 {fmt(update.loss,5)}。
        输出权重 vⱼ 的整批梯度 {fmt(update.gradient[v],6)}，Adam 更新 {fmt(update.before[v],6)} → {fmt(update.after[v],6)}。
        上面的验证试算使用更新后的网络。</p>}
    </section>
    </AcUnit>
    <AcUnit id="td">
      {shared}
      <TDProbe key={record} row={row} params={params} gamma={gamma} seek={seek} end={path.length}
        initial={initial} mode={mode} rounds={rounds}/>
    </AcUnit>
  </>;
}
