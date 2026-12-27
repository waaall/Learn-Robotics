// 第 12 课：所有代理目标使用同一批旧动作、旧密度和旧优势。只沿当前策略回传。
import { actor, logDensity } from "./gaussian";
import type { ScoredStep } from "./gaeBuffer";
import { addGradient } from "./policyGradient";

export const clipDefault=0.2;
export type Rule="ratio"|"clamp"|"ppo";
export type Objective={rule:Rule; epsilon:number};
export const standard:Objective={rule:"ppo",epsilon:clipDefault};
export type Gaussian={mu:number;sigma:number};

// 同一可逆动作变换下，雅可比在比值和 KL 中抵消。用 expm1 减轻两尺度接近时的消去误差。
export function normalKL(old:Gaussian,current:Gaussian) {
  const d=Math.log(old.sigma/current.sigma);
  return 0.5*(Math.expm1(2*d)-2*d+((old.mu-current.mu)/current.sigma)**2);
}

export function surrogate(ratio:number,advantage:number,{rule,epsilon}:Objective=standard) {
  const lo=1-epsilon,hi=1+epsilon;
  const outside=ratio<lo || ratio>hi;
  const raw=ratio*advantage;
  const bounded=Math.max(lo,Math.min(hi,ratio))*advantage;
  // 等于折点时沿未裁剪分支取导数；图表单独给出左右斜率。
  const flat=rule==="clamp" ? outside :
    rule==="ppo" && ((advantage>0 && ratio>hi) || (advantage<0 && ratio<lo));
  const objective=rule==="clamp" ? bounded : rule==="ppo" ? Math.min(raw,bounded) : raw;
  return {raw,bounded,objective,flat,outside,slope:flat ? 0 : advantage};
}

export function evaluateItem(item:ScoredStep,params:Float64Array,method:Objective) {
  const {row,oldLog,advantage}=item;
  const output=actor(params,row.frame.before);
  const log=logDensity(row.u,output.mu,output.sigma);
  const ratio=Math.exp(log-oldLog);
  const terms=surrogate(ratio,advantage,method);
  const loss=-row.discount*terms.objective;
  return {output,log,ratio,loss,...terms};
}

// 与第 11 课一致：外层折扣按任务步号计算，策略损失除以环境列数。诊断指标按样本平均。
export function batchObjective(batch:ScoredStep[],params:Float64Array,method:Objective,divisor:number) {
  if (!batch.length || !(divisor>0)) throw new RangeError("需要有效的采样批次");
  const gradient=new Float64Array(params.length);
  let loss=0,kl=0,sampledKL=0,outside=0,flat=0;
  const ratios=new Float64Array(batch.length);
  for (let i=0;i<batch.length;i++) {
    const item=batch[i], {row}=item;
    const v=evaluateItem(item,params,method);
    ratios[i]=v.ratio;
    kl+=normalKL(row.output,v.output);
    sampledKL+=item.oldLog-v.log;
    outside+=Number(v.outside);
    flat+=Number(v.flat);
    loss+=v.loss;
    if (!v.flat) addGradient(gradient,{...row,output:v.output,weight:row.discount*v.slope*v.ratio},divisor);
  }
  const norm=Math.hypot(...gradient);
  if (!Number.isFinite(norm+loss+kl)) throw new RangeError("策略更新出现非有限值，请重置并降低学习率");
  return {gradient,norm,loss:loss/divisor,kl:kl/batch.length,sampledKL:sampledKL/batch.length,
    outside,flat,ratios,count:batch.length};
}
