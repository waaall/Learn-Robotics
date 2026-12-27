// 第 12 课数值检查：离散重加权、固定观测下的高斯分布、单项梯度与优化器拆分。
import { summarize } from "./branches";
import { logDensity, normal, scoreTerms } from "./gaussian";
import { environmentCount } from "./gaeTraining";
import type { ScoredStep } from "./gaeBuffer";
import { batchObjective, evaluateItem, normalKL, standard, surrogate, type Gaussian } from "./ppoObjective";
import { advanceActor, copyOptimizer, type FrozenBatch, type Optimizer } from "./ppoTraining";
import { random } from "./training";

export const lottery={old:[50,30,20],current:[20,30,50],values:[2,5,8],seed:42,n:100};
export const repeats=128;
export function importance(config:typeof lottery) {
  function probabilities(weights:number[]) {
    if (!weights.every(w=>w>0)) throw new RangeError("离散权重应为正数");
    const total=weights.reduce((s,w)=>s+w,0);
    return weights.map(w=>w/total);
  }
  const old=probabilities(config.old), current=probabilities(config.current);
  const ratios=old.map((p,i)=>current[i]/p);
  const expectation=(p:number[])=>p.reduce((s,w,i)=>s+w*config.values[i],0);
  const draw=random(config.seed);
  const counts=old.map(()=>0), plain:number[]=[], weighted:number[]=[];
  const direct:number[]=[],corrected:number[]=[];
  for(let j=0;j<repeats;j++) {
    let sum=0,adjusted=0;
    for(let k=1;k<=config.n;k++) {
      let u=draw(), i=0;
      while(i<old.length-1 && u>=old[i]) u-=old[i++];
      sum+=config.values[i];
      adjusted+=config.values[i]*ratios[i];
      if(j===0) {
        counts[i]++;
        direct.push(sum/k);
        corrected.push(adjusted/k);
      }
    }
    plain.push(sum/config.n);
    weighted.push(adjusted/config.n);
  }
  return {old,current,ratios,counts,direct,corrected,truth:expectation(current),base:expectation(old),
    plain:summarize(plain),weighted:summarize(weighted),kl:old.reduce((s,p,i)=>s-p*Math.log(ratios[i]),0)};
}

export function distributionProbe(old:Gaussian,current:Gaussian,n:number,seed:number) {
  const draw=random(seed);
  let sum=0,outside=0;
  const running:number[]=[];
  for(let i=1;i<=n;i++) {
    const u=old.mu+old.sigma*normal(draw);
    const d=logDensity(u,old.mu,old.sigma)-logDensity(u,current.mu,current.sigma);
    sum+=d;
    const ratio=Math.exp(-d);
    outside+=Number(ratio<1-standard.epsilon || ratio>1+standard.epsilon);
    running.push(sum/i);
  }
  return {exact:normalKL(old,current),reverse:normalKL(current,old),sample:sum/n,outside:outside/n,running};
}

// 同一旧批次保存每一次更新前后的参数与 Adam 历史矩，便于从任一位置分叉。
export function trace(data:FrozenBatch,passes:number) {
  const s=copyOptimizer(data.old), records=[];
  for(let i=0;i<=passes;i++){
    const d=batchObjective(data.batch,s.params,standard,environmentCount);
    records.push({state:copyOptimizer(s),d});
    if(i<passes) advanceActor(s,d.gradient);
  }
  return records;
}

export function inspectGradient(batch:ScoredStep[],index:number,state:Optimizer,param:number,eps=1e-5) {
  const item=batch[index], single=[item];
  const v=evaluateItem(item,state.params,standard);
  const local=batchObjective(single,state.params,standard,1).gradient;
  const total=batchObjective(batch,state.params,standard,environmentCount).gradient;
  function loss(offset:number) {
    const p=state.params.slice();
    p[param]+=offset;
    return evaluateItem(item,p,standard).loss;
  }
  const plus=loss(eps),minus=loss(-eps);
  const score=scoreTerms(item.row.u,v.output);
  const factor=-item.row.discount*v.slope*v.ratio;
  return {v,score,factor,local:local[param],total:total[param],contribution:local[param]/environmentCount,
    numerical:(plus-minus)/(2*eps),left:(v.loss-minus)/eps,right:(plus-v.loss)/eps,eps};
}

export function branches(batch:ScoredStep[],index:number,s:Optimizer,sgdRate:number) {
  const item=batch[index];
  const out=[];
  for(const single of [true,false]) {
    // 单样本也保留原来的分母，只剔除其他项。Adam 分支保留分叉前整批更新的历史矩。
    const d=batchObjective(single?[item]:batch,s.params,standard,environmentCount);
    for(const adam of [false,true]) {
      const next=copyOptimizer(s);
      if (adam) advanceActor(next,d.gradient);
      else next.params.forEach((v,i)=>{next.params[i]=v-sgdRate*d.gradient[i];});
      const v=evaluateItem(item,next.params,standard);
      out.push({name:(single?"单项":"整批")+(adam?" Adam":" SGD"),v,next,norm:d.norm});
    }
  }
  return out;
}

// 从实际样本筛选四种符号与越界方向，避免硬编码行号或演示数值。
export function examples(data:FrozenBatch,ratios:Float64Array) {
  const result=new Map<string,number>();
  ratios.forEach((r,i)=>{
    const s=surrogate(r,data.batch[i].advantage);
    if(!s.outside) return;
    const name=(data.batch[i].advantage>0?"正优势":"负优势")+(r>1?" · 高于上限":" · 低于下限");
    if(!result.has(name)) result.set(name,i);
  });
  return [...result.entries()];
}
