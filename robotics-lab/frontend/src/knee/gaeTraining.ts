// 第 11 课真实交互训练。完整轨迹与定长采集使用独立实验，五组参数与优化器互不共享。
import { applyAdam } from "./adam";
import { criticSeed } from "./actorCritic";
import { Critic } from "./critic";
import { lambdas, reverseGAE, signal } from "./gae";
import { RolloutBuffer, scoreBuffer } from "./gaeBuffer";
import { policyRecord } from "./policyEvaluation";
import { addGradient, initialize, policyDefaults, collectTrajectories, type PolicyStep } from "./policyGradient";
import { random } from "./training";

export const lengths = [8,16,24,32];
export const environmentCount = policyDefaults.groups*policyDefaults.paths;
type Entry = { row:PolicyStep; advantage:number; target:number; value:number; delta:number };

export class GaeTrainer {
  readonly config;
  readonly critic;
  readonly params;
  private readonly reset;
  private readonly draw;
  private readonly buffer;
  private readonly first;
  private readonly second;
  rounds=0;
  steps=0;

  constructor(readonly lambda:number, seed=policyDefaults.seed, readonly length=0) {
    if (!Number.isSafeInteger(length) || length<0) throw new RangeError("采集长度应为非负整数");
    this.config={...policyDefaults,seed};
    this.critic=new Critic(criticSeed(seed),this.config.gamma);
    this.params=initialize(this.config);
    this.reset=random(seed+2);
    this.draw=random(seed+1);
    this.buffer=new RolloutBuffer(seed+100,this.config.gamma,environmentCount);
    this.first=new Float64Array(this.params.length);
    this.second=new Float64Array(this.params.length);
  }

  private complete() {
    const {gamma}=this.config;
    const trajectories=collectTrajectories(this.params,this.config,this.reset,this.draw);
    const entries:Entry[]=[];
    for (const group of trajectories) for (const path of group) {
      const seq=path.map((r,t)=>signal(r.frame,this.critic.params,t+1<path.length));
      const scores=reverseGAE(seq,gamma,this.lambda);
      path.forEach((row,i)=>{
        const {value,next}=seq[i], {delta,target}=scores[i];
        // 两个端点使用等价闭式，避免抵消项的浮点误差在多轮 Adam 中放大。
        const y=this.lambda===1 ? row.future : this.lambda===0 ? row.frame.reward+gamma*next : target;
        entries.push({row,value,delta,target:y,advantage:this.lambda===1 ? y-value : scores[i].advantage});
      });
    }
    return entries;
  }

  private segment() {
    const grid=this.buffer.collect(this.params,this.length);
    const scores=scoreBuffer(grid,this.critic.params,this.config.gamma,this.lambda);
    // 两轴在逆序递推完成之后才能合并。行号用于对齐 Actor 样本和 Critic 标签。
    return grid.flatMap((line,t)=>line.map(({row},i)=>({row,...scores[t][i]})));
  }

  train() {
    const batch=this.length ? this.segment() : this.complete();
    const starts=this.length ? batch.slice(0,environmentCount) : batch.filter(e=>e.row.frame.step===1);
    const gradient=new Float64Array(this.params.length);
    for (const {row,advantage} of batch) {
      row.weight=row.discount*advantage;
      addGradient(gradient,row,environmentCount);
    }
    const before=this.params.slice();
    const value=this.critic.fit(batch.map(r=>r.row),Float64Array.from(batch,r=>r.target));
    applyAdam(this.params,gradient,this.first,this.second,++this.rounds,this.config.lr);
    this.steps+=batch.length;
    return {starts,gradient,before,after:this.params.slice(),value,round:this.rounds};
  }
}

export function gaeComparison(seed:number,length:number) {
  return lambdas.map(l=>new GaeTrainer(l,seed,length));
}

export function snapshot(runs:GaeTrainer[]) {
  return runs.map(r=>({...policyRecord(r),name:"λ = "+r.lambda}));
}
