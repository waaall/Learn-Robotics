// 第 10 课：同一状态下的配对分支。每对共享后续标准噪声，动作随各自的状态重算。
import { actor, normal, torqueOf } from "./gaussian";
import { knee, step, torques } from "./model";
import type { PolicyStep } from "./policyGradient";
import { random } from "./training";

export const branchSeed = 17393;
export const curveBudget = 128;
export function summarize(values: number[]) {
  let mean = 0, m2 = 0;
  const running = values.map((x,i)=>{
    const delta = x-mean;
    mean += delta/(i+1);
    m2 += delta*(x-mean);
    return mean;
  });
  const sd = values.length>1 ? Math.sqrt(m2/(values.length-1)) : null;
  return { mean, sd, se: sd===null ? null : sd/Math.sqrt(values.length), running, values };
}

export class Branches {
  private readonly draw;
  private readonly v: number[] = [];
  private readonly q: number[] = [];
  private readonly curve = torques.map(()=>0);

  constructor(readonly params: Float64Array, readonly row: PolicyStep, readonly gamma: number,
    readonly torque = row.frame.torque, seed = branchSeed) {
    this.draw = random(seed);
  }

  private run(noise: number[], first?: number) {
    const { before, step: t } = this.row.frame;
    let s = before, result = 0, discount = 1;
    for (let k=0; k<noise.length; k++) {
      const { mu, sigma } = actor(this.params,s);
      const f = step(s,k===0 && first!==undefined ? first : torqueOf(mu+sigma*noise[k]),t-1+k);
      result += discount*f.reward;
      if (f.terminated || f.truncated) break;
      discount *= this.gamma;
      s = f.after;
    }
    return result;
  }

  advance(n: number) {
    for (let i=0; i<n; i++) {
      // 先抽满窗口的噪声，避免一侧提前终止改变下一对的抽样。
      const noise = Array.from({length:knee.steps-this.row.frame.step+1},()=>normal(this.draw));
      const v = this.run(noise);
      this.v.push(v);
      this.q.push(this.run(noise,this.torque));
      if (this.v.length<=curveBudget) torques.forEach((tau,j)=>{ this.curve[j] += this.run(noise,tau)-v; });
    }
  }

  result() {
    const count = Math.min(this.v.length,curveBudget);
    return { v:summarize(this.v.slice()), q:summarize(this.q.slice()),
      a:summarize(this.q.map((q,i)=>q-this.v[i])), curve:this.curve.map(total=>total/count), count };
  }
}
export type Estimates = ReturnType<Branches["result"]>;
