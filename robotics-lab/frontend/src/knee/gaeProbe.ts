// 固定状态与首步动作，单独抽样后续噪声。独立的配对分支只提供参考，不参与训练。
import { FrozenExperiment } from "./actorCritic";
import { Branches, summarize } from "./branches";
import { lambdas, residual, signal } from "./gae";
import { actor, normal, torqueOf } from "./gaussian";
import { knee, step } from "./model";
import { policyDefaults, PolicyTrainer, type PolicyStep } from "./policyGradient";
import { random } from "./training";

export const probeSeed=26801;
export const fitRounds=[0,10,100];
export const referencePairs=4096;

export function referenceData() {
  const {seed,gamma}=policyDefaults;
  const batch=new PolicyTrainer().sample();
  const exp=new FrozenExperiment(batch,seed,gamma);
  // 沿用第 10 课的单训训练集，验证首批始终只读。
  const net=exp.models.mc;
  const snapshots=fitRounds.map(n=>{
    while(net.rounds<n) net.fit(exp.training,"mc");
    return net.params.slice();
  });
  // 故障演示额外做一次真实更新，旧快照保留在原数组中。
  net.fit(exp.training,"mc");
  return { updated:net.params.slice(), params:batch.before, path:batch.trajectories[0][0], snapshots, gamma };
}
export type ReferenceData=ReturnType<typeof referenceData>;

export class RepeatedScores {
  private readonly draw=random(probeSeed);
  private readonly values=lambdas.map(()=>[] as number[]);
  constructor(private readonly row:PolicyStep, private readonly params:Float64Array,
    private readonly critic:Float64Array,private readonly gamma:number) {}

  advance(count:number) {
    const {before,step:t,torque}=this.row.frame;
    for (let i=0;i<count;i++) {
      const noise=Array.from({length:knee.steps-t+1},()=>normal(this.draw));
      let s=before;
      const deltas:number[]=[];
      for (let k=0;k<noise.length;k++) {
        const {mu,sigma}=actor(this.params,s);
        const f=step(s,k===0 ? torque : torqueOf(mu+sigma*noise[k]),t-1+k);
        deltas.push(residual(signal(f,this.critic,k+1<noise.length),this.gamma));
        if (f.terminated || f.truncated) break;
        s=f.after;
      }
      // 每条记录内无重置，五组系数读取同一串 TD 误差。
      lambdas.forEach((l,j)=>this.values[j].push(deltas.reduceRight((a,d)=>d+this.gamma*l*a,0)));
    }
  }

  result(reference:number) {
    return this.values.map((samples,i)=>{
      const {mean,sd}=summarize(samples);
      const avg=(x:number)=>samples.reduce((s,v)=>s+(v-x)**2,0)/samples.length;
      return {lambda:lambdas[i],mean,sd,bias:mean-reference,variance:avg(mean),mse:avg(reference)};
    });
  }
}

export function probe(data:ReferenceData,at:number,model:number) {
  const {params,path,snapshots,gamma}=data;
  const pairs=new Branches(params,path[at],gamma);
  const scores=new RepeatedScores(path[at],params,snapshots[model],gamma);
  return {pairs,scores};
}
