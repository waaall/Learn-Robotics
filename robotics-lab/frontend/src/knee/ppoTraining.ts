// 固定批次只更新策略；真实训练每轮重新采集并训练一次 Critic。两类实验不共享可变状态。
import { applyAdam } from "./adam";
import { criticSeed } from "./actorCritic";
import { Critic } from "./critic";
import { defaultLambda } from "./gae";
import { collectScored, RolloutBuffer, type ScoredStep } from "./gaeBuffer";
import { environmentCount, GaeTrainer } from "./gaeTraining";
import { frozenPolicy, policyRecord } from "./policyEvaluation";
import { addGradient, initialize, policyDefaults } from "./policyGradient";
import { batchObjective, clipDefault, standard, type Objective } from "./ppoObjective";
import { evaluate } from "./training";

export const demoBatches=[1,10];
export const protocol={length:24,lambda:defaultLambda,passes:4,columns:environmentCount};
export type Scheme=Objective & {name:string;once?:boolean};
const reference:Scheme={name:"GAE 单次",rule:"ratio",epsilon:clipDefault,once:true};
const ratio:Scheme={name:"无裁剪",rule:"ratio",epsilon:clipDefault};
const clamp:Scheme={name:"直接裁剪",rule:"clamp",epsilon:clipDefault};
const clipped:Scheme[]=[0.1,clipDefault,0.3].map(epsilon=>({rule:"ppo",epsilon,name:"PPO "+epsilon}));
export const fixedSchemes=[reference,ratio,clamp,...clipped];
export const trainingSchemes=[reference,ratio,...clipped];

export function initialOptimizer(seed:number) {
  const params=initialize({...policyDefaults,seed});
  return {params,first:new Float64Array(params.length),second:new Float64Array(params.length),step:0};
}
export type Optimizer=ReturnType<typeof initialOptimizer>;
export function copyOptimizer(s:Optimizer):Optimizer {
  return {params:s.params.slice(),first:s.first.slice(),second:s.second.slice(),step:s.step};
}

export function advanceActor(s:Optimizer,gradient:Float64Array,lr=policyDefaults.lr) {
  applyAdam(s.params,gradient,s.first,s.second,++s.step,lr);
}

// 直接使用旧策略得分函数复算第 11 课的梯度，不依赖概率比实现。
export function gaeGradient(batch:ScoredStep[]) {
  const g=new Float64Array(batch[0].row.output.x.length*2);
  for(const {row,advantage} of batch)
    addGradient(g,{...row,weight:row.discount*advantage},protocol.columns);
  return g;
}

export class PpoTrainer {
  readonly config;
  readonly state;
  readonly critic;
  private readonly buffer;
  rounds=0;
  steps=0;
  last?:ReturnType<typeof batchObjective>;
  constructor(readonly scheme:Scheme,seed=policyDefaults.seed) {
    this.config={...policyDefaults,seed};
    this.state=initialOptimizer(seed);
    this.critic=new Critic(criticSeed(seed),this.config.gamma);
    this.buffer=new RolloutBuffer(seed+100,this.config.gamma,protocol.columns);
  }

  get params() {return this.state.params;}

  collect() {
    return collectScored(this.buffer,this.params,this.critic.params,protocol.length,protocol.lambda);
  }

  train() {
    const {scheme,state,critic}=this;
    const batch=this.collect();
    // 旧密度、原始 u、优势与目标均来自同一快照。反复优化时不重算 GAE。
    if (scheme.once) advanceActor(state,gaeGradient(batch));
    else for(let i=0;i<protocol.passes;i++)
      advanceActor(state,batchObjective(batch,state.params,scheme,protocol.columns).gradient);
    const value=critic.fit(batch.map(b=>b.row),Float64Array.from(batch,b=>b.target));
    this.steps+=batch.length;
    this.rounds++;
    this.last=batchObjective(batch,this.params,scheme,protocol.columns);
    return {batch,value};
  }
}

// 按目标类型和裁剪系数定位默认方案，避免菜单换序后选错对照组。
export function standardIndex(schemes:Scheme[]) {
  return schemes.findIndex(s=>s.rule===standard.rule && s.epsilon===standard.epsilon);
}

export function trainingSet(seed:number) {
  return trainingSchemes.map(s=>new PpoTrainer(s,seed));
}

export function measureTraining(runs:PpoTrainer[]) {
  return runs.map(run=>{
    const d=run.last;
    return {...policyRecord(run),name:run.scheme.name,updates:run.state.step,criticUpdates:run.critic.rounds,
      kl:d?.kl,outside:d ? d.outside/d.count : 0,flat:d ? d.flat/d.count : 0};
  });
}

// 重建指定批次的旧策略、Critic 与历史矩。前面的批次严格执行第 11 课定长协议。
export function frozenBatch(number:number,seed=policyDefaults.seed) {
  const trainer=new PpoTrainer(reference,seed);
  for(let i=1;i<number;i++) trainer.train();
  const old=copyOptimizer(trainer.state);
  const batch=trainer.collect();
  return {number,seed,old,batch};
}
export type FrozenBatch=ReturnType<typeof frozenBatch>;

export function firstCheck(data:FrozenBatch) {
  const gae=new GaeTrainer(protocol.lambda,data.seed,protocol.length);
  for(let i=1;i<data.number;i++) gae.train();
  const u=gae.train();
  const s=copyOptimizer(data.old);
  const d=batchObjective(data.batch,s.params,standard,protocol.columns);
  advanceActor(s,d.gradient);
  return {gae:u,ppo:s,gradient:d.gradient,ratios:d.ratios};
}

export class FixedComparison {
  private readonly states;
  readonly initial;
  pass=0;
  constructor(readonly data:FrozenBatch) {
    this.states=fixedSchemes.map(()=>copyOptimizer(data.old));
    this.initial=this.measure();
  }

  advance() {
    this.states.forEach((s,i)=>{
      const scheme=fixedSchemes[i];
      if (scheme.once && this.pass) return;
      const gradient=scheme.once ? gaeGradient(this.data.batch) :
        batchObjective(this.data.batch,s.params,scheme,protocol.columns).gradient;
      advanceActor(s,gradient);
    });
    this.pass++;
    return this.measure();
  }

  measure() {
    return this.states.map((s,i)=>{
      const scheme=fixedSchemes[i];
      const result=evaluate(frozenPolicy(s.params));
      const change=Math.hypot(...s.params.map((v,k)=>v-this.data.old.params[k]));
      const diagnostics=batchObjective(this.data.batch,s.params,scheme,protocol.columns);
      return {scheme,change,result,updates:s.step-this.data.old.step,...diagnostics};
    });
  }
}
