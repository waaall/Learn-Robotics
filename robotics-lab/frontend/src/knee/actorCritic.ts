// 第 10 课训练协议：独立拟合使用固定数据，联合更新每轮重新与环境交互。
import { Critic, label, returnError, type Target, type ValueUpdate } from "./critic";
import { policyRecord } from "./policyEvaluation";
import { policyDefaults, PolicyTrainer, type PolicyBatch, type PolicyUpdate } from "./policyGradient";

// 讲义重点复算的动作步号；数组下标在读取轨迹时再换算。
export const referenceStep = 8;
export const methods = ["reinforce","mc","td"] as const;
export type Method = typeof methods[number];
export const names = { reinforce: "REINFORCE", mc: "MC 基线", td: "TD(0)" };
const targets: Target[] = ["mc","td"];
export const criticSeed = (seed: number) => seed + 3;

export class FrozenExperiment {
  readonly training;
  readonly validation;
  readonly models;
  readonly updates: Partial<Record<Target,ValueUpdate>> = {};

  constructor(batch: PolicyBatch, seed: number, gamma: number) {
    // 复制同一 Actor，单独产生初态和噪声。第 09 课复现批次只用于验证。
    const sampler = new PolicyTrainer({...policyDefaults,seed:seed+10,gamma});
    sampler.params.set(batch.before);
    this.training = sampler.sample().trajectories.flat(2);
    this.validation = batch.trajectories.flat(2);
    this.models = { mc: new Critic(criticSeed(seed),gamma), td: new Critic(criticSeed(seed),gamma) };
  }

  train(n: number) {
    for (let i=0; i<n; i++) for (const mode of targets)
      this.updates[mode] = this.models[mode].fit(this.training,mode);
  }

  measure() {
    const error = (mode: Target) => returnError(this.validation,this.models[mode].params);
    return { round: this.models.mc.rounds, mc:error("mc"), td:error("td") };
  }
}

export type JointUpdate = { policy: PolicyUpdate; value?: ValueUpdate };

export class JointTrainer {
  readonly policy;
  readonly critic?: Critic;
  first?: JointUpdate;
  last?: JointUpdate;
  constructor(readonly mode: Method, config = policyDefaults) {
    this.policy = new PolicyTrainer(config);
    if (mode !== "reinforce") this.critic = new Critic(criticSeed(config.seed),config.gamma);
  }

  train() {
    const { policy, mode, critic } = this;
    let value: ValueUpdate | undefined;
    if (mode==="reinforce") policy.train(1);
    else {
      // 两条梯度路径只读采集时的快照。即使先应用价值更新，策略也看不到更新后的估值。
      const rows = policy.sample().trajectories.flat(2);
      value = critic!.fit(rows,mode);
      const frozen = value.before;
      policy.train(1,row=>{
        const y = label(row,frozen,policy.config.gamma);
        return y[mode]-y.value;
      });
    }
    this.last = { policy: policy.last!, value };
    this.first ??= this.last;
  }
}

export function comparison(seed: number) {
  return methods.map(mode=>new JointTrainer(mode,{...policyDefaults,seed}));
}

export function checkpoint(runs: JointTrainer[]) {
  return runs.map(run=>({ ...policyRecord(run.policy), mode: run.mode, name:names[run.mode], loss: run.last?.value?.loss }));
}
export type Checkpoint = ReturnType<typeof checkpoint>;
