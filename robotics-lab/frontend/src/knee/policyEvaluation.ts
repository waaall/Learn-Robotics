// 第 09 课冻结评估：训练器只提供参数副本；评估噪声、初态和计分与训练相互独立。
import { actor, nearLimit, normal, torqueOf } from "./gaussian";
import { knee, metrics, returns, rollout, weights, type Policy } from "./model";
import type { PolicyTrainer } from "./policyGradient";
import { cases, defaults, evaluate, random } from "./training";

export const assessmentSeed = 9317;

// 每组初态拥有独立、可复现的整列噪声。其他轨迹提前终止不会改变本组的随机序列。
export function assessmentNoise(index: number) {
  const draw = random(assessmentSeed + index);
  return Array.from({ length: knee.steps }, () => normal(draw));
}

export function frozenPolicy(params: Float64Array, noise?: number[]): Policy {
  return (state, t) => {
    const { mu, sigma } = actor(params, state);
    return torqueOf(noise ? mu + sigma * noise[t] : mu);
  };
}

export function policyRecord(trainer: Pick<PolicyTrainer,"rounds"|"steps"|"params"|"config">) {
  const { rounds, steps } = trainer;
  const params = trainer.params.slice();
  const policy = frozenPolicy(params);
  // 固定输入计算 σ，避免把训练中访问的状态变化误判为分布宽度变化。
  const startSigma = cases.reduce((sum, state) => sum + actor(params, state).sigma, 0) / cases.length;
  return { rounds, steps, params, config: { ...trainer.config }, policy, startSigma, result: evaluate(policy) };
}
export type PolicyRecord = ReturnType<typeof policyRecord>;

// 表格与播放器读取同一组仿真记录。先算每条轨迹的指标，再对各初态等权平均。
export function policyTrials(select: (index: number) => Policy, disturbed: boolean) {
  const runs = cases.map((state, i) => rollout(select(i), state, weights, disturbed));
  const stats = runs.map(metrics);
  const meanReturn = runs.reduce((sum, run) => sum + returns(run, defaults.gamma)[0], 0) / runs.length;
  const near = runs.reduce((sum, run) =>
    sum + run.filter(f => nearLimit(f.torque)).length / run.length, 0) / runs.length;
  const rmse = stats.reduce((sum, m) => sum + m.rmse, 0) / runs.length;
  return { runs, meanReturn, rmse, near, settled: stats.filter(m => m.settled).length,
    failed: stats.filter(m => m.failed).length };
}
