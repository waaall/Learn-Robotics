// 第 09 课：复核一条样本的梯度和整批更新。所有试算都只读采样时的快照。
import { adam } from "./adam";
import { actor, logDensity, scoreTerms } from "./gaussian";
import { addGradient, fixedLoss, type PolicyBatch, type PolicyStep, type PolicyUpdate } from "./policyGradient";

export function inspectSample(batch: PolicyBatch, row: PolicyStep, index: number, epsilon: number, rate: number) {
  const { before, count, gradient } = batch;
  const { u, output } = row;
  const local = new Float64Array(before.length);
  addGradient(local, row, 1);
  const contribution = local[index] / count;
  // 在同一条记录上中心差分。只移动参数，不再采样，也不重新计算轨迹回报。
  function probe(delta: number) {
    const changed = before.slice();
    changed[index] += delta;
    return fixedLoss(changed, row);
  }
  const plus = probe(epsilon), minus = probe(-epsilon);
  // 只在副本上试一次单参数梯度下降，和真实的整批 Adam 区分。
  const trial = before.slice();
  trial[index] -= rate * local[index];
  const candidate = actor(trial, row.frame.before);
  const trialLog = logDensity(u, candidate.mu, candidate.sigma);
  return {
    trialValue: trial[index], trialLog, trialLoss: -row.weight * trialLog,
    score: scoreTerms(u, output), log: logDensity(u, output.mu, output.sigma), loss: fixedLoss(before, row),
    local: local[index], contribution, others: gradient[index] - contribution,
    plus, minus, numerical: (plus - minus) / (2*epsilon),
  };
}

export function inspectUpdate(update: PolicyUpdate, row: PolicyStep, index: number) {
  const { before, after, first, second, round } = update;
  const next = actor(after, row.frame.before);
  return {
    next, log: logDensity(row.u, next.mu, next.sigma), delta: after[index] - before[index],
    m: first[index] / (1 - adam.b1 ** round), v: second[index] / (1 - adam.b2 ** round),
  };
}
