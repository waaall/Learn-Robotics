// 独立评估仅使用冻结权重；各训练配置都按第 03 课原始奖励和相同初态计分。
import { initial, knee, type Policy } from "./model";
import { evaluate, random, resetRange } from "./training";
import type { Dqn, Experience } from "./dqn";
import { ValueNet } from "./valueNet";

const testSeed = 8173;
export function makeTestStarts(count: number, seed = testSeed) {
  const draw = random(seed);
  return Array.from({ length: count }, () =>
    initial(draw()*resetRange.maxAngle, (2*draw()-1)*resetRange.maxSpeed));
}

export const extraStarts = makeTestStarts(64);

export function checkpoint(trainer: Dqn) {
  const net = new ValueNet(trainer.online.options);
  net.params.set(trainer.online.params);
  const policy: Policy = net.policy();
  return {
    steps: trainer.steps, updates: trainer.online.updates, config: trainer.config, policy,
    result: evaluate(policy), loss: trainer.lastLoss,
  };
}

export type Checkpoint = ReturnType<typeof checkpoint>;

// 只统计动作前进入角度容差带的样本，区分运动方向和速度是否已满足停稳要求。
export function speedCounts(rows: Experience[]) {
  let positive = 0, negative = 0, slow = 0;
  for (const { frame: { before: s } } of rows) {
    if (Math.abs(s.q-knee.goal) > knee.angleTol) continue;
    if (s.dq > knee.speedTol) positive++;
    else if (s.dq < -knee.speedTol) negative++;
    else slow++;
  }
  return { positive, negative, slow, size: rows.length, near: positive+negative+slow };
}
