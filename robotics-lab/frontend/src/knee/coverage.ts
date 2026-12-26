// 第 05 课：固定的回放数据只用于描述分布；改变分箱后必须另建 Q 表训练。
import { coarse, grids, offset, original, size, type Grid } from "./bins";
import { knee, metrics, rollout, torqueIndex, torques, type Frame, type Weights } from "./model";
import { cases, defaults, evaluate, Trainer } from "./training";

export type Source = {
  trainer: Trainer; options: typeof defaults; w: Weights; disturbance: boolean;
};

export function replay(source: Source) {
  const policy = source.trainer.policy();
  return cases.map(s => rollout(policy, s, source.w, source.disturbance));
}

// 动作由动作前状态决定。优先寻找上一力矩相同、速度反向、粗箱合并的两个低速样本。
export function contrast(frames: Frame[]) {
  const tail = frames.slice(knee.steps - knee.holdSteps);
  for (const a of tail) {
    const b = tail.find(b => b.step > a.step && a.before.dq * b.before.dq < 0 &&
      a.torque !== b.torque && offset(a.before, coarse) === offset(b.before, coarse) &&
      offset(a.before, original) !== offset(b.before, original));
    if (b) return [a, b];
  }
  return [];
}

export function exampleCase(records: Frame[][]) {
  const i = records.findIndex(sequence => contrast(sequence).length > 0);
  if (i >= 0) return i;
  return Math.max(0, records.findIndex(sequence => !metrics(sequence).settled));
}

export function project(frames: Frame[], grid: Grid, previous: number) {
  const width = size(grid.angle), height = size(grid.speed);
  const hits = new Uint32Array(width * height);
  const actions = new Uint32Array(hits.length * torques.length);
  let samples = 0, seen = 0;
  for (const f of frames) {
    if (f.before.prev !== previous) continue;
    const cell = cellOf(f, grid);
    hits[cell]++;
    const index = cell * torques.length + torqueIndex(f.torque);
    if (actions[index]++ === 0) seen++;
    samples++;
  }
  return { grid, width, height, hits, actions, samples, seen, ratio: seen / actions.length };
}

export function cellOf(f: Frame, grid: Grid) {
  // 固定上一力矩后，二维下标按角度、角速度依次排列。
  return Math.floor(offset(f.before, grid) / torques.length ** 2);
}

export type Comparison = {
  grid: Grid; seed: number; updates: number; seen: number; capacity: number; ratio: number;
  rmse: number; settled: number; failed: number; meanReturn: number;
};

// 所有方案独立采样，使用相同的训练种子与转移预算；在批次之间交还浏览器主线程。
export function* retrain(budget: number, seeds: number[]) {
  if (!Number.isSafeInteger(budget) || budget < 1) throw new Error("训练步数须为正整数");
  const chunk = 10_000;
  for (const seed of seeds) {
    for (const grid of grids) {
      const trainer = new Trainer({ ...defaults, seed }, undefined, grid);
      while (trainer.updates < budget) {
        const goal = Math.min(budget, trainer.updates + chunk);
        while (trainer.updates < goal) trainer.learn();
        const result: Comparison | null = trainer.updates === budget ? {
          grid, seed, updates: trainer.updates, ...trainer.coverage(), ...evaluate(trainer.policy()),
        } : null;
        yield { grid, seed, updates: trainer.updates, result };
      }
    }
  }
}
