// 固定标签实验：首步分别执行九档力矩，后续按第 05 课的冻结策略推进仿真。
import { knee, step, torques, type Policy, type State } from "./model";
import { defaults, random, resetRange } from "./training";

export const sampling = { horizon: 8, train: 1024, validation: 256, trainSeed: 701, validationSeed: 702 };
export type Sample = { state: State; target: number[] };
export type Dataset = { train: Sample[]; validation: Sample[] };

export function branch(start: State, first: number, policy: Policy) {
  const terms = [];
  let state = start, total = 0, discount = 1;
  for (let t = 0; t < sampling.horizon; t++) {
    // 每个分支的续行动作序号从零开始，保证最大值并列时也可单独复算。
    const torque = t === 0 ? first : policy(state, t - 1);
    const frame = step(state, torque, t);
    total += discount * frame.reward;
    terms.push({ torque, reward: frame.reward, discount, total });
    if (frame.terminated || frame.truncated) break;
    state = frame.after;
    discount *= defaults.gamma;
  }
  return terms;
}

export function targets(start: State, policy: Policy) {
  return torques.map(first => branch(start, first, policy).at(-1)!.total);
}

function samples(policy: Policy, count: number, seed: number): Sample[] {
  const draw = random(seed);
  // 一半覆盖接近目标时的低速区，一半包含较大的初始偏差和制动速度。
  return Array.from({length: count}, (_, i) => {
    const near = i % 2 === 0;
    const state = {
      q: near ? knee.goal + (2 * draw() - 1) * 0.06 : draw() * resetRange.maxAngle,
      dq: (2 * draw() - 1) * (near ? 0.6 : 4),
      prev: torques[Math.floor(draw() * torques.length)],
    };
    return { state, target: targets(state, policy) };
  });
}

export function makeDataset(policy: Policy): Dataset {
  return {
    train: samples(policy, sampling.train, sampling.trainSeed),
    validation: samples(policy, sampling.validation, sampling.validationSeed),
  };
}
