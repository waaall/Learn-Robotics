// 膝关节表格 Q-learning：采样、单格更新、冻结评估分开，训练不调用 PD。
import { initial, knee, metrics, pd, returns, rollout, step, torqueIndex, torques, weights,
  type Frame, type Policy, type State, type Weights } from "./model";

export const defaults = { alpha: 0.3, epsilon: 0.08, gamma: 0.92, seed: 42 };
export const resetRange = { maxAngle: 0.9, maxSpeed: 1 };
// 两套 PD 基线采用同一组增益，仅切换输出量化；仅适用于本教学模型。
export const pdGains = { kp: 225, kd: 9.5 };
export const baseline = pd(pdGains.kp, pdGains.kd, true);
export const continuous = pd(pdGains.kp, pdGains.kd);
export const cases = [initial(), initial(0.2, 1), initial(0.2, -1), initial(0.4, 0.5),
  initial(0.4, -0.5), initial(0.6, 1), initial(0.75, -1), initial(0.85)];

// 沿角度与速度两轴在目标附近加密。区间外侧仍分正负，最中心区间包含零。
export const angleBins = [0.025, 0.055, 0.10, 0.17, 0.25, 0.35, 0.48, 0.60];
export const speedBins = [0.1, 0.35, 0.7, 1.2, 2, 3.5];
const actions = torques.length;
const cells = (angleBins.length * 2 + 1) * (speedBins.length * 2 + 1) * actions ** 2;

function bin(value: number, edges: number[]) {
  let i = 0;
  while (i < edges.length && Math.abs(value) > edges[i]) i++;
  return value < 0 ? edges.length - i : edges.length + i;
}

// 目标角固定；上一档力矩影响动作变化代价，因此也必须进入状态索引。
function offset(s: State) {
  const q = bin(s.q - knee.goal, angleBins);
  const dq = bin(s.dq, speedBins);
  const previous = torqueIndex(s.prev);
  return ((q * (speedBins.length * 2 + 1) + dq) * actions + previous) * actions;
}

// 训练与评估独立使用可复现的伪随机序列，重复查看曲线不会改变后续训练。
function random(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function greedy(q: Float64Array, from: number, draw: () => number) {
  // 并列最大值以蓄水池抽样等概率选取，避免初始全零表总选择最小力矩。
  let best = 0, ties = 1;
  for (let i = 1; i < actions; i++) {
    if (q[from + i] > q[from + best]) {
      best = i;
      ties = 1;
    } else if (q[from + i] === q[from + best]) {
      ties++;
      if (draw() * ties < 1) best = i;
    }
  }
  return best;
}

export type Update = {
  frame: Frame;
  action: number;
  explore: boolean;
  old: number;
  future: number;
  target: number;
  delta: number;
  value: number;
};

export class Trainer {
  private q = new Float64Array(cells);
  private counts = new Uint32Array(cells);
  private draw: () => number;
  private config: typeof defaults;
  private w: Weights;
  private state = initial();
  private index = 0;
  episodes = 0;
  updates = 0;
  last: Update | null = null;

  constructor(options = defaults, w = weights) {
    this.config = { ...options };
    this.w = { ...w };
    this.draw = random(options.seed);
  }

  values(s: State) {
    const start = offset(s);
    return Array.from(this.q.subarray(start, start + actions));
  }

  visits(s: State) {
    const start = offset(s);
    return Array.from(this.counts.subarray(start, start + actions));
  }

  learn(): Update {
    const from = offset(this.state);
    const { alpha, epsilon, gamma } = this.config;
    const explore = this.draw() < epsilon;
    const action = explore ? Math.floor(this.draw() * actions) : greedy(this.q, from, this.draw);
    const frame = step(this.state, torques[action], this.index, this.w);

    // 仅越界时后继价值为零；采样时间截断需使用重置前的末状态。
    let future = 0;
    if (!frame.terminated) {
      const to = offset(frame.after);
      future = this.q[to];
      for (let i = 1; i < actions; i++) future = Math.max(future, this.q[to + i]);
    }
    const old = this.q[from + action];
    const target = frame.reward + gamma * future;
    const delta = target - old;
    const value = old + alpha * delta;
    this.q[from + action] = value;
    this.counts[from + action]++;
    this.updates++;
    this.last = { frame, action, explore, old, future, target, delta, value };
    if (frame.terminated || frame.truncated) {
      this.episodes++;
      this.index = 0;
      this.state = initial(this.draw() * resetRange.maxAngle, (this.draw() * 2 - 1) * resetRange.maxSpeed);
    } else {
      this.state = frame.after;
      this.index++;
    }
    return this.last;
  }

  train(count: number) {
    if (!Number.isSafeInteger(count) || count < 0) throw new RangeError("回合数应为非负整数");
    const end = this.episodes + count;
    while (this.episodes < end) this.learn();
  }

  policy(seed = 123): Policy {
    const snapshot = this.q.slice();
    let draw = random(seed);
    return (s, index) => {
      // 每条回放从同一并列判定序列开始，评估组顺序不会影响单条轨迹。
      if (index === 0) draw = random(seed);
      return torques[greedy(snapshot, offset(s), draw)];
    };
  }
}

export function evaluate(policy: Policy, disturbance = false, w: Weights = weights, gamma = defaults.gamma) {
  let rmse = 0, settled = 0, failed = 0, meanReturn = 0;
  for (const start of cases) {
    const frames = rollout(policy, start, w, disturbance);
    const result = metrics(frames);
    meanReturn += returns(frames, gamma)[0];
    rmse += result.rmse;
    settled += Number(result.settled);
    failed += Number(result.failed);
  }
  const n = cases.length;
  return { rmse: rmse / n, settled: settled / n, failed: failed / n, meanReturn: meanReturn / n };
}
