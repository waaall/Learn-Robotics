// 膝关节仿真：固定大腿，忽略足地接触。统一使用弧度、秒、千克和牛·米。
export const knee = {
  mass: 2,
  gravity: 9.81,
  com: 0.2,
  inertia: 0.12,
  damping: 0.08,
  dt: 0.002,
  substeps: 10,
  steps: 100,
  goal: Math.PI / 6,
  minQ: -Math.PI / 3,
  maxQ: Math.PI / 2,
  limit: 8,
  angleScale: 0.2,
  speedScale: 2,
  failure: 200,
  angleTol: 0.03,
  speedTol: 0.1,
  holdSteps: 15,
};
export const period = knee.dt * knee.substeps;
export const pulse = { start: 45, steps: 3, torque: -1.5 };
const halfLevels = 4;
export const torques = Array.from({ length: 2 * halfLevels + 1 },
  (_, i) => knee.limit * (i - halfLevels) / halfLevels);

export type State = { q: number; dq: number; prev: number };
export type Weights = { position: number; speed: number; effort: number; change: number };
export const weights: Weights = { position: 1, speed: 0.1, effort: 0.1, change: 0.05 };
export type Frame = {
  before: State;
  after: State;
  step: number;
  torque: number;
  external: number;
  cost: Weights;
  reward: number;
  terminated: boolean;
  truncated: boolean;
};

export const initial = (q = 0, dq = 0): State => ({ q, dq, prev: 0 });

export function acceleration(s: State, torque: number, external = 0) {
  const gravityTorque = knee.mass * knee.gravity * knee.com * Math.sin(s.q);
  return (torque + external - gravityTorque - knee.damping * s.dq) / knee.inertia;
}

// 奖励使用动作后的观测和限幅后的执行力矩；越界惩罚作为独立事件处理。
function score(before: State, after: State, terminated: boolean, w: Weights) {
  const cost = {
    position: w.position * ((knee.goal - after.q) / knee.angleScale) ** 2,
    speed: w.speed * (after.dq / knee.speedScale) ** 2,
    effort: w.effort * (after.prev / knee.limit) ** 2,
    change: w.change * ((after.prev - before.prev) / knee.limit) ** 2,
  };
  const reward = -(cost.position + cost.speed + cost.effort + cost.change)
    - (terminated ? knee.failure : 0);
  return { cost, reward };
}

function limit(torque: number) {
  return Math.max(-knee.limit, Math.min(knee.limit, torque));
}

// 状态索引与量化基线共享档位规则；正好在两档中间时取较大档位。
export function torqueIndex(torque: number) {
  return Math.round((1 + limit(torque) / knee.limit) * halfLevels);
}

export function step(
  before: State, command: number, index = 0, w = weights, external = 0, substeps = knee.substeps,
): Frame {
  if (!Number.isInteger(substeps) || substeps < 1) throw new RangeError("积分步数应为正整数");
  const torque = limit(command);
  const after = { q: before.q, dq: before.dq, prev: torque };
  // 半隐式欧拉法先更新速度。改变积分精度不改变决策周期。
  const dt = period / substeps;
  for (let i = 0; i < substeps; i++) {
    after.dq += acceleration(after, torque, external) * dt;
    after.q += after.dq * dt;
  }
  const terminated = after.q < knee.minQ || after.q > knee.maxQ;
  const truncated = !terminated && index + 1 >= knee.steps;
  const { cost, reward } = score(before, after, terminated, w);
  return { before, after, step: index + 1, torque, external, cost, reward, terminated, truncated };
}

export type Policy = (s: State, index: number) => number;

// 位置反馈不使用重力补偿，量化模式和学习策略共用同一组物理力矩。
export function pd(kp: number, kd: number, quantize = false): Policy {
  return (s) => {
    const u = limit(kp * (knee.goal - s.q) - kd * s.dq);
    return quantize ? torques[torqueIndex(u)] : u;
  };
}

function pdExample(name: string, kp: number, kd: number) {
  return { name, description: `连续 PD · Kp = ${kp}，Kd = ${kd}`, policy: pd(kp, kd) };
}

export const examples: { name: string; description: string; policy: Policy }[] = [
  pdExample("快速响应", 120, 4),
  pdExample("平稳跟踪", 80, 6),
  { name: "零力矩", description: "始终输出 0 N·m", policy: () => 0 },
];

export function rollout(policy: Policy, start = initial(), w = weights, disturbance = false): Frame[] {
  let state = start;
  const frames: Frame[] = [];
  for (let i = 0; i < knee.steps; i++) {
    const external = disturbance && i >= pulse.start && i < pulse.start + pulse.steps
      ? pulse.torque : 0;
    const row = step(state, policy(state, i), i, w, external);
    frames.push(row);
    if (row.terminated || row.truncated) break;
    state = row.after;
  }
  return frames;
}

export function rescore(frames: Frame[], w: Weights) {
  return frames.map(f => ({ ...f, ...score(f.before, f.after, f.terminated, w) }));
}

// 仅统计已记录窗口的折扣回报；与截断时仍需自举的训练目标区分。
export function returns(frames: Frame[], gamma: number) {
  const values = new Array<number>(frames.length);
  let future = 0;
  for (let i = frames.length - 1; i >= 0; i--) {
    future = frames[i].reward + gamma * future;
    values[i] = future;
  }
  return values;
}

// 末段诊断与评估统计采用同一套容差，避免图中标记与停稳率不一致。
export function withinLimits(state: State) {
  return {
    angle: Math.abs(state.q - knee.goal) <= knee.angleTol,
    speed: Math.abs(state.dq) <= knee.speedTol,
  };
}

export function metrics(frames: Frame[]) {
  if (!frames.length) throw new RangeError("评估至少需要一步记录");
  const start = frames[0].before;
  const direction = Math.sign(knee.goal - start.q);
  let first = Math.abs(start.q - knee.goal) <= knee.angleTol ? 0 : null;
  let squared = 0, peak = 0, overshoot = 0, saturated = 0;
  let consecutive = 0;
  for (const f of frames) {
    const error = f.after.q - knee.goal;
    const valid = withinLimits(f.after);
    if (valid.angle && first === null) first = f.step * period;
    consecutive = valid.angle && valid.speed ? consecutive + 1 : 0;
    squared += error * error;
    peak = Math.max(peak, Math.abs(f.torque));
    overshoot = Math.max(overshoot, direction ? direction * error : Math.abs(error));
    if (Math.abs(f.torque) >= knee.limit) saturated++;
  }
  const last = frames[frames.length - 1];
  const settled = !last.terminated && consecutive >= knee.holdSteps;
  const settling = settled ? (last.step - consecutive + 1) * period : null;
  return { rmse: Math.sqrt(squared / frames.length), peak, overshoot,
    saturation: saturated / frames.length, settled, first, settling, failed: last.terminated };
}
