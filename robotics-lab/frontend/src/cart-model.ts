// 一维小车的离散动力学。轨迹、策略比较和重复抽样共用同一个转移函数。
export const track = {
  goal: 8,
  speed: 2,
  limit: 12,
  bonus: 12,
  effort: 2,
  cost: 0.5,
};
export type State = { x: number; v: number };
export type Action = -1 | 0 | 1;
export const origin: State = { x: 0, v: 0 };
export const actions: Action[] = [-1, 0, 1];
export const label = (s: State, sensor = true) =>
  sensor ? "(" + s.x + ", " + s.v + ")" : String(s.x);
export const coastPolicy = (s: State): Action => (s.v === 0 ? 1 : 0);
export const fastPolicy = (s: State): Action => (s.v < track.speed ? 1 : 0);

export function step(
  state: State,
  action: Action,
  index: number,
  cost = track.cost,
  failure = 0,
  random = Math.random,
) {
  const applied = random() < failure ? 0 : action;
  return { state, action, applied, ...transition(state, applied, index, cost) };
}

// 将随机指令执行与确定性运动分离，便于枚举分支。
function transition(
  state: State,
  applied: Action,
  index: number,
  cost: number,
) {
  const velocity = Math.max(
    -track.speed,
    Math.min(track.speed, state.v + applied),
  );
  const x = Math.max(0, Math.min(track.goal, state.x + velocity));
  const next = { x, v: x === 0 && velocity < 0 ? 0 : velocity };
  const reached = x === track.goal;
  const reward =
    (reached ? track.bonus : 0) - cost - track.effort * Math.abs(applied);
  const end = reached ? "到达终点" : index + 1 >= track.limit ? "时间截断" : "";
  return { next, reward, end };
}
export type Transition = ReturnType<typeof step>;

export function rollout(policy: (s: State) => Action, cost: number) {
  const rows: Transition[] = [];
  let s = origin;
  while (true) {
    const row = step(s, policy(s), rows.length, cost);
    rows.push(row);
    if (row.end) return rows;
    s = row.next;
  }
}

export function discount(rows: Transition[], gamma: number) {
  let sum = 0;
  return rows.map((row, t) => {
    const weight = gamma ** t;
    const contribution = weight * row.reward;
    sum += contribution;
    return { ...row, weight, contribution, sum };
  });
}

// 失效和正常执行可能落入同一状态，先合并理论质量，再统计独立样本。
export function distribution(
  s: State,
  a: Action,
  p: number,
  n: number,
  random = Math.random,
) {
  const outcomes = new Map<string, { prob: number; count: number }>();
  const keyOf = (u: Action) => label(transition(s, u, 0, track.cost).next);
  for (const [u, mass] of [
    [a, 1 - p],
    [0, p],
  ] as const) {
    const key = keyOf(u);
    const entry = outcomes.get(key) ?? { prob: 0, count: 0 };
    entry.prob += mass;
    outcomes.set(key, entry);
  }
  for (let i = 0; i < n; i++) {
    const key = label(step(s, a, 0, track.cost, p, random).next);
    outcomes.get(key)!.count++;
  }
  return [...outcomes].filter(([, value]) => value.prob > 0);
}
