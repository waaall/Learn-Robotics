// 第一课的有限步数表格学习。只从小车交互取样，不把对照策略作为训练数据。
import {
  actions,
  origin,
  coastPolicy,
  rollout,
  step,
  track,
  type Action,
  type State,
  type Transition,
} from "./cart-model";

export const exploration = 0.2;
type Scores = Map<string, number[]>;
export type Training = {
  q: Scores;
  seed: number;
  rounds: number;
  returns: number[];
  first?: { action: Action; old: number; reward: number; future: number };
};
export function start(): Training {
  return { q: new Map(), seed: 42, rounds: 0, returns: [] };
}
export const total = (rows: Transition[]) =>
  rows.reduce((sum, r) => sum + r.reward, 0);

// 保留剩余步数：本实验只优化指定预算内的总分，超出预算的奖励不计入。
function key(s: State, t: number) {
  return [s.x, s.v, track.limit - t].join(":");
}
export function scores(q: Scores, s: State, t: number) {
  return q.get(key(s, t)) ?? actions.map(() => 0);
}
function rng(seed: number) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
}

// 手动回看与在线训练共用一次更新。确定性环境，折扣和更新率均为 1。
function updateValue(q: Scores, row: Transition, t: number) {
  const { state, action, reward, next, end } = row;
  const nextValues = scores(q, next, t + 1);
  const future = end ? 0 : Math.max(...nextValues);
  const updated = scores(q, state, t).slice();
  const index = actions.indexOf(action);
  const old = updated[index];
  updated[index] = reward + future;
  q.set(key(state, t), updated);
  return { old, action, reward, future, nextValues, value: updated[index] };
}

// 固定同一条成功轨迹，只切换计分规则。反向重放不读写自动训练的表。
export function backupTrace(withCosts: boolean) {
  const rows = rollout(coastPolicy, track.cost).map((row) => ({
    ...row,
    reward: withCosts
      ? row.reward
      : row.next.x === track.goal
        ? track.bonus
        : 0,
  }));
  const q: Scores = new Map();
  return rows
    .map((row, t) => ({ row, t }))
    .reverse()
    .map(({ row, t }) => ({
      row,
      t,
      ...updateValue(q, row, t),
    }));
}

function episode(
  q: Scores,
  random: () => number,
  learn: boolean,
  inspect?: (info: NonNullable<Training["first"]>) => void,
) {
  const rows: Transition[] = [];
  let state = origin;
  for (let t = 0; t < track.limit; t++) {
    const values = scores(q, state, t);
    const best = Math.max(...values);
    const choices =
      learn && random() < exploration
        ? actions
        : actions.filter((_, i) => values[i] === best);
    const a = choices[Math.floor(random() * choices.length)];
    const row = step(state, a, t, track.cost, 0, random);
    rows.push(row);
    if (learn) {
      const change = updateValue(q, row, t);
      if (t === 0) inspect?.(change);
    }
    state = row.next;
    if (row.end) break;
  }
  return rows;
}

export function train(previous: Training, n: number): Training {
  const q = new Map(previous.q),
    returns = previous.returns.slice();
  let first = previous.first;
  const rounds = previous.rounds + n;
  for (let i = previous.rounds; i < rounds; i++) {
    const rows = episode(
      q,
      rng(Math.imul(i + previous.seed, 2654435761)),
      true,
      i === rounds - 1
        ? (info) => {
            first = info;
          }
        : undefined,
    );
    returns.push(total(rows));
  }
  return { q, rounds, seed: previous.seed, returns, first };
}

// 独立评估时关闭探索，不写入表格。固定随机流使训练前后可复查。
export function evaluate(q: Scores, n = 50) {
  const random = rng(971);
  const trials = Array.from({ length: n }, () => episode(q, random, false));
  return {
    rows: trials[0],
    mean: trials.reduce((s, r) => s + total(r), 0) / n,
    wins: trials.filter((rows) => rows.at(-1)?.next.x === track.goal).length,
    n,
  };
}
