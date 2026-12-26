// 第 08 课：每步只执行一个力矩。经验池保存原始转移，目标在抽样后重新计算。
import { initial, step, torques, weights, type Frame } from "./model";
import { defaults, random, resetRange } from "./training";
import { huber, netDefaults, ValueNet } from "./valueNet";

export const dqnDefaults = {
  seed: netDefaults.seed, lr: .001, gamma: defaults.gamma, batch: netDefaults.batch,
  capacity: 8192, warmup: 512, stride: 2, sync: 200, decay: 16000, floor: .05,
  speed: weights.speed, change: weights.change,
};
export type DqnConfig = typeof dqnDefaults;
export type Experience = { frame: Frame; id: number; action: number; explore: boolean; epsilon: number };

export class Replay {
  readonly rows: Experience[] = [];
  private cursor = 0;

  constructor(readonly capacity: number) {}

  add(row: Experience) {
    this.rows[this.cursor] = row;
    this.cursor = (this.cursor + 1) % this.capacity;
  }

  // 均匀有放回抽样；同一条转移在一个批次内可能出现多次。
  sample(count: number, draw: () => number) {
    if (!this.rows.length) throw new RangeError("经验池为空");
    return Array.from({ length: count }, () => this.rows[Math.floor(draw() * this.rows.length)]);
  }
}

export function tdTarget(frame: Frame, gamma: number, future: number) {
  return frame.reward + (frame.terminated ? 0 : gamma * future);
}

export function inspectTD(row: Experience, online: ValueNet, target: ValueNet, gamma: number) {
  const { frame, action } = row;
  const q = online.forward(frame.before).scores;
  const next = target.forward(frame.after);
  const future = next.scores[next.action];
  const y = tdTarget(frame, gamma, future);
  const delta = y - q[action];
  return { row, q, next: next.scores, future, y, delta, loss: huber(delta) };
}

export type Inspection = ReturnType<typeof inspectTD>;
export type SyncEvent = {
  update: number; step: number; oldLoss: number; newLoss: number;
  before: Inspection; after: Inspection;
};

export class Dqn {
  readonly online: ValueNet;
  readonly target: ValueNet;
  readonly pool: Replay;
  private readonly behavior: () => number;
  private readonly reset: () => number;
  private readonly draw: () => number;
  readonly reward;
  private state = initial();
  private index = 0;
  steps = 0;
  episodes = 0;
  failures = 0;
  last?: Experience;
  terminal?: Experience;
  cutoff?: Experience;
  batch: Experience[] = [];
  probe: Experience[] = [];
  private episode: Experience[] = [];
  lastEpisode: Experience[] = [];
  latest?: { detail: Inspection; after: number };
  lastLoss?: number;
  syncs: SyncEvent[] = [];

  constructor(readonly config = dqnDefaults) {
    const { seed, lr, capacity, batch } = config;
    this.online = new ValueNet({ ...netDefaults, seed, lr, batch });
    this.target = new ValueNet(this.online.options);
    this.target.params.set(this.online.params);
    this.pool = new Replay(capacity);
    this.reward = { ...weights, speed: config.speed, change: config.change };
    // 分离动作、重置和抽样的随机流。检查记录及独立评估不消耗这些随机数。
    this.behavior = random(seed + 1);
    this.reset = random(seed + 2);
    this.draw = random(seed + 3);
  }

  get epsilon() {
    const { floor, decay, warmup } = this.config;
    return 1 - (1 - floor) * Math.min(1, Math.max(0, this.steps - warmup) / decay);
  }

  private inspectProbe() {
    const details = this.probe.map(r => inspectTD(r, this.online, this.target, this.config.gamma));
    return { loss: details.reduce((s, d) => s + d.loss, 0) / details.length, row: details[0] };
  }

  private optimize() {
    const { batch, gamma, sync } = this.config;
    this.batch = this.pool.sample(batch, this.draw);
    if (!this.probe.length) this.probe = this.batch;
    const detail = inspectTD(this.batch[0], this.online, this.target, gamma);
    // 临时向量只在本批内复用。标签是数值，不保留指向目标网络的梯度路径。
    const h = new Float64Array(this.target.width), scores = new Float64Array(torques.length);
    const labels = this.batch.map(({ frame, action }) => {
      const next = this.target.forward(frame.after, false, h, scores);
      return { state: frame.before, action, target: tdTarget(frame, gamma, scores[next.action]) };
    });
    this.lastLoss = this.online.fitActions(labels);
    this.latest = { detail, after: this.online.forward(detail.row.frame.before).scores[detail.row.action] };
    if (this.online.updates % sync === 0) {
      // 对同一批固定转移、同一组在线权重，单独测量复制目标网络的影响。
      const old = this.inspectProbe();
      this.target.params.set(this.online.params);
      const current = this.inspectProbe();
      this.syncs.push({
        update: this.online.updates, step: this.steps, oldLoss: old.loss, newLoss: current.loss,
        before: old.row, after: current.row,
      });
    }
  }

  interact() {
    const epsilon = this.epsilon;
    const explore = this.behavior() < epsilon;
    const action = explore ? Math.floor(this.behavior() * torques.length) : this.online.forward(this.state).action;
    const frame = step(this.state, torques[action], this.index, this.reward);
    const row = { frame, action, epsilon, explore, id: ++this.steps };
    this.last = row;
    this.episode.push(row);
    this.pool.add(row);
    const { warmup, stride } = this.config;
    if (this.steps >= warmup && (this.steps - warmup) % stride === 0) this.optimize();

    // 先存入动作后的真实状态，再重置下一条轨迹。达到记录长度依旧保留后继估值。
    if (frame.terminated || frame.truncated) {
      if (frame.terminated) { this.terminal = row; this.failures++; }
      if (frame.truncated) this.cutoff = row;
      this.episodes++;
      this.lastEpisode = this.episode;
      this.episode = [];
      this.index = 0;
      this.state = initial(this.reset() * resetRange.maxAngle, (2*this.reset()-1) * resetRange.maxSpeed);
    } else {
      this.state = frame.after;
      this.index++;
    }
  }

  train(count: number) {
    for (let i = 0; i < count; i++) this.interact();
  }
}
