// 第 09 课：有限窗口 REINFORCE。同组只共享起点，采完所有轨迹后才更新一次参数。
import { applyAdam } from "./adam";
import { actor, logDensity, logScale, nearLimit, normal, scoreTerms, torqueOf } from "./gaussian";
import { initial, knee, returns, step, type Frame, type State } from "./model";
import { defaults, random, resetRange } from "./training";
import { encode } from "./valueNet";

export const policyDefaults = {
  seed: defaults.seed, gamma: defaults.gamma, lr: 0.03, sigma: 0.35,
  groups: 8, paths: 4, baseline: true,
};
export type PolicyConfig = typeof policyDefaults;
export const inputCount = 1 + encode(initial()).length;

// 两个仿射输出共享观测。均值权重随机初始化，初始探索尺度与状态无关。
export function initialize({ seed, sigma }: PolicyConfig) {
  const draw = random(seed);
  const params = new Float64Array(inputCount * 2);
  for (let i = 1; i < inputCount; i++) params[i] = (2*draw()-1)*0.05;
  params[inputCount] = Math.log(sigma);
  return params;
}

export type PolicyStep = {
  frame: Frame; output: ReturnType<typeof actor>; u: number;
  future: number; base: number; discount: number; weight: number;
};

function collect(params: Float64Array, start: State, draw: () => number, gamma: number) {
  let state = start;
  const path: PolicyStep[] = [];
  for (let t = 0; t < knee.steps; t++) {
    const output = actor(params, state);
    const u = output.mu + output.sigma * normal(draw);
    const frame = step(state, torqueOf(u), t);
    path.push({ frame, output, u, future: 0, base: 0, weight: 0, discount: gamma ** t });
    if (frame.terminated || frame.truncated) break;
    state = frame.after;
  }
  // 只优化记录窗口内的累计回报。越界当步保留失败惩罚，窗口外不估算价值。
  const values = returns(path.map(p => p.frame), gamma);
  path.forEach((row, t) => { row.future = values[t]; });
  return path;
}

// 其他轨迹在同一时刻的回报作为基线，越界后按零计入，分母不随存活条数改变。
function assignWeights(group: PolicyStep[][], baseline: boolean) {
  const totals = new Float64Array(knee.steps);
  for (const path of group) path.forEach((row,t) => { totals[t] += row.future; });
  for (const path of group) path.forEach((row,t) => {
    row.base = baseline ? (totals[t] - row.future) / (group.length - 1) : 0;
    row.weight = row.discount * (row.future - row.base);
  });
}

// 固定状态、样本和评分，梯度仅沿当前对数密度回传。每条轨迹先求和，再对轨迹取平均。
export function addGradient(target: Float64Array, row: PolicyStep, count: number) {
  const { x } = row.output;
  const gradient = scoreTerms(row.u, row.output);
  const scale = -row.weight / count;
  for (let i = 0; i < x.length; i++) {
    target[i] += scale * gradient.mu * x[i];
    target[x.length+i] += scale * gradient.raw * x[i];
  }
}

export function fixedLoss(params: Float64Array, row: PolicyStep) {
  const { mu, sigma } = actor(params, row.frame.before);
  return -row.weight * logDensity(row.u, mu, sigma);
}

// 同起点分组采样与后续评分分离。第 11 课只需要原始轨迹与回报。
export function collectTrajectories(params: Float64Array, config: PolicyConfig, reset: () => number, draw: () => number) {
  return Array.from({length:config.groups},()=>{
    const start = initial(reset()*resetRange.maxAngle, (2*reset()-1)*resetRange.maxSpeed);
    return Array.from({length:config.paths},()=>collect(params,start,draw,config.gamma));
  });
}

function sampleBatch(params: Float64Array, config: PolicyConfig, reset: () => number, draw: () => number) {
  const { groups, paths, baseline } = config;
  const count = groups * paths;
  const gradient = new Float64Array(params.length);
  let steps = 0, failures = 0, limits = 0, totalSigma = 0, totalReturn = 0;
  const trajectories = collectTrajectories(params,config,reset,draw);
  for (const group of trajectories) {
    assignWeights(group, baseline);
    for (const path of group) {
      totalReturn += path[0].future;
      steps += path.length;
      if (path.at(-1)!.frame.terminated) failures++;
      for (const row of path) {
        if (nearLimit(row.frame.torque)) limits++;
        totalSigma += row.output.sigma;
        addGradient(gradient, row, count);
      }
    }
  }
  return { trajectories, before: params.slice(), gradient, count, steps, failures,
    meanReturn: totalReturn/count, meanSigma: totalSigma/steps, near: limits/steps };
}

export type PolicyBatch = ReturnType<typeof sampleBatch>;
export type PolicyUpdate = PolicyBatch & {
  round: number; first: Float64Array; second: Float64Array; after: Float64Array;
};

export class PolicyTrainer {
  readonly params: Float64Array;
  rounds = 0;
  steps = 0;
  last?: PolicyUpdate;
  firstUpdate?: PolicyUpdate;
  private pending?: PolicyBatch;
  private readonly draw: () => number;
  private readonly reset: () => number;
  private readonly first: Float64Array;
  private readonly second: Float64Array;

  constructor(readonly config = policyDefaults) {
    if (!Number.isInteger(config.groups) || config.groups < 1 || !Number.isInteger(config.paths) || config.paths < 2)
      throw new RangeError("每组至少需要两条轨迹");
    if (!(config.gamma >= 0 && config.gamma <= 1 && Number.isFinite(config.lr) && config.lr > 0
      && Math.log(config.sigma) > logScale.min && Math.log(config.sigma) < logScale.max))
      throw new RangeError("请检查折扣、标准差和学习率");
    this.params = initialize(config);
    this.first = new Float64Array(this.params.length);
    this.second = new Float64Array(this.params.length);
    this.draw = random(config.seed+1);
    this.reset = random(config.seed+2);
  }

  // 展开首批时仍未执行优化；反复查看同一批次不会消耗额外的随机数。
  sample() {
    if (!this.pending) {
      this.pending = sampleBatch(this.params, this.config, this.reset, this.draw);
      this.steps += this.pending.steps;
    }
    return this.pending;
  }

  train(n: number, advantage?: (row: PolicyStep) => number) {
    if (!Number.isSafeInteger(n) || n < 0) throw new RangeError("训练轮数应为非负整数");
    for (let i = 0; i < n; i++) {
      const batch = this.sample();
      // 第 10 课可替换评分。保留原留一基线以便对照，外层折扣和整批归一化保持不变。
      if (advantage) {
        batch.gradient.fill(0);
        for (const group of batch.trajectories) for (const path of group) for (const row of path) {
          row.weight = row.discount * advantage(row);
          addGradient(batch.gradient, row, batch.count);
        }
      }
      applyAdam(this.params, batch.gradient, this.first, this.second, ++this.rounds, this.config.lr);
      this.last = { ...batch, round: this.rounds, first: this.first.slice(),
        second: this.second.slice(), after: this.params.slice() };
      this.firstUpdate ??= this.last;
      this.pending = undefined;
    }
  }
}
