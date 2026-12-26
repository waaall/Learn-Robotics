// 第 07 课：在第 06 课训练器上记录批次，单项梯度及步长实验只修改独立副本。
import { torques } from "./model";
import { evaluate } from "./training";
import { adam, netDefaults, parameterIndex, ValueNet } from "./valueNet";
import type { Dataset, Sample } from "./valueSamples";

function frozen(source: ValueNet) {
  const net = new ValueNet(source.options);
  net.params.set(source.params);
  return net;
}

function snapshot(net: ValueNet, data: Dataset) {
  return {
    epoch: net.epochs, updates: net.updates, train: net.measure(data.train),
    validation: net.measure(data.validation), control: evaluate(net.policy()),
  };
}

type Step = {
  before: ValueNet; after: ValueNet; rows: Sample[]; gradient: Float64Array;
  first: Float64Array; second: Float64Array; update: number;
};

// 只记录第一轮的完整参数。后续检查点使用同一优化器、随机序列和数据，不从快照重启。
export function traceEpoch(data: Dataset, lr = netDefaults.lr) {
  const net = new ValueNet({ ...netDefaults, lr });
  let before = frozen(net);
  const steps: Step[] = [];
  const checks = [snapshot(net, data)];
  net.epoch(data.train, record => {
    const after = frozen(net);
    steps.push({ ...record, before, after, update: net.updates });
    before = after;
  });
  checks.push(snapshot(net, data));
  return { net, data, steps, checks };
}

export type Trace = ReturnType<typeof traceEpoch>;

export function continueTraining(trace: Trace, until: number) {
  while (trace.net.epochs < until) trace.net.epoch(trace.data.train);
  return snapshot(trace.net, trace.data);
}

function residual(net: ValueNet, row: Sample, a: number) {
  return net.forward(row.state).scores[a] - row.target[a];
}

export function watch(trace: Trace, row: Sample, a: number) {
  const errors = [trace.steps[0].before, ...trace.steps.map(s => s.after)].map(net => residual(net, row, a));
  return { errors, included: trace.steps.findIndex(s => s.rows.includes(row)) };
}

// 对输出偏置，只有同一档的各状态残差有直接贡献。分母仍包括全部状态与动作。
export function batchDetail(step: Step, row: Sample, a: number) {
  const { before, after, rows, update } = step;
  const { c } = parameterIndex(before, a, 0);
  const error = residual(before, row, a);
  const own = rows.includes(row) ? error / (rows.length * torques.length) : 0;
  const gradient = step.gradient[c];
  const m = step.first[c] / (1 - adam.b1 ** update);
  const v = step.second[c] / (1 - adam.b2 ** update);
  const delta = after.params[c] - before.params[c];
  // 先替换输出层再替换隐藏层，把交叉项计入后者。两部分和偏置之和恰为预测变化。
  const h0 = before.forward(row.state).h, h1 = after.forward(row.state).h;
  const old = before.output(a, h0), updated = after.output(a, h0);
  const output = h0.reduce((sum, h, j) => sum + (updated.weights[j] - old.weights[j]) * h, 0);
  const hidden = h1.reduce((sum, h, j) => sum + updated.weights[j] * (h - h0[j]), 0);
  return {
    error, next: residual(after, row, a), gradient, own, others: gradient - own, m, v, delta, output, hidden,
    loss: before.measure(rows).loss, nextLoss: after.measure(rows).loss,
  };
}

// 同一个动作的半平方损失。中心差分独立重算两次前向值，不读取反传梯度。
export function inspectUnit(net: ValueNet, row: Sample, a: number, j: number, k: number, eps: number) {
  const { x, scores, h } = net.forward(row.state);
  const indices = parameterIndex(net, a, j);
  const { weights, bias } = net.unit(j);
  const z = weights.reduce((sum, w, i) => sum + w * x[i], bias);
  const error = scores[a] - row.target[a];
  const g = net.gradient([row], a).slice();
  const input = indices.w + k;
  const probe = frozen(net);
  const read = (change: number) => {
    probe.params[input] = net.params[input] + change;
    return 0.5 * residual(probe, row, a) ** 2;
  };
  const plus = read(eps), minus = read(-eps);
  return {
    x: x[k], z, h: h[j], v: net.params[indices.v], error,
    dc: g[indices.c], dv: g[indices.v], db: g[indices.b], dw: g[input],
    plus, minus, numeric: (plus - minus) / (2 * eps), kink: Math.abs(z) <= Math.abs(eps * x[k]),
  };
}

export type Scope = "bias" | "output" | "all";

// 固定一条样本和一个动作，重复普通梯度下降。每步重新前向与反传，不借用 Adam 的矩。
export function descent(net: ValueNet, row: Sample, a: number, rate: number, scope: Scope, count: number) {
  const trial = frozen(net);
  const { c } = parameterIndex(net, a, 0);
  const first = scope === "all" ? 0 : c;
  const end = scope === "bias" ? c + 1 : trial.params.length;
  const values = [trial.forward(row.state).scores];
  for (let i = 0; i < count; i++) {
    const gradient = trial.gradient([row], a);
    for (let j = first; j < end; j++) trial.params[j] -= rate * gradient[j];
    const next = trial.forward(row.state).scores;
    // 大步长试算到明显发散即停，避免非有限值传入图表。
    if (next.some(v => !Number.isFinite(v) || Math.abs(v) > 1e6)) break;
    values.push(next);
  }
  const errors = values.map(q => q[a] - row.target[a]);
  return { values, errors, stopped: values.length <= count };
}
