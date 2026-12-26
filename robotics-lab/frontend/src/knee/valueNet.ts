// 单隐藏层动作价值网络。前向读数、训练和闭环控制共用权重与输入变换。
import { knee, torques, type State } from "./model";
import { random } from "./training";
import type { Sample } from "./valueSamples";

export const netDefaults = { width: 32, seed: 42, lr: 0.005, batch: 32, weighted: false };
export function encode(s: State, mismatch = false) {
  return [(s.q - knee.goal) / knee.angleScale, s.dq / (mismatch ? 1 : knee.speedScale), s.prev / knee.limit];
}
export function best(values: ArrayLike<number>) {
  let j = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[j]) j = i;
  return j;
}

const inputs = 3, outputs = torques.length;
export type ActionLabel = { state: State; action: number; target: number };

// 阈值为 1 的 Huber 损失。限制大残差的导数，不裁剪奖励或目标。
export function huber(error: number) {
  const magnitude = Math.abs(error);
  return magnitude <= 1 ? 0.5 * error ** 2 : magnitude - 0.5;
}
export const adam = { b1: 0.9, b2: 0.999, eps: 1e-8 };

// 单项诊断与九档训练共用同一套参数位置。每个单元的偏置排在权重之前。
export function parameterIndex(net: ValueNet, action: number, unit: number) {
  const c = net.hiddenSize + action * (net.width + 1);
  const b = unit * (inputs + 1);
  return { c, v: c + 1 + unit, b, w: b + 1 };
}

type BatchRecord = {
  rows: Sample[]; gradient: Float64Array; first: Float64Array; second: Float64Array;
};
// 缩放仅改变不同状态在损失中的相对权重；验证 RMSE 始终使用原始回报。
function residualScale(target: number[], weighted: boolean) {
  return weighted ? 1 + Math.abs(target.reduce((a, b) => a + b, 0) / outputs) : 1;
}

export class ValueNet {
  readonly width: number;
  readonly params: Float64Array;
  readonly hiddenSize: number;
  private readonly grad: Float64Array;
  private readonly first: Float64Array;
  private readonly second: Float64Array;
  private readonly draw: () => number;
  updates = 0;
  epochs = 0;

  constructor(readonly options = netDefaults) {
    this.draw = random(options.seed);
    this.width = options.width;
    this.hiddenSize = this.width * (inputs + 1);
    const n = this.hiddenSize + outputs * (this.width + 1);
    this.params = new Float64Array(n);
    this.grad = new Float64Array(n);
    this.first = new Float64Array(n);
    this.second = new Float64Array(n);
    // 每行首项为偏置，其余为输入权重。两层均独立随机初始化权重。
    for (const [offset, fanIn, fanOut] of [[0, inputs, this.width], [this.hiddenSize, this.width, outputs]]) {
      for (let i = 0; i < fanOut; i++) {
        const start = offset + i * (fanIn + 1);
        for (let j = 1; j <= fanIn; j++) this.params[start + j] = (2 * this.draw() - 1) * Math.sqrt(6 / fanIn);
      }
    }
  }

  forward(s: State, mismatch = false, h = new Float64Array(this.width), scores = new Float64Array(outputs)) {
    const x = encode(s, mismatch);
    const w = this.params;
    for (let j = 0; j < this.width; j++) {
      const i = j * (inputs + 1);
      h[j] = Math.max(0, w[i] + w[i+1]*x[0] + w[i+2]*x[1] + w[i+3]*x[2]);
    }
    for (let a = 0; a < outputs; a++) {
      const i = this.hiddenSize + a * (this.width + 1);
      let y = w[i];
      for (let j = 0; j < this.width; j++) y += w[i+j+1] * h[j];
      scores[a] = y;
    }
    return { x, h, scores, action: best(scores) };
  }

  unit(index: number) {
    const i = index * (inputs + 1);
    return { bias: this.params[i], weights: this.params.slice(i+1, i+1+inputs) };
  }

  output(action: number, h: Float64Array) {
    const i = this.hiddenSize + action * (this.width + 1);
    const weights = this.params.slice(i + 1, i + 1 + this.width);
    return { bias: this.params[i], weights, terms: h.map((v, j) => v * weights[j]) };
  }

  // 单个输出对参数及共享特征的梯度贡献。固定标签训练与 DQN 共用反传路径。
  private addOutput(a: number, error: number, h: Float64Array, dh: Float64Array) {
    const i = this.hiddenSize + a * (this.width + 1);
    this.grad[i] += error;
    for (let j = 0; j < this.width; j++) {
      this.grad[i+j+1] += error * h[j];
      dh[j] += error * this.params[i+j+1];
    }
  }

  private addHidden(x: number[], h: Float64Array, dh: Float64Array) {
    for (let j = 0; j < this.width; j++) if (h[j] > 0) {
      const i = j * (inputs + 1);
      this.grad[i] += dh[j];
      for (let k = 0; k < inputs; k++) this.grad[i+k+1] += dh[j] * x[k];
    }
  }

  // 默认对九档取均值。指定一档时，只对该列计算损失，不再除以总档数。
  gradient(rows: Sample[], selected?: number) {
    const count = selected === undefined ? outputs : 1;
    this.grad.fill(0);
    const dh = new Float64Array(this.width);
    for (const row of rows) {
      const { x, h, scores } = this.forward(row.state);
      // 每档残差使用同一行尺度，平方损失及其导数都除以尺度的平方。
      const scale = residualScale(row.target, this.options.weighted);
      dh.fill(0);
      for (let a = 0; a < outputs; a++) {
        if (selected !== undefined && a !== selected) continue;
        const error = (scores[a] - row.target[a]) / (rows.length * count * scale ** 2);
        this.addOutput(a, error, h, dh);
      }
      this.addHidden(x, h, dh);
    }
    return this.grad;
  }

  // 每行可以有不同的执行动作。只回传该列的误差，目标已在网络外冻结。
  fitActions(rows: ActionLabel[]) {
    if (!rows.length) throw new RangeError("训练批次不能为空");
    this.grad.fill(0);
    const dh = new Float64Array(this.width), h = new Float64Array(this.width);
    const scores = new Float64Array(outputs);
    let loss = 0;
    for (const row of rows) {
      const { x } = this.forward(row.state, false, h, scores);
      const error = scores[row.action] - row.target;
      loss += huber(error);
      dh.fill(0);
      this.addOutput(row.action, Math.max(-1, Math.min(1, error)) / rows.length, h, dh);
      this.addHidden(x, h, dh);
    }
    this.update(this.grad);
    return loss / rows.length;
  }

  // Adam：每个小批次更新一遍一阶、二阶矩及全部可训练参数。
  private update(g: Float64Array) {
    const { b1, b2, eps } = adam;
    this.updates++;
    const rate = this.options.lr / (1 - b1 ** this.updates);
    const correction = 1 / (1 - b2 ** this.updates);
    for (let i = 0; i < g.length; i++) {
      this.first[i] = b1 * this.first[i] + (1 - b1) * g[i];
      this.second[i] = b2 * this.second[i] + (1 - b2) * g[i] ** 2;
      this.params[i] -= rate * this.first[i] / (Math.sqrt(this.second[i] * correction) + eps);
    }
  }

  epoch(train: Sample[], inspect?: (record: BatchRecord) => void) {
    const order = train.slice();
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(this.draw() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    for (let i = 0; i < order.length; i += this.options.batch) {
      const rows = order.slice(i, i + this.options.batch);
      this.update(this.gradient(rows));
      // 保存当次使用的梯度与更新后的矩，后续训练不得覆盖已记录的数组。
      inspect?.({ rows, gradient: this.grad.slice(), first: this.first.slice(), second: this.second.slice() });
    }
    this.epochs++;
  }

  measure(rows: Sample[], mismatch = false) {
    let sse = 0, loss = 0, correct = 0;
    for (const {state, target} of rows) {
      const {scores, action} = this.forward(state, mismatch);
      correct += Number(action === best(target));
      let sum = 0;
      for (let i = 0; i < outputs; i++) sum += (scores[i] - target[i]) ** 2;
      sse += sum;
      loss += sum / residualScale(target, this.options.weighted) ** 2;
    }
    return { loss: loss / (2 * rows.length * outputs), rmse: Math.sqrt(sse / (rows.length * outputs)), agreement: correct / rows.length };
  }

  policy(mismatch = false) {
    return (s: State) => torques[this.forward(s, mismatch).action];
  }
}
