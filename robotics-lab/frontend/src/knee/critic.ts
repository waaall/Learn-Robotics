// 第 10 课：有限时域状态价值网络。输入步号从 1 开始，预测包含当前奖励的回报。
import { applyAdam } from "./adam";
import { initial, knee, type State } from "./model";
import type { PolicyStep } from "./policyGradient";
import { random } from "./training";
import { encode } from "./valueNet";

export type Target = "mc" | "td";
export const criticDefaults = { width: 32, lr: 0.035 };
const stride = encode(initial()).length + 2;
const head = stride * criticDefaults.width;
export const valueIndex = (unit: number) => ({ w: stride*unit+1, v: head+1+unit, bias: head });

export function features(s: State, step: number) {
  return [1, ...encode(s), (knee.steps-step+1)/knee.steps];
}

// 每行第一个数为偏置。只在反传或检查单元时保留激活值。
export function predict(p: Float64Array, x: number[], hidden?: Float64Array) {
  let value = p[head];
  for (let j=0; j<criticDefaults.width; j++) {
    const offset = stride*j;
    let z = 0;
    for (let i=0; i<stride; i++) z += p[offset+i]*x[i];
    const h = Math.max(0,z);
    if (hidden) hidden[j] = h;
    value += h*p[head+1+j];
  }
  return value;
}

function successor(row: PolicyStep, p: Float64Array, gamma: number, bias = 0) {
  const f = row.frame;
  // 本课把窗口末步定义为任务结束。外部采样器提前切段时不能套用这一规则。
  const mask = f.terminated || f.truncated ? 0 : 1;
  const next = mask ? predict(p,features(f.after,f.step+1)) + bias : 0;
  return { mask, next, td:f.reward+gamma*next };
}

export function label(row: PolicyStep, p: Float64Array, gamma: number, bias = 0) {
  const { mask,next,td } = successor(row,p,gamma,bias);
  const value = predict(p,features(row.frame.before,row.frame.step));
  return { mask, next, value, td, mc:row.future, delta:td-value };
}

// 目标按更新前参数求值且不反传。将单样本半平方损失的梯度累加至缓冲区。
function backward(p: Float64Array, x: number[], h: Float64Array, error: number, g: Float64Array) {
  g[head] += error;
  for (let j=0; j<h.length; j++) {
    if (!h[j]) continue;
    const v = head+1+j;
    g[v] += error*h[j];
    const factor = error*p[v];
    for (let i=0; i<stride; i++) g[stride*j+i] += factor*x[i];
  }
}

export function inspectValue(row: PolicyStep, p: Float64Array, target: number, unit: number, eps = 1e-5) {
  const x = features(row.frame.before,row.frame.step);
  const h = new Float64Array(criticDefaults.width), g = new Float64Array(p.length);
  const value = predict(p,x,h), error = value-target;
  backward(p,x,h,error,g);
  function difference(index: number) {
    const copy = p.slice();
    function loss(offset: number) {
      copy[index] = p[index]+offset;
      return 0.5*(predict(copy,x)-target)**2;
    }
    return (loss(eps)-loss(-eps))/(2*eps);
  }
  const { w,v } = valueIndex(unit);
  return { x, h, value, error, g, loss: 0.5*error**2, eps, dw: difference(w), dv: difference(v) };
}

export class Critic {
  readonly params = new Float64Array(head+1+criticDefaults.width);
  private readonly first = new Float64Array(this.params.length);
  private readonly second = new Float64Array(this.params.length);
  rounds = 0;
  constructor(seed: number, readonly gamma: number, readonly lr = criticDefaults.lr) {
    const draw = random(seed);
    for (let j=0; j<criticDefaults.width; j++) {
      for (let i=1; i<stride; i++) this.params[stride*j+i] = draw()-0.5;
      this.params[head+1+j] = (draw()-0.5)*0.2;
    }
  }

  fit(rows: PolicyStep[], mode: Target | Float64Array) {
    if (!rows.length || (typeof mode!=="string" && mode.length!==rows.length))
      throw new RangeError("价值目标与有效步必须一一对应");
    const before = this.params.slice(), gradient = new Float64Array(before.length);
    const h = new Float64Array(criticDefaults.width);
    let loss = 0;
    for (const [i,row] of rows.entries()) {
      const f = row.frame;
      const x = features(f.before,f.step);
      const value = predict(before,x,h);
      // 外部目标按采集顺序冻结；MC 与一步 TD 保留原来的计算顺序。
      const target = typeof mode!=="string" ? mode[i] :
        mode==="mc" ? row.future : successor(row,before,this.gamma).td;
      const error = value-target;
      loss += 0.5*error**2;
      backward(before,x,h,error,gradient);
    }
    for (let i=0; i<gradient.length; i++) gradient[i] /= rows.length;
    applyAdam(this.params,gradient,this.first,this.second,++this.rounds,this.lr);
    return { before, after: this.params.slice(), gradient, loss: loss/rows.length, count: rows.length,
      first: this.first.slice(), second: this.second.slice(), round: this.rounds };
  }
}
export type ValueUpdate = ReturnType<Critic["fit"]>;

export function returnError(rows: PolicyStep[], params: Float64Array) {
  let sum = 0;
  for (const row of rows) {
    const value = predict(params,features(row.frame.before,row.frame.step));
    sum += (value-row.future)**2;
  }
  return Math.sqrt(sum/rows.length);
}
