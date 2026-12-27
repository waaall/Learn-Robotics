// 第 09 课：将膝关节观测映射为一维高斯分布，区分原样本、归一化动作和物理力矩。
import { knee, type State } from "./model";
import { encode } from "./valueNet";

export const logScale = { min: -4, max: 0.5 };
export const nearLimit = (torque: number) => Math.abs(torque) >= 0.95 * knee.limit;
export const torqueOf = (u: number) => knee.limit * Math.tanh(u);

// Box–Muller：抽数器返回 [0,1)，故对数的参数在 (0,1]。不缓存另一个样本。
export function normal(draw: () => number) {
  return Math.sqrt(-2 * Math.log1p(-draw())) * Math.cos(2 * Math.PI * draw());
}

// 直接由 u 计算 ln(1 − tanh² u)，避免大样本舍入为 ±1。
export function logJacobian(u:number) {
  return 2 * (Math.LN2 - Math.abs(u) - Math.log1p(Math.exp(-2 * Math.abs(u))));
}

// 归一化动作 a 的对数密度：从高斯对数密度中减去对数雅可比。
export function logDensity(u: number, mu: number, sigma: number) {
  const z = (u - mu) / sigma;
  return -0.5 * z * z - Math.log(sigma) - 0.5 * Math.log(2 * Math.PI) - logJacobian(u);
}

// 两个输出各有一行参数，首项为偏置。保留限幅前的读数，反传时区分平坦区。
export function actor(params: Float64Array, state: State) {
  const x = [1, ...encode(state)];
  let mu = 0, raw = 0;
  for (let i = 0; i < x.length; i++) {
    mu += params[i] * x[i];
    raw += params[x.length + i] * x[i];
  }
  const logSigma = Math.min(logScale.max, Math.max(logScale.min, raw));
  return { x, mu, raw, logSigma, sigma: Math.exp(logSigma) };
}

// 固定采样值 u 而非噪声 z，对两个仿射输出求导；限幅折点约定取零。
export function scoreTerms(u: number, output: ReturnType<typeof actor>) {
  const { mu, sigma, raw } = output;
  const z = (u - mu) / sigma;
  const active = raw > logScale.min && raw < logScale.max;
  return { mu: z / sigma, logSigma: z*z - 1, raw: active ? z*z - 1 : 0, z, active };
}
