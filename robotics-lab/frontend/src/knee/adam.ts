// 共用的 Adam 更新：每个训练器独立保存矩，步骤编号从 1 开始。
export const adam = { b1: 0.9, b2: 0.999, eps: 1e-8 };

export function applyAdam(params: Float64Array, gradient: Float64Array, first: Float64Array,
  second: Float64Array, step: number, lr: number) {
  const { b1, b2, eps } = adam;
  const rate = lr / (1 - b1 ** step);
  const correction = 1 / (1 - b2 ** step);
  for (let i = 0; i < gradient.length; i++) {
    first[i] = b1 * first[i] + (1 - b1) * gradient[i];
    second[i] = b2 * second[i] + (1 - b2) * gradient[i] ** 2;
    params[i] -= rate * first[i] / (Math.sqrt(second[i] * correction) + eps);
  }
}
