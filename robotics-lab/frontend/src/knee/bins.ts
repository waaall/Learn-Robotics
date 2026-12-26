// 关节状态的离散化规则。训练索引、回放投影与热图共用同一组分箱阈值。
import { knee, torqueIndex, torques, type State } from "./model";

export const angleBins = [0.025, 0.055, 0.10, 0.17, 0.25, 0.35, 0.48, 0.60];
export const speedBins = [0.1, 0.35, 0.7, 1.2, 2, 3.5];
export type Grid = { label: string; angle: number[]; speed: number[] };

const split = (edges: number[]) => edges.flatMap((edge, i) =>
  [Number((((edges[i - 1] ?? 0) + edge) / 2).toFixed(6)), edge]);

export const original: Grid = { label: "第 04 课", angle: angleBins, speed: speedBins };
export const coarse: Grid = {
  label: "粗分箱",
  angle: angleBins.filter((_, i) => i % 2 === 1),
  speed: speedBins.filter((_, i) => i % 2 === 1),
};
export const local: Grid = {
  label: "低速加密", angle: angleBins, speed: [...split(speedBins.slice(0, 2)), ...speedBins.slice(2)],
};
export const fine: Grid = { label: "全域加密", angle: split(angleBins), speed: split(speedBins) };
export const grids = [coarse, original, local, fine];

export const size = (edges: number[]) => 2 * edges.length + 1;
export const capacity = (grid: Grid) => size(grid.angle) * size(grid.speed) * torques.length ** 2;

// 中心箱包含两个端点，向外各区间仅包含离零点较远的端点。
export function bin(value: number, edges: number[]) {
  let i = 0;
  while (i < edges.length && Math.abs(value) > edges[i]) i++;
  return value < 0 ? edges.length - i : edges.length + i;
}

export function interval(index: number, edges: number[]) {
  const i = index - edges.length;
  if (!i) return `[−${edges[0]}, ${edges[0]}]`;
  const outer = edges.at(Math.abs(i)) ?? "∞";
  const inner = edges[Math.abs(i) - 1];
  return i < 0 ? `${outer === "∞" ? "(" : "["}−${outer}, −${inner})`
    : `(${inner}, ${outer}${outer === "∞" ? ")" : "]"}`;
}

export function offset(s: State, grid: Grid) {
  const q = bin(s.q - knee.goal, grid.angle);
  const dq = bin(s.dq, grid.speed);
  return ((q * size(grid.speed) + dq) * torques.length + torqueIndex(s.prev)) * torques.length;
}
