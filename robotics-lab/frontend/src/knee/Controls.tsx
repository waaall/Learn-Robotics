// 三个膝关节实验共用的物理量、参数输入与观测格式。
import { knee, period, type Weights } from "./model";

export const degrees = (q: number) => q * 180 / Math.PI;
export const radians = (angle: number) => angle * Math.PI / 180;
export const fmt = (x: number, places = 3) => x.toFixed(places);
export const pct = (value: number) => `${fmt(value * 100, 1)}%`;
export const target = fmt(degrees(knee.goal), 0) + "°";
export type Score = { w: Weights; gamma: number };
export const terms: Record<keyof Weights, string> = {
  position: "位置误差", speed: "角速度", effort: "力矩", change: "动作变化",
};
export const keys = Object.keys(terms) as (keyof Weights)[];

type SliderProps = {
  label: string; value: number; min: number; max: number; step: number;
  unit?: string; onChange: (value: number) => void;
};

export function Slider({ label, value, min, max, step, unit, onChange }: SliderProps) {
  const precision = step.toString().split(".")[1]?.length ?? 0;
  return (
    <label className="kn-slider">
      <span>{label}</span>
      <strong>{fmt(value, precision)} {unit}</strong>
      <input type="range" aria-label={label} min={min} max={max} step={step}
        value={value} onChange={e => onChange(+e.target.value)} />
    </label>
  );
}

export function HoldCriterion() {
  return <p className="kn-note">目标角 {target}。首次到达只检查角度；停稳要求记录末尾连续
    {" "}{fmt(knee.holdSteps * period, 2)} s 内角度误差不超过 {knee.angleTol} rad，
    角速度绝对值不超过 {knee.speedTol} rad/s。调节时间从起点计至最终稳定段的首个合格采样点。</p>;
}
