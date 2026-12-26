// 记录的是动作前状态。两张图保持相同的色阶与上一力矩切片，空格表示无样本。
import { useState } from "react";
import { bin, interval, type Grid } from "./bins";
import { cellOf, project } from "./coverage";
import { knee, torques, type Frame } from "./model";
import { fmt } from "./Controls";

type Projection = ReturnType<typeof project>;
const colors = ["#edf2f5", "#b6dfdc", "#65bab9", "#238d93", "#115963"];
const thresholds = [1, 3, 10, 50];
function color(value: number) {
  return colors[thresholds.filter(n => value >= n).length];
}

export function Legend() {
  return <div className="bin-key">回放次数
    {["0", "1–2", "3–9", "10–49", "≥50"].map((text, i) =>
      <span key={text}><i style={{ background: colors[i] }} />{text}</span>)}
  </div>;
}

export function address(f: Frame, grid: Grid) {
  const x = bin(f.before.q - knee.goal, grid.angle), y = bin(f.before.dq, grid.speed);
  return `(${x}, ${y})`;
}

function cellText(data: Projection, cell: number) {
  const x = Math.floor(cell / data.height), y = cell % data.height;
  return `角差 ${interval(x, data.grid.angle)} rad；角速度 ${interval(y, data.grid.speed)} rad/s`;
}

// 按箱号等距排列，以便读出相邻分箱。分箱物理宽度在图下单独列出。
export function BinMap({ data, focus, partner }: { data: Projection; focus: Frame; partner?: Frame }) {
  const { grid, height, width, hits, actions } = data;
  const active = cellOf(focus, grid);
  const other = partner && cellOf(partner, grid);
  const [picked, setPicked] = useState<number | null>(null);
  const cell = picked ?? active;
  const values = actions.slice(cell * torques.length, (cell + 1) * torques.length);
  const sx = 320 / width, sy = 206 / height;
  const x = (index: number) => 33 + sx * Math.floor(index / height);
  const y = (index: number) => 6 + sy * (height - 1 - index % height);
  return <div className="bin-map">
    <div className="kn-row">
      <b>{grid.label} · {width} × {height} 箱</b>
      <span>覆盖率 <strong className="kn-a">{fmt(data.ratio * 100, 2)}%</strong></span>
    </div>
    <svg role="img" viewBox="0 0 364 248" aria-label={grid.label + "状态访问热图，方向键选择分箱"}
      tabIndex={0} onKeyDown={event => {
        const move: Record<string, number> = {
          ArrowLeft: cell >= height ? -height : 0,
          ArrowRight: cell < hits.length - height ? height : 0,
          ArrowDown: cell % height > 0 ? -1 : 0,
          ArrowUp: cell % height < height - 1 ? 1 : 0,
        };
        if (Object.hasOwn(move, event.key)) {
          event.preventDefault();
          setPicked(cell + move[event.key]);
        }
      }}>
      {Array.from(hits, (count, i) =>
        <rect key={i} x={x(i)} y={y(i)} width={sx} height={sy} stroke="white" strokeWidth="1"
          fill={color(count)} onClick={() => setPicked(i)}>
          <title>{cellText(data, i)}，{count} 次</title>
        </rect>)}
      <g pointerEvents="none">
        {other !== undefined && other !== active && <rect x={x(other) + 1} y={y(other) + 1} width={sx - 2} height={sy - 2}
          stroke="#784cab" strokeWidth="2.4" fill="none" />}
        <rect x={x(active) + 1} y={y(active) + 1} width={sx - 2} height={sy - 2}
          stroke="#ed832d" strokeWidth="2.6" fill="none" />
        {cell !== active && <rect x={x(cell)} y={y(cell)} width={sx} height={sy}
          stroke="#203951" strokeDasharray="4 1" strokeWidth="2" fill="none" />}
      </g>
      {[0, .5, 1].map(p => <g key={p} textAnchor="middle">
        <text x={33 + sx / 2 + (320 - sx) * p} y="227">{(width - 1) * p}</text>
        <text x="22" y={216 - sy / 2 - (206 - sy) * p}>{(height - 1) * p}</text>
      </g>)}
      <text x="193" y="244" textAnchor="middle">角度偏差箱号 →</text>
      <text transform="translate(10,109) rotate(-90)" textAnchor="middle">角速度箱号 →</text>
    </svg>
    <div className="kn-row">
      <span>已访问 {data.seen} / {actions.length} 组</span>
      <span>本格 {hits[cell]} 次</span>
    </div>
    <p aria-live="polite" className="kn-note">{cellText(data, cell)}</p>
    <div className="kn-note">输出力矩：
      {hits[cell] ? Array.from(values).flatMap((v, i) => v ? [`${torques[i]} N·m × ${v}`] : []).join("，") : "无记录"}
    </div>
    {picked !== null && <button className="kn-link" onClick={() => setPicked(null)}>返回所选步</button>}
  </div>;
}
