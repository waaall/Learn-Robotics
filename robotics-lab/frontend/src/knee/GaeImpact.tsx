// 第 11 课的优势变化图。奖励影响比较两份正确评分，故障偏差比较相同奖励下的两种递推。
import { fmt } from "./Controls";
import type { Cell } from "./gaeBuffer";

type Difference = (t: number, env: number) => number;
type Position = { t: number; env: number };
type Props = {
  grid: Cell[][]; cursor: Position; choose: (cell: Position) => void;
  changed: Difference; mismatch: Difference;
};

export const different = (x: number) => Math.abs(x) > 1e-8;
const signed = (x: number) => (x > 0 ? "+" : "") + (Math.abs(x) < .005 ? x.toExponential(1) : fmt(x, 2));

export function GaeImpact({ grid, cursor, choose, changed, mismatch }: Props) {
  return <div className="ga-impact">
    <div className="kn-row"><b>按列向上追踪</b><span>下划线表示该行后重置</span></div>
    <div className="kn-scroll">
      <table aria-label="奖励影响与故障偏差">
        <thead><tr><th>行</th>{grid[0].map(c => <th key={c.env}>环境 {c.env}</th>)}</tr></thead>
        <tbody>{grid.map((line, t) => <tr key={t}>
          <th>{t + 1}</th>
          {line.map(({ env, reset }) => {
            const delta = changed(t, env), error = mismatch(t, env);
            const affected = different(delta), wrong = different(error);
            return <td key={env}>
              <button aria-pressed={cursor.t === t && cursor.env === env} data-reset={!!reset}
                data-affected={affected} data-error={wrong} onClick={() => choose({ t, env })}
                aria-label={"查看第 " + (t + 1) + " 行环境 " + env + (reset ? "，随后重置" : "") +
                  (affected ? "，奖励影响 " + signed(delta) : "") + (wrong ? "，故障偏差 " + signed(error) : "")}>
                {affected && <b>Δ {signed(delta)}</b>}
                {wrong && <strong>≠ {signed(error)}</strong>}
                {!affected && !wrong && "·"}
              </button>
            </td>;
          })}
        </tr>)}</tbody>
      </table>
    </div>
    <div className="kn-row"><b>Δ 奖励影响</b><strong>≠ 故障偏差</strong><span>· 无变化</span></div>
  </div>;
}
