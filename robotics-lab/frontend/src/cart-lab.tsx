// 第一单元实验台：同一条轨迹同时驱动轨道、公式代入与逐步记录。
import { useState } from "react";
import katex from "katex";
import type { Lesson } from "./types";
import {
  actions,
  coastPolicy,
  discount,
  distribution,
  fastPolicy,
  label,
  origin,
  rollout,
  step,
  track,
  type Action,
  type State,
  type Transition,
} from "./cart-model";
import "./cart-lab.css";

const fmt = (v: number) => Number(v.toFixed(4)).toString();
export const actionNames = ["← 左推 −1", "滑行 0", "右推 +1 →"];
export function Equation({ tex }: { tex: string }) {
  return (
    <div
      className="formula"
      dangerouslySetInnerHTML={{
        __html: katex.renderToString(tex, { strict: false, displayMode: true }),
      }}
    />
  );
}

// 轨道只显示位置；关闭传感器时不从图标、表格或公式泄露速度。
export function Rail({ state }: { state: State }) {
  const pos = (i: number) => 36 + (i * 528) / track.goal;
  return (
    <svg
      className="cart-rail"
      viewBox="0 0 600 128"
      role="img"
      aria-label={"小车位置 " + state.x + "，目标 " + track.goal}
    >
      <path d="M36 81H564" stroke="#7694a5" strokeWidth="3" />
      {Array.from({ length: track.goal + 1 }, (_, i) => (
        <g key={i} transform={"translate(" + pos(i) + " 81)"}>
          <path d="M0 0v9" stroke="#7694a5" strokeWidth="2" />
          <text
            y="30"
            textAnchor="middle"
            fontSize="16"
            fill={i === state.x ? "#126b61" : "#476079"}
          >
            {i}
          </text>
        </g>
      ))}
      <path d={"M36 81H" + pos(state.x)} stroke="#138376" strokeWidth="4" />
      <path
        d="M564 78V10h25l-6 8 6 8h-25"
        fill="#df802e"
        stroke="#ad541d"
        strokeWidth="2"
      />
      <g transform={"translate(" + pos(state.x) + " 0)"}>
        <path d="M-25 68V52h9l6-15h20l8 15h7v16z" fill="#176f84" />
        <path d="M-10 51l4-10h12l6 10z" fill="#c9edf1" />
        {[-15, 15].map((x) => (
          <circle
            key={x}
            cx={x}
            cy="71"
            r="7"
            stroke="#223b52"
            strokeWidth="5"
            fill="white"
          />
        ))}
      </g>
    </svg>
  );
}

function Slider({
  name,
  value,
  onChange,
  max = 1,
  stepSize = 0.05,
}: {
  name: string;
  value: number;
  onChange: (v: number) => void;
  max?: number;
  stepSize?: number;
}) {
  return (
    <label className="cart-slider">
      {name} <b>{value.toFixed(2)}</b>
      <input
        type="range"
        min="0"
        max={max}
        step={stepSize}
        value={value}
        onChange={(e) => onChange(+e.target.value)}
      />
    </label>
  );
}

function Sampling({ state, p }: { state: State; p: number }) {
  const [a, setA] = useState<Action>(1);
  const [sample, setSample] = useState({
    n: 0,
    rows: distribution(state, a, p, 0),
  });
  function draw(n: number, action = a) {
    setA(action);
    setSample({ n, rows: distribution(state, action, p, n) });
  }
  return (
    <div className="cart-sampling">
      <strong>固定起点 {label(state)} · 不改变下方轨迹</strong>
      <div className="cart-tools">
        <select
          aria-label="采样指令"
          value={a}
          onChange={(e) => draw(0, +e.target.value as Action)}
        >
          {actions.map((v) => (
            <option key={v} value={v}>
              {actionNames[v + 1]}
            </option>
          ))}
        </select>
        {[20, 1000].map((n) => (
          <button key={n} className="button" onClick={() => draw(n)}>
            采样 {n} 次
          </button>
        ))}
      </div>
      {sample.rows.map(([key, { prob, count }]) => (
        <div key={key}>
          到 {key} · 理论 {fmt(prob * 100)}% ·{" "}
          {sample.n
            ? "频率 " +
              count +
              " / " +
              sample.n +
              " = " +
              fmt((100 * count) / sample.n) +
              "%"
            : "等待采样"}
          <div className="cart-meter">
            <span
              style={{ width: (sample.n ? (100 * count) / sample.n : 0) + "%" }}
            />
            <i style={{ left: 100 * prob + "%" }} />
          </div>
        </div>
      ))}
      <small>橙线标出理论值，绿色条为本次频率。每次重新独立抽样。</small>
    </div>
  );
}

export function Records({
  rows,
  sensor = true,
  gamma = 1,
  compare = false,
}: {
  rows: Transition[];
  sensor?: boolean;
  gamma?: number;
  compare?: boolean;
}) {
  const data = discount(rows, gamma);
  return (
    <div className="cart-records">
      <div className="cart-tools">
        <strong>轨迹记录 · {rows.length} 步</strong>
        <span>
          {compare ? "折扣回报" : "累计奖励"} {fmt(data.at(-1)?.sum ?? 0)}
        </span>
        {rows.length > 0 && (
          <a
            download="cart-trajectory.json"
            href={
              "data:application/json;charset=utf-8," +
              encodeURIComponent(
                JSON.stringify(
                  { gamma, trajectory: data },
                  (key, value) => (!sensor && key === "v" ? undefined : value),
                  2,
                ),
              )
            }
          >
            下载记录
          </a>
        )}
      </div>
      <div className="cart-scroll">
        <table>
          <thead>
            <tr>
              <th>t</th>
              <th>{sensor ? "状态 (x, v)" : "观测 x"}</th>
              <th>指令 → 执行</th>
              <th>{sensor ? "下一状态" : "下一观测"}</th>
              <th>奖励</th>
              {compare && (
                <>
                  <th>γᵗ</th>
                  <th>贡献</th>
                </>
              )}
              <th>累计</th>
              <th>结果</th>
            </tr>
          </thead>
          <tbody>
            {data.map((r, t) => (
              <tr key={t}>
                <td>{t}</td>
                <td>{label(r.state, sensor)}</td>
                <td>
                  {r.action} → {r.applied}
                </td>
                <td>{label(r.next, sensor)}</td>
                <td>{fmt(r.reward)}</td>
                {compare && (
                  <>
                    <td>{fmt(r.weight)}</td>
                    <td>{fmt(r.contribution)}</td>
                  </>
                )}
                <td>{fmt(r.sum)}</td>
                <td>{r.end || "继续"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!rows.length && <p>选择一个动作，在这里核对第一步的计算。</p>}
    </div>
  );
}

function Returns() {
  const [gamma, setGamma] = useState(1),
    [cost, setCost] = useState(track.cost),
    [choice, choose] = useState(0);
  // 两种策略都实际推进到结束，改变奖励参数时基于相同动力学重算。
  const routes = [fastPolicy, coastPolicy].map((policy) =>
    rollout(policy, cost),
  );
  const totals = routes.map((rows) => discount(rows, gamma).at(-1)!.sum);
  const rows = routes[choice],
    last = rows.at(-1)!;
  const delta = totals[0] - totals[1];
  return (
    <>
      <div className="cart-grid">
        <div>
          <Slider name="折扣 γ" value={gamma} onChange={setGamma} />
          <Slider
            name="步成本 c"
            value={cost}
            max={2}
            stepSize={0.01}
            onChange={setCost}
          />
          <p>
            快行推到限速，省力只推一次。两者随后滑行到终点。选择一条轨迹查看逐项求和。
          </p>
        </div>
        <div>
          {routes.map((route, i) => (
            <button
              className="button cart-route"
              aria-pressed={i === choice}
              key={i}
              onClick={() => choose(i)}
            >
              <b>
                {i ? "省力" : "快行"} · {route.length} 步
              </b>
              <span>G₀ = {fmt(totals[i])}</span>
            </button>
          ))}
          <strong aria-live="polite">
            {Math.abs(delta) < 1e-10
              ? "两者等价"
              : (delta > 0 ? "快行" : "省力") + "多得 " + fmt(Math.abs(delta))}
          </strong>
        </div>
      </div>
      <Equation
        tex={String.raw`G_0=\sum_{t=0}^{${rows.length - 1}}${gamma}^{t}r_{t+1}\approx ${fmt(totals[choice])}`}
      />
      <p>
        最后一步贡献：{gamma}
        <sup>{rows.length - 1}</sup> × {fmt(last.reward)} ≈{" "}
        {fmt(gamma ** (rows.length - 1) * last.reward)}。第一步权重恒为
        1。表中保留至多四位小数。
      </p>
      <Records rows={rows} gamma={gamma} compare />
    </>
  );
}

function Drive({ mode }: { mode: string }) {
  const obs = mode === "observation",
    mdp = mode === "mdp";
  const [sensor, setSensor] = useState(!obs),
    [p, setP] = useState(0.25),
    [variant, setVariant] = useState(1);
  const [rows, setRows] = useState<Transition[]>([]);
  const last = rows.at(-1),
    state = last?.next ?? (obs ? { x: track.goal / 2, v: variant } : origin);
  function move(a: Action) {
    if (!last?.end)
      setRows([...rows, step(state, a, rows.length, track.cost, mdp ? p : 0)]);
  }
  return (
    <>
      <div className="cart-grid">
        <div>
          <div className="cart-tools">
            <strong>
              第 {rows.length} / {track.limit} 步
            </strong>
            <span aria-live="polite">
              {sensor ? "状态 (x, v)" : "观测 x"} = {label(state, sensor)} ·{" "}
              {last?.end || "等待动作"}
            </span>
          </div>
          <Rail state={state} />
          <div className="cart-tools">
            {actions.map((a) => (
              <button
                className="button"
                key={a}
                disabled={!!last?.end}
                onClick={() => move(a)}
              >
                {actionNames[a + 1]}
              </button>
            ))}
          </div>
          <div className="cart-tools">
            <button className="button" onClick={() => setRows([])}>
              重新开始
            </button>
          </div>
        </div>
        <div>
          {obs && (
            <>
              <label>
                <input
                  type="checkbox"
                  checked={sensor}
                  onChange={(e) => setSensor(e.target.checked)}
                />{" "}
                显示速度传感器
              </label>
              <div className="cart-tools">
                {[1, -1].map((v) => (
                  <button
                    className="button"
                    key={v}
                    aria-pressed={variant === v}
                    onClick={() => {
                      setVariant(v);
                      setRows([]);
                    }}
                  >
                    从 {v === 1 ? "A" : "B"} 出发
                  </button>
                ))}
              </div>
              <p>
                两个初态都在轨道中点。切换初态会清空轨迹，切换传感器只改变可见信息。试着用一次推力让车停在原地。
              </p>
            </>
          )}
          {mdp && (
            <>
              <Slider
                name="推力失效率 p · 调整后重新开始"
                value={p}
                onChange={(v) => {
                  setP(v);
                  setRows([]);
                }}
              />
              {!last?.end && (
                <Sampling key={p + ":" + rows.length} state={state} p={p} />
              )}
            </>
          )}
          <p>
            每步扣 {track.cost}，实际施力另扣 {track.effort}。到达 {track.goal}{" "}
            加 {track.bonus}；未到达则在第 {track.limit} 步截断。
          </p>
        </div>
      </div>
      {last ? (
        <>
          <Equation
            tex={String.raw`${label(last.state, sensor)}\xrightarrow{a=${last.action},\;u=${last.applied}}${label(last.next, sensor)}\qquad r_{${rows.length}}=${last.end === "到达终点" ? track.bonus : 0}-${track.cost}-${track.effort}\cdot|${last.applied}|=${last.reward}`}
          />
          {obs && (
            <Equation
              tex={String.raw`\Delta x=${last.next.x}-${last.state.x}=${last.next.x - last.state.x}${sensor ? ",\\quad v_{t+1}=" + last.next.v : ""}`}
            />
          )}
          <p aria-live="polite">
            {last.action !== last.applied ? "指令失效，实际推力 u 为零。 " : ""}
            {last.end === "时间截断"
              ? "达到记录上限，任务仍可继续。"
              : last.end
                ? "已收到终点奖励，本轮结束。"
                : sensor
                  ? "本步位移 " +
                    (last.next.x - last.state.x) +
                    "，更新后速度 " +
                    last.next.v +
                    "。"
                  : "本步位移 " +
                    (last.next.x - last.state.x) +
                    "。打开传感器可核对速度。"}
          </p>
        </>
      ) : (
        <Equation
          tex={String.raw`o_t\xrightarrow{\text{指令 } a_t}\text{实际推力 } u_t\longrightarrow(o_{t+1},r_{t+1})`}
        />
      )}
      <Records rows={rows} sensor={sensor} />
    </>
  );
}

export function CartLab({ lesson }: { lesson: Lesson }) {
  return (
    <section className="panel cart-lab" aria-label="交互实验">
      <h3>{lesson.question}</h3>
      <p>{lesson.steps[0]}</p>
      {lesson.mode === "return" ? <Returns /> : <Drive mode={lesson.mode} />}
    </section>
  );
}
