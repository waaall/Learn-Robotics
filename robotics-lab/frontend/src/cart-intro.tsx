// 第一课按问题组织教学：先体验交互，再解释评分、比较规则、实际更新策略。
import { useMemo, useState, type ReactNode } from "react";
import type { Lesson } from "./types";
import {
  actions,
  coastPolicy,
  label,
  origin,
  rollout,
  step,
  track,
  type Action,
  type Transition,
} from "./cart-model";
import { actionNames, Equation, Rail, Records } from "./cart-lab";
import {
  evaluate,
  exploration,
  scores,
  start,
  total,
  train,
} from "./cart-learning";
import "./cart-intro.css";
import { ValueReplay } from "./cart-replay";

function Stage({
  lesson,
  index,
  lead,
  children,
}: {
  lesson: Lesson;
  index: number;
  lead?: ReactNode;
  children: ReactNode;
}) {
  const concept = lesson.concepts[index];
  return (
    <section className="intro-stage" aria-label={concept.title}>
      <h3>
        <span>0{index + 1}</span> {concept.title}
      </h3>
      {lead}
      <p>{concept.text}</p>
      <Equation tex={concept.formula} />
      {children}
      <aside>
        <b>观察与思考　</b>
        {lesson.steps[index]}
      </aside>
    </section>
  );
}

// 用同一套考核制度区分设计目标、计分规则与实际所得。
function RewardAnalogy() {
  return (
    <>
      <h4>如果你是快递公司的老板，会怎么发奖金？</h4>
      <p>
        你希望所有包裹都按时送达，却只规定每送一件奖 5 元。如果快递员能自己挑单，
        他可能优先送附近的包裹。一天送出的件数多了，奖金也高了，远处的包裹却可能一直没人送。
      </p>
      <p>
        在这个比喻里，快递员对应智能体，挑哪一单是动作，挑单的方法是策略。
        老板定的奖惩制度对应<b>奖励函数</b>，送完一件拿到的 5 元是<b>即时奖励</b>，
        一天下来累计的奖金是<b>回报</b>。
      </p>
      <p>
        利用计分规则拿到高分，却偏离设计目标，这种现象叫<b>奖励投机（Reward Hacking）</b>。
        智能体无需有意“钻空子”。如果考核只看件数，增加训练次数也不会让规则自动考虑偏远订单是否超时。
      </p>
      <h4>换成小车：如果只惩罚用力，会发生什么？</h4>
      <p>
        从静止开始，原地不动就能避免全部推力成本。为让小车愿意出发，我们给到达终点设置奖金；
        为了区分早到和晚到，还要让每一步都有时间成本。下面把这套奖惩制度写成公式。
      </p>
    </>
  );
}

function Commands({
  run,
  disabled = false,
}: {
  run: (action: Action) => void;
  disabled?: boolean;
}) {
  return (
    <div className="cart-tools">
      {actions.map((a, i) => (
        <button
          className="button"
          key={a}
          disabled={disabled}
          onClick={() => run(a)}
        >
          {actionNames[i]}
        </button>
      ))}
    </div>
  );
}

function Manual({
  rows,
  setRows,
}: {
  rows: Transition[];
  setRows: (rows: Transition[]) => void;
}) {
  const last = rows.at(-1),
    state = last?.next ?? origin;
  return (
    <>
      <p>
        任务：从 0 出发，在 {track.limit} 步内到达 {track.goal}
        ，尽量少花时间、少用推力。每次先把指令加到速度上，再按新速度移动。速度限制在
        ±{track.speed}，撞到左端会停下，到右端就结束。
      </p>
      <div className="intro-work">
        <strong aria-live="polite">
          位置 x = {state.x}　速度 v = {state.v}　·　第 {rows.length} /{" "}
          {track.limit} 步　{last?.end}
        </strong>
        <Rail state={state} />
        <Commands
          disabled={!!last?.end}
          run={(a) => setRows([...rows, step(state, a, rows.length)])}
        />
        <button className="button" onClick={() => setRows([])}>
          重新开始
        </button>
        {last ? (
          <>
            <Equation
              tex={String.raw`s_{${rows.length - 1}}=${label(last.state)}\xrightarrow{a=${last.action}}s_{${rows.length}}=${label(state)}`}
            />
            <p>
              你选了{actionNames[last.action + 1]}。环境把位置从 {last.state.x}{" "}
              更新到 {state.x}，并给出 {last.reward}{" "}
              分。下一段可以逐项检查这个分数。
            </p>
          </>
        ) : (
          <p>试一试：先点「右推」，再点「滑行」。观察速度和位置分别怎么变。</p>
        )}
      </div>
      <details>
        <summary>查看并下载驾驶记录 · 累计奖励 {total(rows)}</summary>
        <Records rows={rows} />
      </details>
    </>
  );
}

function Reward({ rows }: { rows: Transition[] }) {
  // 优先代入刚才的驾驶记录，未驾驶时提供一条可复算的示例。
  const demo = rows.length ? rows : rollout(coastPolicy, track.cost);
  const [trial, setTrial] = useState<{ index: number; action: Action } | null>(
    null,
  );
  const selected = trial?.index ?? (rows.length ? rows.length - 1 : 0);
  const r = trial
    ? step(demo[selected].state, trial.action, selected)
    : demo[selected];
  const bonus = r.next.x === track.goal ? track.bonus : 0;
  return (
    <>
      <p>
        B 表示到达奖金（{track.bonus} 或 0），c 是每步成本 {track.cost}，e
        是每次推力成本 {track.effort}
        。动作取绝对值，因为向左和向右都要消耗推力，滑行时这一项为零。
      </p>
      <div className="intro-work">
        <strong>
          {rows.length ? "复算你的驾驶记录" : "示例：右推一次后滑行"} ·
          换动作试算，不改变轨迹
        </strong>
        <label className="cart-tools">
          起点
          <select
            aria-label="计分起点"
            value={selected}
            onChange={(e) =>
              setTrial({
                index: +e.target.value,
                action: demo[+e.target.value].action,
              })
            }
          >
            {demo.map((row, i) => (
              <option key={i} value={i}>
                第 {i + 1} 步前 {label(row.state)}
              </option>
            ))}
          </select>
        </label>
        <Commands run={(a) => setTrial({ index: selected, action: a })} />
        <Equation
          tex={String.raw`r_{${selected + 1}}=${bonus}-${track.cost}-${track.effort}\times|${r.action}|=${r.reward}`}
        />
        <p aria-live="polite">
          {label(r.state)} → {label(r.next)}　
          {bonus ? "到达目标，获得奖金。" : "尚未到达，奖金为零。"}
          {r.applied === 0 ? "滑行不扣推力成本。" : "本次使用了一次推力。"}
        </p>
      </div>
    </>
  );
}

const rules = [
  { name: "始终滑行", policy: (): Action => 0 },
  { name: "持续右推", policy: (): Action => 1 },
  { name: "只推一次", policy: coastPolicy },
];

function Comparison() {
  const [routes, run] = useState<Transition[][]>([]);
  const [index, select] = useState(0);
  const rows = routes[index];
  const pushes = (r: Transition[]) => r.filter((t) => t.applied !== 0).length;
  return (
    <>
      <p>
        π
        读作“派”。给它一个状态，它就按规则给出动作。下面三条规则都从静止出发：全程滑行、每步右推，或只在起点右推一次。
      </p>
      <button
        className="button primary"
        onClick={() =>
          run(rules.map((rule) => rollout(rule.policy, track.cost)))
        }
      >
        运行三种策略
      </button>
      {rows && (
        <>
          <div className="cart-scroll">
            <table>
              <thead>
                <tr>
                  <th>选择轨迹</th>
                  <th>步数</th>
                  <th>推力次数</th>
                  <th>结束原因</th>
                  <th>回报 G₀</th>
                </tr>
              </thead>
              <tbody>
                {routes.map((r, i) => (
                  <tr key={i}>
                    <td>
                      <button
                        className="button"
                        aria-pressed={i === index}
                        onClick={() => select(i)}
                      >
                        {rules[i].name}
                      </button>
                    </td>
                    <td>{r.length}</td>
                    <td>{pushes(r)}</td>
                    <td>{r.at(-1)?.end}</td>
                    <td>{total(r)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Equation
            tex={String.raw`G_0=${rows.at(-1)?.next.x === track.goal ? track.bonus : 0}-${rows.length}\times${track.cost}-${pushes(rows)}\times${track.effort}=${total(rows)}`}
          />
          <p>
            第一次右推比滑行多扣 {track.effort} 分，却能让小车出发。持续右推提前{" "}
            {routes[2].length - routes[1].length} 步抵达，但多用了{" "}
            {pushes(routes[1]) - pushes(routes[2])}{" "}
            次推力。在这套计分规则下，三者中回报最高的是「
            {
              rules[routes.map(total).indexOf(Math.max(...routes.map(total)))]
                .name
            }
            」。
          </p>
          <details>
            <summary>逐步检查「{rules[index].name}」的轨迹</summary>
            <Records rows={rows} />
          </details>
        </>
      )}
    </>
  );
}

function Curve({ values }: { values: number[] }) {
  // 每个横向区间取平均以适应长训练；保留原始轮次供查询。
  const width = 500,
    height = 96;
  const stride = Math.ceil(values.length / width);
  const points = [];
  const low = Math.min(0, ...values),
    high = Math.max(1, ...values);
  const y = (v: number) => 8 + (height * (high - v)) / (high - low);
  for (let i = 0; i < values.length; i += stride) {
    const batch = values.slice(i, i + stride);
    const mean = batch.reduce((a, b) => a + b, 0) / batch.length;
    points.push([(i * width) / values.length, y(mean)]);
  }
  return (
    <>
      <svg viewBox="0 0 550 120" role="img" aria-label="训练回报随轮次变化">
        <text x="0" y="15">
          {high}
        </text>
        <text x="0" y="108">
          {low}
        </text>
        <g transform="translate(42 0)">
          <path
            d={"M0 " + y(0) + "H500"}
            stroke="#9cb2bd"
            strokeDasharray="4 3"
          />
          <polyline
            points={points.map((p) => p.join(",")).join(" ")}
            stroke="#126b61"
            fill="none"
            strokeWidth="2"
          />
          <circle
            cx={points.at(-1)?.[0]}
            cy={points.at(-1)?.[1]}
            r="3"
            fill="#126b61"
          />
        </g>
      </svg>
      <small>
        第 1 至 {values.length} 轮 · 每点 {stride}{" "}
        轮平均回报（末组按实际轮数），虚线为
        0。训练中仍会探索，所以曲线可能下降。
      </small>
    </>
  );
}

function Learning() {
  const [session, update] = useState(start);
  const before = useMemo(() => evaluate(start().q), []);
  const after = useMemo(() => evaluate(session.q), [session]);
  const [baseline, showBaseline] = useState(false);
  const [cursor, jump] = useState(0);
  const rows = (baseline ? before : after).rows;
  const state = cursor ? rows[cursor - 1].next : origin;
  const { first } = session;
  const values = scores(session.q, origin, 0);
  function resetReplay(initial: boolean) {
    jump(0);
    showBaseline(initial);
  }
  return (
    <>
      <p>
        上式是学习目标：找出一种策略 π*，让多次尝试的平均回报尽可能高。𝔼
        表示期望。先看第 0 轮，再训练几轮，检查程序实际改了什么。
      </p>
      <div className="intro-work">
        <strong aria-live="polite">
          已训练 {session.rounds} 轮 · 每轮最多 {track.limit} 步
        </strong>
        <div className="cart-tools">
          {[1, 100, 5000].map((n) => (
            <button
              key={n}
              className="button primary"
              disabled={session.rounds + n > 50000}
              onClick={() => {
                update(train(session, n));
                resetReplay(false);
              }}
            >
              训练 {n} 轮
            </button>
          ))}
          <button
            className="button"
            onClick={() => {
              update(start());
              resetReplay(false);
            }}
          >
            清空学习记录
          </button>
        </div>
        <b>起点的动作估计分 Q</b>
        <div className="cart-tools">
          {values.map((v, i) => (
            <span key={i}>
              {actionNames[i]}：<b>{v}</b>
            </span>
          ))}
        </div>
        <p>
          分数最高的动作：
          {actionNames
            .filter((_, i) => values[i] === Math.max(...values))
            .join("、")}
          。训练时有 {exploration * 100}%
          的机会从三个动作中随机选一个，避免只尝试眼前领先的动作。
        </p>
        {session.rounds > 0 && (
          <>
            <strong>最近一轮回报 {session.returns.at(-1)}</strong>
            <Curve values={session.returns} />
          </>
        )}
      </div>
      <h4>一条经验如何改变下一次选择？</h4>
      <p>
        每走一步，程序把刚选动作的估计分改成「这一步的奖励 +
        下一状态的最高估计分」。结束时，后面没有可计入的分数。反复经过这些状态，终点奖金就能逐步影响起点的选择。
      </p>
      <Equation tex={String.raw`Q(s,a)\leftarrow r+\max_{a'}Q(s',a')`} />
      <p>
        这是本例的简化 Q-learning 更新。箭头表示用右边的结果替换旧值；s′
        是下一状态，a′
        是下一步可选动作。这里把剩余步数也记入状态，优化限定步数内的回报，更新率和折扣均取
        1。
      </p>
      {first && (
        <div className="intro-work">
          <b>
            第 {session.rounds} 轮的第一步：{actionNames[first.action + 1]}
          </b>
          <p>
            这个动作的旧估计为 {first.old}。本步得 {first.reward}{" "}
            分，下一状态最高估计为 {first.future}，代入后得到：
          </p>
          <Equation
            tex={String.raw`Q(s_0,${first.action})\leftarrow ${first.reward}+(${first.future})=${first.reward + first.future}`}
          />
          <p>
            对照上方起点的三个分数。此步只改动选中的一项；即使这一步扣分，后续收益也能使估计为正。
          </p>
        </div>
      )}
      <h4>关掉随机探索，再测试 {before.n} 次</h4>
      <p>
        评估只选估计分最高的动作，并列仍随机。固定随机种子便于复查。到达率相同，耗时和推力成本仍可能不同。
      </p>
      <div className="cart-tools">
        {[before, after].map((e, i) => (
          <button
            key={i}
            className="button"
            aria-pressed={baseline === (i === 0)}
            onClick={() => resetReplay(i === 0)}
          >
            {i ? "当前策略" : "训练前"} · 到达 {e.wins}/{e.n} · 平均回报{" "}
            {e.mean.toFixed(2)}
          </button>
        ))}
      </div>
      <strong>
        {baseline ? "训练前" : "当前策略"} · 第一次测试回放 · 第 {cursor} /{" "}
        {rows.length} 步
      </strong>
      <Rail state={state} />
      <input
        className="intro-replay"
        type="range"
        aria-label="回放步数"
        min={0}
        max={rows.length}
        value={cursor}
        onChange={(e) => jump(+e.target.value)}
      />
      <p>
        位置 {state.x}，速度 {state.v}。
        {cursor < rows.length
          ? "下一动作：" + actionNames[rows[cursor].action + 1]
          : rows.at(-1)?.end}{" "}
        · 已得 {total(rows.slice(0, cursor))} 分。
      </p>
      <details>
        <summary>核对本次测试的完整轨迹</summary>
        <Records rows={rows} />
      </details>
    </>
  );
}

export function CartIntro({ lesson }: { lesson: Lesson }) {
  const [rows, setRows] = useState<Transition[]>([]);
  return (
    <article
      className="panel cart-lab cart-intro"
      id="lesson-theory"
      tabIndex={-1}
      aria-label="原理与交互实验"
    >
      <h3>{lesson.question}</h3>
      <p>
        让 Microduck
        走路，工程师可以先规划落脚点和关节轨迹，再用反馈控制保持平衡。也可以让程序在仿真中反复尝试，根据前进速度、平衡和能耗评价表现。与照着示范动作学习相比，强化学习可以从没有动作示范的情况开始。
      </p>
      <p>
        先把双足机器人换成一辆小车。两者都要反复回答三个问题：现在是什么情况？接下来做什么？这样做的长期效果如何？小车只需处理位置和速度，便于逐步核对每个决定。
      </p>
      <Stage lesson={lesson} index={0}>
        <Manual rows={rows} setRows={setRows} />
      </Stage>
      <Stage lesson={lesson} index={1} lead={<RewardAnalogy />}>
        <p>
          <b>奖励可以看结果，也可以看过程。</b>
          只在到达终点时给分，其他步都是零，叫稀疏奖励。若一直到不了终点，就很难从分数区分不同尝试。
          每一步都根据耗时、推力等给反馈，叫稠密奖励。本课把两者结合：终点奖金鼓励完成任务，过程成本用来区分同样能到达的走法。
        </p>
        <Reward key={rows.length} rows={rows} />
      </Stage>
      <Stage lesson={lesson} index={2}>
        <Comparison />
      </Stage>
      <Stage lesson={lesson} index={3}>
        <ValueReplay />
      </Stage>
      <Stage lesson={lesson} index={4}>
        <Learning />
      </Stage>
      <h3>回到 Microduck</h3>
      <p>
        小车根据位置和速度选推力；Microduck
        的行走策略根据机身姿态、关节运动和速度命令等观测输出关节目标增量，舵机再产生力矩。小车用表格存分数，后续机器人课程会用神经网络表示策略。两者都要通过整段运动的结果评价决策。
      </p>
      <p>
        <b>课后练习　</b>
        {lesson.exercise}
      </p>
      <details className="sources">
        <summary>原理来源与适用条件</summary>
        <p>
          小车运动和计分规则是本课设计的离散示例。固定种子的结果用于教学，不保证任意环境下都能得到最优策略。
        </p>
        {lesson.sources.map((s) => (
          <a key={s.url} href={s.url} target="_blank" rel="noreferrer">
            {s.title} ↗
          </a>
        ))}
      </details>
    </article>
  );
}
