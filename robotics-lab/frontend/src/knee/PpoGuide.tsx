// 单页实验。目录只定位，开关只控制实验内的提示和预测。
import { createContext, useContext, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import type { Lesson } from "../types";
import { ConceptNotes } from "./LessonTools";
import "./experiment-guide.css";

// 原理索引沿用课时数据的排列。操作提示、公式和 Python 算例均从同一课时读取。
const path = [
  { id: "sample", title: "动作密度", scope: "记录回看", effect: "查看预先复算的更新记录，不执行新训练。", concepts: [0, 1] },
  { id: "importance", title: "重要性采样", scope: "独立抽样", effect: "只对三个离散动作抽样，不使用膝关节训练数据。", concepts: [2, 3, 4] },
  { id: "ratio", title: "连续密度比", scope: "分布试算", effect: "读取实验 01 的动作，调整分布不会改动检查点。", concepts: [5, 6, 7, 8, 9] },
  { id: "first", title: "首次更新", scope: "独立复算", effect: "沿用实验 01 的批次，从该批起点分别复算一次更新。", concepts: [10, 11] },
  { id: "clip", title: "裁剪规则", scope: "单项试算", effect: "仅在点击代入时复制实验 01 的优势与比值。这里的 ε 不传给训练。", concepts: [12, 13, 14, 15, 16] },
  { id: "gradient", title: "梯度分叉", scope: "独立复算", effect: "四条分支从同一检查点出发，均不写回原记录。", concepts: [17, 18, 19, 20] },
  { id: "kl", title: "KL 散度", scope: "分布试算", effect: "读取实验 01 的观测，在本实验中改变分布和抽样数。", concepts: [21, 22, 23, 24, 25] },
  { id: "fixed", title: "固定批次", scope: "固定批次更新", effect: "复用一批旧动作，只更新 Actor。回看历史不会回退优化器。", concepts: [26] },
  { id: "train", title: "重新采集", scope: "在线训练", effect: "五组各自采集并更新 Actor 和 Critic，不继承实验 08 的参数。", concepts: [27] },
  { id: "replay", title: "闭环评估", scope: "冻结回放", effect: "读取实验 09 的检查点。扰动、采样和回放都不会增加训练轮数。", concepts: [28], exercise: true },
] as const;

type Id = typeof path[number]["id"];
const number = (i: number) => String(i + 1).padStart(2, "0");
const Guidance = createContext(true);
const Course = createContext<Lesson | null>(null);

function jump(id: Id) {
  const unit = document.getElementById("ppo-" + id);
  unit?.scrollIntoView?.({ block: "start" });
  unit?.focus({ preventScroll: true });
}

function Directory({ guided, toggle, counters }: { guided: boolean; toggle: () => void; counters: ReactNode }) {
  const [active, select] = useState<Id>(path[0].id);
  useEffect(() => {
    const units = path.map(step => document.getElementById("ppo-" + step.id)!);
    let frame = 0;
    function sync() {
      frame = 0;
      const line = parseFloat(getComputedStyle(units[0]).scrollMarginTop) + 12;
      const next = units.findIndex(unit => unit.getBoundingClientRect().top > line);
      select(path[next < 0 ? path.length - 1 : Math.max(0, next - 1)].id);
    }
    function schedule() {
      if (!frame) frame = window.requestAnimationFrame(sync);
    }
    if (!window.requestAnimationFrame) return;
    const resize = new ResizeObserver(schedule);
    units.forEach(unit => resize.observe(unit));
    window.addEventListener("scroll", schedule);
    window.addEventListener("resize", schedule);
    schedule();
    return () => {
      resize.disconnect();
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
      window.cancelAnimationFrame(frame);
    };
  }, []);
  function go(id: Id) {
    select(id);
    jump(id);
  }
  return <nav className="pp-rail" aria-label="实验导航">
    <button className="ppo-switch" role="switch" aria-checked={guided} onClick={toggle}>
      实验引导<span aria-hidden="true" />
    </button>
    <div className="pp-menu">{path.map((step,i) =>
      <button key={step.id} aria-current={active === step.id ? "location" : undefined} onClick={() => go(step.id)}>
        <span>{number(i)}</span>{step.title}
      </button>)}
    </div>
    <select aria-label="选择实验" value={active} onChange={e => go(e.target.value as Id)}>
      {path.map((step,i) => <option key={step.id} value={step.id}>{number(i)}　{step.title}</option>)}
    </select>
    {counters}
  </nav>;
}

export function PpoGuide({ lesson, counters, children }: {
  lesson: Lesson; counters: ReactNode; children: ReactNode;
}) {
  const [guided, setGuided] = useState(true);
  const content = useRef<HTMLDivElement>(null);
  const anchor = useRef<{ node: Element; top: number } | null>(null);
  // 上方多个实验的提示同时改变高度。以当前可见的实验内容为参照，抵消位置变化。
  function toggle() {
    const nodes = content.current!.querySelectorAll(".pp-brief, .kn-analysis > :not(.ppo-help), .kn-panel, .pp-notes");
    const line = parseFloat(window.getComputedStyle(content.current!.firstElementChild!).scrollMarginTop);
    for (const node of nodes) {
      const { top, bottom } = node.getBoundingClientRect();
      if (bottom > line && top < window.innerHeight) {
        anchor.current = { node, top };
        break;
      }
    }
    setGuided(value => !value);
  }
  useLayoutEffect(() => {
    if (!anchor.current) return;
    const { node, top } = anchor.current;
    anchor.current = null;
    window.scrollBy(0, node.getBoundingClientRect().top - top);
  }, [guided]);
  return <Course.Provider value={lesson}><Guidance.Provider value={guided}>
    <div className="pp-workspace ppo-page pp-toolbar">
      <Directory guided={guided} toggle={toggle} counters={counters} />
      <div className="pp-content" ref={content}>{children}</div>
    </div>
  </Guidance.Provider></Course.Provider>;
}

export function PpoUnit({ id, children }: { id: Id; children: ReactNode }) {
  const lesson = useContext(Course)!;
  const index = path.findIndex(step => step.id === id);
  const step = path[index];
  const [reading, setReading] = useState(false);
  return <div className="pp-unit" id={"ppo-" + id} tabIndex={-1} aria-label={step.title}>
    <div className="pp-brief">
      <div className="kn-row">
        <span><b>{step.scope}</b>{step.effect}</span>
        <button className="kn-link" aria-expanded={reading} onClick={() => setReading(!reading)}>
          {reading ? "收起原理 ↑" : "原理与推导 ↓"}
        </button>
      </div>
      {reading && <div className="pp-notes">
        <ConceptNotes indices={step.concepts} lesson={lesson} exercise={"exercise" in step} />
      </div>}
    </div>
    {children}
  </div>;
}

export function Jump({ to, children }: { to: Id; children: ReactNode }) {
  return <button className="kn-link" onClick={() => jump(to)}>{children}</button>;
}

export function Hint({ children }: { children: ReactNode }) {
  return useContext(Guidance) ? <div className="ppo-help"><b>操作引导</b>{children}</div> : null;
}

type Trial = { value: number; target: number; action: string; apply: (value: number) => void };

// 预测时记录目标值。滑块、实验按钮和题内的快捷操作都能触发同一次核对。
export function Prediction({ prompt, options, correct, result, trial }: {
  prompt: string; options: string[]; correct: number; result: ReactNode; trial?: Trial;
}) {
  const [answer, choose] = useState<{ choice: number; target?: number }>();
  if (!useContext(Guidance)) return null;
  return <div className="ppo-help pp-prediction">
    {trial && answer && trial.value === answer.target ? <div className="ppo-verdict" role="status">
      <b>{answer.choice === correct ? "预测正确" : "与预测不符"}</b>
      <span>{result}</span>
      <button className="kn-link" onClick={() => choose(undefined)}>重新预测</button>
    </div> : <>
      <div className="q-choices"><b>{prompt}</b>
        {options.map((option,i) => <button className="button" key={option} aria-pressed={answer?.choice === i}
          onClick={() => choose({ choice: i, target: trial?.target })}>{option}</button>)}
        {trial && answer && <button className="button primary" onClick={() => trial.apply(trial.target)}>{trial.action}</button>}
      </div>
      {answer && !trial && <p role="status"><b>{answer.choice === correct ? "判断正确。" : "与预测不符。"}</b>{result}</p>}
    </>}
  </div>;
}
