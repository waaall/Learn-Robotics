// 单页实验。目录只定位，开关只控制实验内的提示和预测。
import { createContext, useContext, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import type { Lesson } from "../types";
import { ConceptNotes } from "./LessonTools";
import "./experiment-guide.css";

type GuideStep<Id extends string> = {
  id: Id; title: string; scope: string; effect: string; concepts: readonly number[]; exercise?: boolean;
};

const number = (i: number) => String(i + 1).padStart(2, "0");

const Guidance = createContext(true);

function Hint({ children }: { children: ReactNode }) {
  return useContext(Guidance) ? <div className="ppo-help"><b>操作引导</b>{children}</div> : null;
}

type Trial = { value: number; target: number; action: string; apply: (value: number) => void };

// 预测时记录目标值。滑块、实验按钮和题内的快捷操作都能触发同一次核对。
function Prediction({ prompt, options, correct, result, trial }: {
  prompt: string; options: string[]; correct: number; result: ReactNode; trial?: Trial;
}) {
  const [selection, choose] = useState<{ choice: number; target?: number }>();
  if (!useContext(Guidance)) return null;
  // 连续换样时，上一批的预测不能用于下一批。
  const answer = !trial || selection?.target === trial.value || selection?.target === trial.target ? selection : undefined;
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

// 默认使用课时的操作步骤。实验自行提供动态提示时，保留原有提示位置。
export function createGuide<Id extends string>(path: readonly GuideStep<Id>[], { stepHints = true } = {}) {
  const Course = createContext<Lesson | null>(null);

  function jump(prefix: string, id: Id) {
    const unit = document.getElementById(prefix + id);
    unit?.scrollIntoView?.({ block: "start" });
    unit?.focus({ preventScroll: true });
  }

  function Directory({ guided, toggle, counters }: { guided: boolean; toggle: () => void; counters: ReactNode }) {
    const prefix = useContext(Course)!.mode + "-";
    const [active, select] = useState<Id>(path[0].id);
    useEffect(() => {
      const units = path.map(step => document.getElementById(prefix + step.id)!);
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
    }, [prefix]);
    function go(id: Id) {
      select(id);
      jump(prefix, id);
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

  function Guide({ lesson, counters, children }: {
    lesson: Lesson; counters: ReactNode; children: ReactNode;
  }) {
    const [guided, setGuided] = useState(true);
    const content = useRef<HTMLDivElement>(null);
    const anchor = useRef<{ node: Element; top: number } | null>(null);
    // 上方多个实验的提示同时改变高度。以当前可见的实验内容为参照，抵消位置变化。
    function toggle() {
      const nodes = content.current!.querySelectorAll(".pp-brief, .pp-unit > .kn-row, .kn-analysis > :not(.ppo-help), .kn-panel");
      const line = parseFloat(window.getComputedStyle(content.current!.firstElementChild!).scrollMarginTop);
      for (const node of nodes) {
        const { top, bottom } = node.getBoundingClientRect();
        // 略过只露出底部几像素的上一行，优先保留当前读数的位置。
        if ((top >= line - 1 || bottom > line + 24) && top < window.innerHeight) {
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
      <div className="pp-workspace" data-mode={lesson.mode}>
        <Directory guided={guided} toggle={toggle} counters={counters} />
        <div className="pp-content" ref={content}>{children}</div>
      </div>
    </Guidance.Provider></Course.Provider>;
  }

  function Unit({ id, children }: { id: Id; children: ReactNode }) {
    const lesson = useContext(Course)!;
    const prefix = lesson.mode + "-";
    const index = path.findIndex(step => step.id === id);
    const step = path[index];
    const task = stepHints && lesson.steps[index]?.replace(/^\d+\s*/, "");
    const [reading, setReading] = useState(false);
    return <div className="pp-unit" id={prefix + id} tabIndex={-1} aria-label={step.title}>
      <div className="pp-brief">
        <div className="kn-row">
          <span><b>{step.scope}</b>{step.effect}</span>
          <button className="kn-link" aria-expanded={reading} onClick={() => setReading(!reading)}>
            {reading ? "收起原理 ↑" : "原理与推导 ↓"}
          </button>
        </div>
        {reading && <div className="pp-notes">
          <ConceptNotes indices={step.concepts} lesson={lesson} exercise={step.exercise} />
        </div>}
      </div>
      {task && <Hint>{task}</Hint>}
      {children}
    </div>;
  }

  function Jump({ to, children }: { to: Id; children: ReactNode }) {
    const prefix = useContext(Course)!.mode + "-";
    return <button className="kn-link" onClick={() => jump(prefix, to)}>{children}</button>;
  }

  return { Guide, Unit, Jump, Hint, Prediction };
}
