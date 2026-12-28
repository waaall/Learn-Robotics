// 多实验课共用引导、自由浏览和即时反馈。每节课在模块加载时绑定自己的实验编号。
import { createContext, useContext, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import type { Lesson } from "../types";
import { ConceptNotes, ModeSwitch } from "./LessonTools";
import "./experiment-guide.css";

type GuideStep<Id extends string> = {
  id: Id; title: string; scope: string; effect: string; concepts: readonly number[]; exercise?: boolean;
};

const number = (i: number) => String(i + 1).padStart(2, "0");

export function createGuide<Id extends string>(path: readonly GuideStep<Id>[]) {
  const ids = path.map(step => step.id);

  type View = {
    lesson: Lesson; active: Id; guided: boolean; visited: readonly Id[];
    open: (id: Id, guided?: boolean) => void;
  };
  const ViewContext = createContext<View | null>(null);

  function useView() {
    const value = useContext(ViewContext);
    if (!value) throw new Error("实验必须位于对应的学习路径内");
    return value;
  }

  // 自由实验显示所有模块；引导学习按需首次挂载，离开步骤后保留该实验的局部状态。
  function Guide({ lesson, counters, children }: {
    lesson: Lesson; counters: ReactNode; children: ReactNode;
  }) {
    const [page, setPage] = useState<{ active: Id; guided: boolean; visited: readonly Id[] }>({
      active: ids[0], guided: true, visited: [ids[0]],
    });
    const { guided, active } = page;
    const index = ids.indexOf(active);
    const top = useRef<HTMLDivElement>(null);
    const content = useRef<HTMLDivElement>(null);
    const prefix = lesson.mode + "-";
    const move = useRef(false);
    function open(id: Id, next = guided) {
      move.current = true;
      setPage(old => ({
        guided: next, active: id,
        visited: !next ? ids : old.visited.includes(id) ? old.visited : [...old.visited, id],
      }));
    }
    // 等目标实验可见后再定位。初次进课保留标题，切换步骤不改变课时链接。
    useLayoutEffect(() => {
      if (!move.current) return;
      move.current = false;
      const target = guided || active === ids[0] ? top.current : document.getElementById(prefix + active);
      target?.scrollIntoView?.({ block: "start" });
    }, [page, prefix]);

    // 自由滚动时目录跟随正在查看的实验。仅同步选中项，不触发新的定位或实验计算。
    useEffect(() => {
      if (guided || typeof IntersectionObserver === "undefined") return;
      const track = () => {
        const units = content.current?.querySelectorAll<HTMLElement>(".pp-unit");
        if (!units?.length) return;
        const line = parseFloat(getComputedStyle(units[0]).scrollMarginTop) + 12;
        const height = Math.max(0, window.innerHeight - line - 1);
        const observer = new IntersectionObserver(entries => {
          const unit = entries.find(entry => entry.isIntersecting);
          if (!unit) return;
          const id = unit.target.id.slice(prefix.length) as Id;
          setPage(old => old.guided || old.active === id ? old : { ...old, active: id });
        }, { rootMargin: `-${line}px 0px -${height}px 0px` });
        units.forEach(unit => observer.observe(unit));
        return observer;
      };
      let observer = track();
      const resize = () => { observer?.disconnect(); observer = track(); };
      window.addEventListener("resize", resize);
      return () => { observer?.disconnect(); window.removeEventListener("resize", resize); };
    }, [guided, prefix]);

    return <ViewContext.Provider value={{ ...page, lesson, open }}>
      <div className="q-toolbar pp-toolbar" ref={top}>
        <div className="kn-row">
          <ModeSwitch guided={guided} change={next => { if (next !== guided) open(active, next); }} />
          {counters}
        </div>
      </div>
      <div className="pp-workspace" data-free={!guided}>
        <nav className="pp-rail" aria-label={guided ? "引导步骤" : "实验导航"}>
          <div className="kn-row"><b>{guided ? "学习路径" : "自由实验"}</b>
            <span>{guided ? number(index) + " / " + ids.length : "全部 " + ids.length + " 项"}</span>
          </div>
          <div className="pp-menu">{path.map((step, i) =>
            <button key={step.id} aria-current={step.id === active ? guided ? "step" : "location" : undefined}
              onClick={() => open(step.id)}><span>{number(i)}</span>{step.title}</button>)}
          </div>
          <select aria-label="选择实验" value={active} onChange={e => open(e.target.value as Id)}>
            {path.map((step, i) => <option key={step.id} value={step.id}>{number(i)}　{step.title}</option>)}
          </select>
          <button className="kn-link" onClick={() => top.current?.scrollIntoView?.()}>返回模式选择 ↑</button>
        </nav>
        <div className="pp-content" ref={content}>
          {children}
          {guided && <div className="kn-row q-bottom">
            {index > 0 && <button className="button" onClick={() => open(ids[index - 1])}>← 上一步：{path[index - 1].title}</button>}
            {index < path.length - 1 ?
              <button className="button primary" onClick={() => open(ids[index + 1])}>下一步：{path[index + 1].title} →</button> :
              <button className="button primary" onClick={() => open(active, false)}>进入自由实验 →</button>}
          </div>}
        </div>
      </div>
    </ViewContext.Provider>;
  }

  function Unit({ id, children }: { id: Id; children: ReactNode }) {
    const { active, guided, visited, lesson, open } = useView();
    const notes = useRef<HTMLDivElement>(null);
    if (!visited.includes(id)) return null;
    const index = ids.indexOf(id);
    const step = path[index];
    const task = lesson.steps[index]?.replace(/^\d+\s*/, "");
    const relevant = step.concepts.filter(i => lesson.concepts[i]);
    function read() {
      const first = notes.current?.querySelector("details");
      if (first) first.open = true;
      notes.current?.scrollIntoView?.({ block: "start" });
    }
    return <div id={lesson.mode + "-" + id} className="pp-unit" hidden={guided && id !== active}>
      <div className="pp-brief">
        <div className="kn-row">
          <span><b>{step.scope}</b>{step.effect}</span>
          {guided ? relevant.length > 0 && <button className="kn-link" onClick={read}>查看原理与推导 ↓</button> :
            <button className="kn-link" onClick={() => open(id, true)}>从此处引导 →</button>}
        </div>
        {guided && task && <p>{task}</p>}
      </div>
      {children}
      {guided && active === id && relevant.length > 0 && <div className="pp-notes" ref={notes}>
        <ConceptNotes lesson={lesson} indices={relevant} exercise={step.exercise} />
        <button className="kn-link" onClick={() => open(id)}>返回当前实验 ↑</button>
      </div>}
    </div>;
  }

  function Jump({ to, children }: { to: Id; children: ReactNode }) {
    const { open } = useView();
    return <button className="kn-link" onClick={() => open(to)}>{children}</button>;
  }

  // 先作判断再对照读数。答案仅属于当前题目，不调用采样或优化函数。
  function Prediction({ prompt, options, correct, result }: {
    prompt: string; options: string[]; correct: number; result: ReactNode;
  }) {
    const { guided } = useView();
    const [choice, setChoice] = useState<number>();
    if (!guided) return null;
    return <div className="pp-prediction">
      <div className="q-choices">
        <b>{prompt}</b>
        {options.map((text, i) => <button key={text} className="button" aria-pressed={choice === i}
          onClick={() => setChoice(i)}>{text}</button>)}
      </div>
      {choice !== undefined && <p role="status"><b>{choice === correct ? "判断正确。" : "再核对一次。"}</b>{result}</p>}
    </div>;
  }

  return { Guide, Unit, Jump, Prediction };
}
