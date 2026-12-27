// 第 12 课的学习路径。步骤与原讲义的实验编号一一对应，切换视图不创建第二套实验。
import { createContext, useContext, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import type { Lesson } from "../types";
import { ConceptNotes, ModeSwitch } from "./LessonTools";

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
  { id: "replay", title: "闭环评估", scope: "冻结回放", effect: "读取实验 09 的检查点。扰动、采样和回放都不会增加训练轮数。", concepts: [28] },
] as const;
type Step = typeof path[number];
type Id = Step["id"];
const number = (i: number) => String(i + 1).padStart(2, "0");
const ids = path.map(step => step.id);

type View = {
  lesson: Lesson; active: Id; guided: boolean; visited: readonly Id[];
  open: (id: Id, guided?: boolean) => void;
};
const ViewContext = createContext<View | null>(null);

function useView() {
  const value = useContext(ViewContext);
  if (!value) throw new Error("PPO 实验必须位于第 12 课内");
  return value;
}

// 自由实验显示所有模块；引导学习按需首次挂载，离开步骤后保留该实验的局部状态。
export function PpoGuide({ lesson, counters, children }: {
  lesson: Lesson; counters: ReactNode; children: ReactNode;
}) {
  const [page, setPage] = useState<{ active: Id; guided: boolean; visited: readonly Id[] }>({
    active: ids[0], guided: true, visited: [ids[0]],
  });
  const { guided, active } = page;
  const index = ids.indexOf(active);
  const top = useRef<HTMLDivElement>(null);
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
    const target = guided || active === ids[0] ? top.current : document.getElementById("ppo-" + active);
    target?.scrollIntoView?.({ block: "start" });
  }, [page]);

  // 自由滚动时目录跟随正在查看的实验。仅同步选中项，不触发新的定位或实验计算。
  useEffect(() => {
    if (guided || typeof IntersectionObserver === "undefined") return;
    const track = () => {
      const units = document.querySelectorAll<HTMLElement>(".pp-unit");
      if (!units.length) return;
      const line = parseFloat(getComputedStyle(units[0]).scrollMarginTop) + 12;
      const height = Math.max(0, window.innerHeight - line - 1);
      const observer = new IntersectionObserver(entries => {
        const unit = entries.find(entry => entry.isIntersecting);
        if (!unit) return;
        const id = unit.target.id.slice("ppo-".length) as Id;
        setPage(old => old.guided || old.active === id ? old : { ...old, active: id });
      }, { rootMargin: `-${line}px 0px -${height}px 0px` });
      units.forEach(unit => observer.observe(unit));
      return observer;
    };
    let observer = track();
    const resize = () => { observer?.disconnect(); observer = track(); };
    window.addEventListener("resize", resize);
    return () => { observer?.disconnect(); window.removeEventListener("resize", resize); };
  }, [guided]);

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
      <div className="pp-content">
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

export function PpoUnit({ id, children }: { id: Id; children: ReactNode }) {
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
  return <div id={"ppo-" + id} className="pp-unit" hidden={guided && id !== active}>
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
      <ConceptNotes lesson={lesson} indices={relevant} exercise={id === "replay"} />
      <button className="kn-link" onClick={() => open(id)}>返回当前实验 ↑</button>
    </div>}
  </div>;
}

export function Jump({ to, children }: { to: Id; children: ReactNode }) {
  const { open } = useView();
  return <button className="kn-link" onClick={() => open(to)}>{children}</button>;
}

// 先作判断再对照读数。答案仅属于当前题目，不调用采样或优化函数。
export function Prediction({ prompt, options, correct, result }: {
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
