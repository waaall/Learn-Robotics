// 第 04 课的分步任务只读取实验记录。原理、代码和思考题复用正式讲义。
import { useState, type ReactNode } from "react";
import type { Lesson } from "../types";
import { LessonConcept } from "../widgets";
import { degrees, fmt, target } from "./Controls";
import { KneeFigure } from "./KneeFigure";
import { knee, period, torques } from "./model";
import { initialDemo } from "./useLearning";

// 对应课时的概念顺序；导航、步骤标题和推导入口共用同一份编排。
export const stages = [
  { id: "initial", title: "全零 Q 表", concepts: [0, 1] },
  { id: "update", title: "单步更新", concepts: [2, 3] },
  { id: "compare", title: "训练对照", concepts: [4] },
  { id: "diagnose", title: "末段诊断", concepts: [5] },
] as const;

export function Notes({ lesson, stage }: { lesson: Lesson; stage: typeof stages[number] }) {
  return <div className="q-notes with-examples">
    {stage.concepts.map(i => {
      const concept = lesson.concepts[i];
      if (!concept) return null;
      return <details key={i}>
        <summary><span>原理 {i + 1}</span>{concept.title}
          {lesson.examples?.some(e => e.conceptIndex === i) && <small>含 Python 算例</small>}
        </summary>
        <LessonConcept lesson={lesson} index={i} inline />
        {stage.id === "diagnose" && <p className="kn-callout">练习：{lesson.exercise}</p>}
      </details>;
    })}
  </div>;
}

const choices = {
  zero: "固定选择 0 N·m",
  tie: "在并列档位中随机选择",
  high: "固定选择最大正力矩",
};

export function InitialPolicy({ notes }: { notes: ReactNode }) {
  const [answer, setAnswer] = useState("");
  const [at, seek] = useState(0);
  const { frames, row } = initialDemo;
  const first = frames[0];
  const frame = frames[at - 1];
  const state = frame?.after ?? first.before;
  return <section className="panel kn-analysis q-initial">
    <div className="q-split">
      <div className="q-pose">
        <div className="kn-row">
          <b>{at ? "冻结回放" : "动作前 · 初态"}</b>
          <span>{fmt(at * period, 2)} s　目标 {target}</span>
        </div>
        <KneeFigure q={state.q} dq={state.dq} goal={knee.goal} torque={frame?.torque ?? state.prev} />
        <div className="q-readings">
          <span>角度 <b>{fmt(degrees(state.q), 1)}°</b></span>
          <span>角速度 <b>{fmt(state.dq, 2)} rad/s</b></span>
          <span>{at ? "力矩" : "上一力矩"} <b>{state.prev} N·m</b></span>
        </div>
        {answer && <div className="q-scrub">
          <input aria-label="全零表回放步" type="range" min={0} max={frames.length} value={at}
            onChange={e => seek(+e.target.value)} />
          <button className="kn-link" onClick={() => seek(at === frames.length ? 1 : frames.length)}>
            {at === frames.length ? "回到首步" : "查看末步"}
          </button>
        </div>}
      </div>
      <div className="q-prompt">
        <div>
          <div className="q-label">冻结评估　/　全零表 · 关闭探索（ε = 0）</div>
          <h3>初始状态下的第一次力矩选择</h3>
          <p>关节从静止开始，目标角为 {target}。角差、角速度和上一力矩确定表中的一行。每一列的 Q 值估计选择该档力矩后的长期回报。关闭探索时，选择 Q 值最大的档位。</p>
        </div>
        <table className="q-strip" aria-label="全零表初态的各档估值">
          <thead><tr><th>力矩 <small>N·m</small></th>{torques.map(t =>
            <th key={t} data-active={!!answer && first.torque === t}>{t > 0 ? "+" : ""}{t}</th>)}</tr></thead>
          <tbody><tr><th>Q 值</th>{row.map((value, i) =>
            <td key={i} data-active={!!answer && first.torque === torques[i]}>{value}</td>)}</tr></tbody>
        </table>
        <div>
          <h4>预测首步选档规则</h4>
          <div className="q-choices">
            {Object.entries(choices).map(([key, label]) =>
              <button key={key} className="button" aria-pressed={answer === key}
                onClick={() => { setAnswer(key); seek(1); }}>{label}</button>)}
          </div>
        </div>
        {!answer ? <p className="kn-note">选择后查看首步动作与轨迹。此处使用独立的全零表，不更新训练记录。</p> :
          <div className="q-feedback" role="status">
            <p><b>{answer === "tie" ? "预测正确" : "所有档位的估值相同"} · 首步 {first.torque} N·m。</b>
              关闭探索后，最大值并列时仍随机选档。评估和训练使用独立的随机序列，首步力矩可能不同。</p>
            {at === frames.length && <p>第 {at} 步{frame.terminated ? "越界终止" : "达到记录时限"}，
              角差 q − q* 为 {fmt(state.q - knee.goal, 4)} rad。</p>}
          </div>}
        {notes}
      </div>
    </div>
  </section>;
}
