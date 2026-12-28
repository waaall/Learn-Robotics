// 分步课共用模式选择和原理展开区。实验与整篇讲义使用相同的课时内容及公式渲染器。
import type { Lesson } from "../types";
import { LessonConcept } from "../widgets";
import "./learning.css";

export function ModeSwitch({ guided, change }: { guided: boolean; change: (guided: boolean) => void }) {
  return <div className="q-modes" role="group" aria-label="学习模式">
    <button aria-pressed={guided} onClick={() => change(true)}>
      <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 5Q6 2 2 4v12q4-2 8 1 4-3 8-1V4q-4-2-8 1v12" /></svg>
      引导学习
    </button>
    <button aria-pressed={!guided} onClick={() => change(false)}>
      <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M2 6h3m4 0h9M2 14h9m4 0h3" />
        <circle cx="7" cy="6" r="2" /><circle cx="13" cy="14" r="2" /></svg>
      自由实验
    </button>
  </div>;
}

export function ConceptNotes({ lesson, indices, exercise = false }: {
  lesson: Lesson; indices: readonly number[]; exercise?: boolean;
}) {
  return <div className="q-notes with-examples">
    {indices.map(i => {
      const concept = lesson.concepts[i];
      if (!concept) return null;
      return <details key={i}>
        <summary><span>原理 {i + 1}</span>{concept.title}
          {lesson.examples?.some(e => e.conceptIndex === i) && <small>含 Python 算例</small>}
        </summary>
        <LessonConcept lesson={lesson} index={i} inline />
        {exercise && i === indices.at(-1) && <p className="kn-callout">练习：{lesson.exercise}</p>}
      </details>;
    })}
  </div>;
}
