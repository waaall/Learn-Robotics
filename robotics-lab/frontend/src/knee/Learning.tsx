// 第 04 课：两种模式共享一次训练。引导按任务展示读数，自由实验保留完整的训练与评估工具。
import { useRef, useState, type RefObject } from "react";
import type { Lesson } from "../types";
import type { Score } from "./Controls";
import type { Source } from "./coverage";
import { ComparisonActions, EvaluationControls, TrainingActions } from "./LearningControls";
import { InitialPolicy, Notes, stages } from "./LearningGuide";
import { Assessment, ProgressChart } from "./LearningResults";
import { Recorder } from "./Recorder";
import { Diagnosis, SettleMap } from "./SettleMap";
import { UpdatePanel } from "./UpdatePanel";
import { useLearning, type LearningSession } from "./useLearning";
import "./learning.css";

function ModeSwitch({ guided, change }: { guided: boolean; change: (guided: boolean) => void }) {
  return <div className="q-modes" role="group" aria-label="第 04 课学习模式">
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

// 时间轴与诊断使用同一条冻结轨迹。改变策略或评估条件后，之前的判定不再适用。
function Playback({ lab, guided, top }: {
  lab: LearningSession; guided: boolean; top: RefObject<HTMLDivElement | null>;
}) {
  const showFrame = () => top.current?.scrollIntoView?.({ block: "start" });
  return <div className="q-playback" ref={top}>
    <Recorder title="冻结评估 · 轨迹回放" a={lab.a} b={lab.b}
      controls={<EvaluationControls lab={lab} guided={guided} />} resetKey={lab.trainer.updates}>
      {(cursor, seek) => <>
        {guided && <Diagnosis key={[lab.trainer.updates, lab.start, lab.disturbance].join(":")}
          frames={lab.a.frames} selected={lab.start} locate={step => { seek(step); showFrame(); }} />}
        <SettleMap records={lab.records} selected={lab.start} cursor={cursor} showFrame={showFrame}
          inspect={(index, step) => { lab.setStart(index); seek(step); }} />
      </>}
    </Recorder>
  </div>;
}

export function Learning({ lesson, score, publish }: {
  lesson: Lesson; score: Score; publish: (s: Source | null) => void;
}) {
  const lab = useLearning(score, publish);
  const { trainer, options, running, history } = lab;
  const [guided, setGuided] = useState(true);
  const [index, setIndex] = useState(0);
  const stage = stages[index];
  const notes = guided && <Notes key={stage.id} stage={stage} lesson={lesson} />;
  const top = useRef<HTMLDivElement>(null);
  const evaluation = useRef<HTMLDivElement>(null);
  const playback = useRef<HTMLDivElement>(null);

  function go(position: number) {
    setIndex(position);
    top.current?.scrollIntoView?.({ block: "start" });
  }

  return <>
    <div className="q-toolbar" ref={top}>
      <div className="kn-row">
        <ModeSwitch guided={guided} change={setGuided} />
        <div className="kn-counter" role="status">
          <span>训练种子 {options.seed}</span>
          <span><b>{trainer.episodes}</b> 回合</span>
          <span><b>{trainer.updates}</b> 次更新</span>
        </div>
      </div>
      {running && <button className="button" onClick={() => lab.setRemaining(0)}>
        停止本批训练 · 剩余 {lab.remaining} 回合
      </button>}
      {guided ? <nav className="q-steps" aria-label="引导步骤">
        {stages.map(({ id, title }, i) => <button key={id} disabled={running}
          aria-current={stage.id === id ? "step" : undefined} onClick={() => go(i)}>
          <span>{i + 1}</span>{title}
        </button>)}
      </nav> : <div className="kn-row">
        <p className="kn-note">两种模式共用 Q 表、参数和对照快照。重新进入本课时从零开始。</p>
        <div className="kn-row">
          <button className="kn-link" onClick={() => evaluation.current?.scrollIntoView?.()}>冻结评估 ↓</button>
          <button className="kn-link" onClick={() => playback.current?.scrollIntoView?.()}>轨迹回放 ↓</button>
        </div>
      </div>}
    </div>
    {guided && stage.id === "initial" && <InitialPolicy notes={notes} />}
    {(!guided || stage.id === "update") && <UpdatePanel trainer={trainer} options={options}
      notes={notes} controls={<TrainingActions lab={lab} score={score} single={guided} />} />}
    {guided && stage.id === "compare" && <ComparisonActions lab={lab} score={score} diagnose={() => go(index + 1)} />}
    {(!guided || stage.id === "compare") && <div className="q-assessment" ref={evaluation}>
      <Assessment lab={lab} guided={guided} />
      {notes}
    </div>}
    {guided && stage.id === "diagnose" && !trainer.updates && <p className="kn-row q-start">
      当前 Q 表尚未训练。可直接检查全零表，或先完成训练对照。
      <button className="kn-link" onClick={() => go(index - 1)}>返回训练对照</button>
    </p>}
    {(!guided || stage.id === "diagnose") && <Playback guided={guided} lab={lab} top={playback} />}
    {guided && stage.id === "diagnose" && notes}
    {(!guided || stage.id === "compare") && history.length > 1 && <ProgressChart history={history} />}
    <div className="kn-row q-bottom">
      {guided && index > 0 && <button className="button" disabled={running} onClick={() => go(index - 1)}>
        ← 上一步：{stages[index - 1].title}
      </button>}
      {guided && index < stages.length - 1 ? <button className="button primary" disabled={running} onClick={() => go(index + 1)}>
        下一步：{stages[index + 1].title} →
      </button> : <>
        <p className="kn-note">第 05 课可读取当前训练记录，分析末段的状态分箱与动作覆盖情况。</p>
        <button className="button" onClick={() => { setGuided(false); go(index); }}>
          {guided ? "进入自由实验 →" : "返回在线训练 ↑"}
        </button>
      </>}
    </div>
  </>;
}
