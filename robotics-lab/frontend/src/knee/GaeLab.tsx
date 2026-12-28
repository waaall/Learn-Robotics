// 第 11 课：单条试算和矩阵试算各自持有 λ。训练与回放只共享五组训练器的检查点。
import { memo, useEffect, useState } from "react";
import type { Lesson } from "../types";
import { fmt } from "./Controls";
import { GaeGuide, GaeUnit } from "./GaeGuide";
import { GaeTrace } from "./GaeTrace";
import { GaeBufferLab } from "./GaeBufferLab";
import { GaeReplay, GaeTrainingLab, useGaeTraining } from "./GaeTrainingLab";
import { defaultLambda } from "./gae";
import { referenceData, type ReferenceData } from "./gaeProbe";
import "./gae.css";

// 发布训练进度时不重算固定轨迹与诊断矩阵，也不打断逐行采集。
const Trace = memo(GaeTrace);
const BufferLab = memo(GaeBufferLab);

export function GaeLab({ lesson }: { lesson: Lesson }) {
  const [data, setData] = useState<ReferenceData>();
  const [trace, setTrace] = useState(defaultLambda);
  const [matrix, setMatrix] = useState(defaultLambda);
  const training = useGaeTraining();
  useEffect(() => {
    const timer = setTimeout(() => setData(referenceData()), 0);
    return () => clearTimeout(timer);
  }, []);
  if (!data) return <section className="kn-analysis panel" role="status">正在复现第 10 课首批与 MC 单训检查点…</section>;

  const counters = <div className="pp-counters" aria-label="独立试算与训练进度" role="status">
    <span>单条 λ <b>{fmt(trace, 2)}</b></span>
    <span>矩阵 λ <b>{fmt(matrix, 2)}</b></span>
    <span>五组训练 <b>{training.round}</b> 轮</span>
    {!!training.goal && <button className="kn-link" onClick={training.pause}>暂停训练</button>}
  </div>;
  return <GaeGuide lesson={lesson} counters={counters}>
    <Trace data={data} lambda={trace} adjust={setTrace} />
    <BufferLab data={data} lambda={matrix} setLambda={setMatrix} traceLambda={trace} />
    <GaeUnit id="train"><GaeTrainingLab session={training} /></GaeUnit>
    <GaeUnit id="replay"><GaeReplay session={training} /></GaeUnit>
  </GaeGuide>;
}
