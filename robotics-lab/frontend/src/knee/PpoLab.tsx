// 第 12 课：样本复算、固定旧批次和重新采集各自管理状态，切换模式仅改变可见范围。
import type { Lesson } from "../types";
import { PpoTrace } from "./PpoTrace";
import { PpoFixed, useFixedComparison } from "./PpoFixed";
import { PpoReplay, PpoTrainingLab, usePpoTraining } from "./PpoTrainingLab";
import { PpoGuide, PpoUnit } from "./PpoGuide";
import "./ppo.css";

export function PpoLab({ lesson }: { lesson: Lesson }) {
  const fixed = useFixedComparison();
  const training = usePpoTraining();
  const counters = <div className="pp-counters" aria-label="独立实验进度" role="status">
    <span>08 固定批次 · 已算至 <b>{fixed.latest}</b> 次</span>
    <span>09 重新采集 · 已训练 <b>{training.round}</b> 轮</span>
    {!!training.goal && <button className="kn-link" onClick={training.pause}>暂停训练</button>}
  </div>;

  return <PpoGuide lesson={lesson} counters={counters}>
    <PpoTrace />
    <PpoUnit id="fixed"><PpoFixed session={fixed} /></PpoUnit>
    <PpoUnit id="train"><PpoTrainingLab session={training} /></PpoUnit>
    <PpoUnit id="replay"><PpoReplay session={training} /></PpoUnit>
  </PpoGuide>;
}
