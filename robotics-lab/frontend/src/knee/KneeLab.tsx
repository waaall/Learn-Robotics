// 膝关节课时入口。沿用已发布的课时链接，由课程适配器选择实验组件。
import { Dynamics } from "./Dynamics";
import { Rewards } from "./Rewards";
import { Learning } from "./Learning";
import { useState } from "react";
import type { Lesson } from "../types";
import { NetworkLab } from "./NetworkLab";
import { BackpropLab } from "./BackpropLab";
import { PpoLab } from "./PpoLab";
import { GaeLab } from "./GaeLab";
import { ActorCriticLab } from "./ActorCriticLab";
import { PolicyLab } from "./PolicyLab";
import { DqnLab } from "./DqnLab";
import { Coverage } from "./CoverageLab";
import type { Source } from "./coverage";
import type { Score } from "./Controls";
import "./knee.css";

export { initialScore } from "./Rewards";

export function KneeLab({ lesson, score, setScore }: {
  lesson: Lesson; score: Score; setScore: (s: Score) => void;
}) {
  const { mode } = lesson;
  // 从第 04 课离开后训练器停止更新，第 05 课仅读取该记录，不写入训练状态。
  const [source, setSource] = useState<Source | null>(null);
  return <section className="kn-lab" aria-label="膝关节仿真实验">
    {mode === "observation" && <Dynamics />}
    {mode === "return" && <Rewards score={score} setScore={setScore} />}
    {mode === "mdp" && <Learning lesson={lesson} score={score} publish={setSource} />}
    {mode === "coverage" && <Coverage source={source} />}
    {mode === "network" && <NetworkLab />}
    {mode === "backprop" && <BackpropLab />}
    {mode === "dqn" && <DqnLab />}
    {mode === "policy" && <PolicyLab lesson={lesson} />}
    {mode === "actor-critic" && <ActorCriticLab lesson={lesson} />}
    {mode === "gae" && <GaeLab lesson={lesson} />}
    {mode === "ppo" && <PpoLab lesson={lesson} />}
  </section>;
}
