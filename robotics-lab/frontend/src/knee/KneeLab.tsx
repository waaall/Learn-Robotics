// 膝关节课时入口。沿用已发布的课时链接，由课程适配器选择实验组件。
import { Dynamics } from "./Dynamics";
import { Rewards } from "./Rewards";
import { Learning } from "./Learning";
import type { Score } from "./Controls";
import "./knee.css";

export { initialScore } from "./Rewards";

export function KneeLab({ mode, score, setScore }: {
  mode: string; score: Score; setScore: (s: Score) => void;
}) {
  return <section className="kn-lab" aria-label="膝关节仿真实验">
    {mode === "observation" && <Dynamics />}
    {mode === "return" && <Rewards score={score} setScore={setScore} />}
    {mode === "mdp" && <Learning score={score} />}
  </section>;
}
