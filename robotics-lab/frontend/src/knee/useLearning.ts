// 第 04 课的训练会话。两个视图只切换展示内容，共用采样器、评估设置、历史与冻结快照。
import { useEffect, useMemo, useState } from "react";
import { keys, terms, type Score } from "./Controls";
import type { Source } from "./coverage";
import { rollout, weights } from "./model";
import { baseline, cases, continuous, defaults, evaluate, Trainer } from "./training";

export const trainingBatches = [100, 1000, 5000];
export const guideBatch = trainingBatches[trainingBatches.length - 1];
const untrained = new Trainer();
const before = untrained.policy();
// 初始示例与对照表使用同一份未训练策略，进入其他步骤后仍能独立复查。
export const initialDemo = {
  row: untrained.values(cases[0]),
  frames: rollout(before, cases[0]),
};
const zeroReference = { name: "全零 Q 表", policy: before };
const baselines = [
  { name: "量化 PD", policy: baseline },
  { name: "连续 PD", policy: continuous },
  zeroReference,
];
type Snapshot = typeof zeroReference & { note: string; episodes: number; updates: number; sameRun: boolean };

function checkpoint(trainer: Trainer) {
  const result = evaluate(trainer.policy());
  return { step: trainer.updates, error: result.rmse, settled: result.settled };
}

export type Progress = ReturnType<typeof checkpoint>[];
const batch = 250;

type Params = typeof defaults;
export function useLearning(score: Score, publish: (s: Source | null) => void) {
  const [options, setOptions] = useState(defaults);
  const [usePrevious, setPrevious] = useState(false);
  const w = usePrevious ? score.w : weights;
  const [trainer, setTrainer] = useState(() => new Trainer());
  const [history, setHistory] = useState<Progress>(() => [checkpoint(trainer)]);
  const [remaining, setRemaining] = useState(0);
  const [start, setStart] = useState(0);
  const [ref, setRef] = useState(0);
  const [saved, setSaved] = useState<Snapshot | null>(null);
  const references = saved ? [...baselines, saved] : baselines;
  const comparisonIndex = references.indexOf(saved ?? zeroReference);
  const atSnapshot = saved?.sameRun && saved.updates === trainer.updates;
  const [disturbance, setDisturbance] = useState(false);
  const running = remaining > 0;
  const locked = running || trainer.updates > 0;

  // 切换参数后显式新建训练器，避免不同奖励与折扣下的估值混入同一张表。
  function init(params: Params, previous = usePrevious) {
    const fresh = new Trainer(params, previous ? score.w : weights);
    setOptions(params);
    setPrevious(previous);
    setTrainer(fresh);
    setHistory([checkpoint(fresh)]);
    // 重训后即使累计步数相同，也不能解释为从上次快照继续采样。
    setSaved(old => old?.sameRun ? { ...old, sameRun: false } : old);
  }

  function learn() {
    trainer.learn();
    const point = checkpoint(trainer);
    setHistory(old => [...old, point]);
  }

  // 只保留一份冻结快照。清空训练器或更换超参数后仍可在同一初态下回放。
  function saveReference() {
    setSaved({
      name: `快照 · ${trainer.episodes} 回合`,
      episodes: trainer.episodes,
      updates: trainer.updates,
      sameRun: true,
      note: `${trainer.updates} 步，种子 ${options.seed}，α ${options.alpha}，ε ${options.epsilon}，γ ${options.gamma}；`
        + keys.map(k => terms[k] + " " + w[k]).join("，"),
      policy: trainer.policy(),
    });
    setRef(baselines.length);
  }

  useEffect(() => {
    if (!remaining) return;
    const timer = setTimeout(() => {
      const count = Math.min(batch, remaining);
      trainer.train(count);
      const point = checkpoint(trainer);
      setHistory(old => [...old, point]);
      setRemaining(remaining - count);
    }, 0);
    return () => clearTimeout(timer);
  }, [trainer, remaining]);

  const reference = references[ref];
  const version = trainer.updates;
  useEffect(() => {
    publish(version ? { trainer, w, disturbance, options } : null);
  }, [publish, trainer, w, disturbance, options, version]);
  // 评估策略按快照版本重建，课程页面的后台状态轮询不触发重新训练。
  const records = useMemo(() => {
    const policy = trainer.policy();
    return cases.map(s => rollout(policy, s, w, disturbance));
  }, [trainer, version, w, disturbance]);
  const a = { name: "当前 Q 表", frames: records[start] };
  const b = { name: reference.name, frames: useMemo(
    () => rollout(reference.policy, cases[start], w, disturbance), [reference, start, w, disturbance],
  ) };

  return {
    trainer, options, usePrevious, w, init, history, learn, remaining, setRemaining, running, locked,
    start, setStart, ref, setRef, disturbance, setDisturbance, saved, saveReference,
    references, records, a, b, comparisonIndex, atSnapshot,
  };
}

export type LearningSession = ReturnType<typeof useLearning>;
