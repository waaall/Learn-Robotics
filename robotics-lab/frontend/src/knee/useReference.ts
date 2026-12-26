// 第 05–07 课共用的默认策略复现过程。分批推进，离开课时时取消后续任务。
import { useEffect, useState } from "react";
import type { Source } from "./coverage";
import { weights } from "./model";
import { defaults, Trainer } from "./training";

export const referenceEpisodes = 10000;
export function useReference(count = referenceEpisodes) {
  const [generated, setGenerated] = useState<Source | null>(null);
  const [current, setCurrent] = useState({ count, progress: 0 });
  useEffect(() => {
    setGenerated(null);
    setCurrent({ count, progress: 0 });
    if (!count) return;
    const trainer = new Trainer();
    let timer: ReturnType<typeof setTimeout>;
    const run = () => {
      trainer.train(Math.min(500, count - trainer.episodes));
      setCurrent({ count, progress: trainer.episodes });
      if (trainer.episodes === count) setGenerated({ trainer, options: defaults, w: weights, disturbance: false });
      else timer = setTimeout(run, 0);
    };
    timer = setTimeout(run, 0);
    return () => clearTimeout(timer);
  }, [count]);
  return {
    generated: generated?.trainer.episodes === count ? generated : null,
    progress: current.count === count ? current.progress : 0,
  };
}
