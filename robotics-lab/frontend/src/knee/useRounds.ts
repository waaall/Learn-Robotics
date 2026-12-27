// 在完整训练轮之间让出主线程。暂停和继续不重置随机流、优化器或历史记录。
import { useEffect, useRef, useState } from "react";

export function useRounds<T>(measure:()=>T, train:(n:number)=>void, interval=5) {
  const [history,record] = useState(()=>[measure()]);
  const [goal,setGoal] = useState(0);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(()=>()=>clearTimeout(timer.current),[]);
  function pause() {
    clearTimeout(timer.current);
    setGoal(0);
  }
  // 更换整组训练器时同步替换首个测量值，避免旧计时器在新训练中发布检查点。
  function reset(initial:T) {
    pause();
    record([initial]);
  }
  function run(from:number, to:number) {
    if (goal || from>=to) return;
    setGoal(to);
    let current = from;
    function advance() {
      const n = Math.min(interval-current%interval,to-current);
      train(n);
      current += n;
      const sample = measure();
      record(old=>[...old,sample]);
      if (current<to) timer.current = setTimeout(advance,0);
      else setGoal(0);
    }
    timer.current = setTimeout(advance,0);
  }
  return { history, run, goal, pause, reset };
}
