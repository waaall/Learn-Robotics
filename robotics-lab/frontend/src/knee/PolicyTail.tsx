// 冻结策略的末段误差与速度判据，供两课共用。
import { fmt } from "./Controls";
import { knee, metrics, type Frame } from "./model";

export function Tail({ frames, name }: { frames: Frame[]; name: string }) {
  const m = metrics(frames);
  const tail = frames.slice(-knee.holdSteps);
  const speed = Math.max(...tail.map(f => Math.abs(f.after.dq)));
  const error = Math.max(...tail.map(f => Math.abs(f.after.q-knee.goal)));
  return <div>
    <h4 className={name==="A"?"kn-a":"kn-b"}>{name}　{m.failed?"越界":m.settled?"停稳":"未停稳"} · RMSE {fmt(m.rmse,4)} rad</h4>
    <p>末 {tail.length} 步最大绝对偏差 {fmt(error,4)} rad{error>knee.angleTol?"（超差）":""}，
      速度峰值 {fmt(speed,4)} rad/s{speed>knee.speedTol?"（超速）":""}。</p>
  </div>;
}
