// 多环境定长采集。列内保留环境状态和回合时钟，换批只清空记录。
import { features, predict } from "./critic";
import { actor, normal, torqueOf, logDensity } from "./gaussian";
import { reverseGAE, signal, type Signal } from "./gae";
import { initial, knee, step, type State } from "./model";
import type { PolicyStep } from "./policyGradient";
import { random, resetRange } from "./training";

export type Cell = {
  row: PolicyStep; env:number; episode:number; timeout:boolean; oldLog:number; reset?:State;
};
type Start = { state:State; time:number; cutoff?:number };
export const demoStarts = ():Start[]=>[
  {state:initial(0.2,1),time:0},
  {state:initial(knee.maxQ-0.08,4),time:0},
  {state:initial(0.4,-0.5),time:knee.steps-5},
  {state:initial(0.6,1),time:0,cutoff:4},
];

export class RolloutBuffer {
  private readonly streams;
  constructor(seed:number, readonly gamma:number, readonly count:number, starts?:Start[]) {
    this.streams = Array.from({length:count},(_,i)=>{
      const draw = random(seed+2*i+1), reset = random(seed+2*i+2);
      const start = ()=>initial(reset()*resetRange.maxAngle,(2*reset()-1)*resetRange.maxSpeed);
      const spec = starts?.[i];
      return { draw,start,state:spec?.state ?? start(),time:spec?.time ?? 0,cutoff:spec?.cutoff,episode:1 };
    });
  }

  tick(params:Float64Array):Cell[] {
    return this.streams.map((s,env)=>{
      const {time,episode} = s;
      const output = actor(params,s.state);
      const u = output.mu+output.sigma*normal(s.draw);
      const frame = step(s.state,torqueOf(u),time);
      const timeout = !frame.terminated && !frame.truncated && time+1===s.cutoff;
      const end = timeout || frame.terminated || frame.truncated;
      // 单独保存重置状态，不覆盖 frame.after。外部提前重置只在演示的首回合触发。
      const reset = end ? s.start() : undefined;
      s.state = reset ?? frame.after;
      s.time = end ? 0 : time+1;
      if (end) { s.episode++; s.cutoff=undefined; }
      const row = {frame,output,u,discount:this.gamma**time,base:0,weight:0,future:0};
      return {env,episode,timeout,reset,row,oldLog:logDensity(u,output.mu,output.sigma)};
    });
  }

  collect(params:Float64Array,length:number) {
    return Array.from({length},()=>this.tick(params));
  }
}

export const faults = {
  none:"正确递推", zero:"切段时丢弃自举", reset:"误用重置后观测", leak:"跨回合传播",
  flat:"先展平再递推", updated:"更新后重算旧估值",
};
export type Fault = keyof typeof faults;
export type Edit = { t:number; env:number; offset:number };

// 仅在诊断视图注入故障和奖励偏移，采集记录保持不变。
export function scoreBuffer(grid:Cell[][], p:Float64Array, gamma:number, lambda:number,
  fault:Fault="none", edit?:Edit, updated?:Float64Array) {
  const signals = grid.map((line,t)=>line.map(cell=>{
    const { row,timeout,reset,env } = cell;
    const more = t+1<grid.length;
    const s = signal(row.frame,fault==="updated" && updated ? updated : p,more,timeout);
    if (edit && t===edit.t && env===edit.env) s.reward += edit.offset;
    if (fault==="zero" && !s.carry) s.bootstrap=false;
    if (fault==="leak") s.carry=more;
    if (fault==="reset" && reset && timeout) s.next=predict(p,features(reset,1));
    return s;
  }));
  // 正确路径按环境逐列计算；错误示例按时间优先的一维顺序把相邻环境误作相邻时刻。
  const score = (seq:Signal[])=>reverseGAE(seq,gamma,lambda);
  const flat = fault==="flat" ? score(signals.flat()) : undefined;
  const columns = flat ? [] : grid[0].map((_,i)=>score(signals.map(line=>line[i])));
  return signals.map((line,t)=>line.map((s,i)=>({
    ...s,...(flat ? flat[t*line.length+i] : columns[i][t]),
  })));
}

// 第 11、12 课共用定长协议：先逐列冻结旧评分，再按时间行展开，保留旧密度和索引。
export function collectScored(buffer:RolloutBuffer, params:Float64Array, critic:Float64Array,
  length:number, lambda:number) {
  const grid=buffer.collect(params,length);
  const scores=scoreBuffer(grid,critic,buffer.gamma,lambda);
  return grid.flatMap((line,t)=>line.map((cell,i)=>({...cell,...scores[t][i],time:t+1})));
}
export type ScoredStep=ReturnType<typeof collectScored>[number];
