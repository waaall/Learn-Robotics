// 第 11 课：单环境内按时间递推。自举与跨步传播分开控制，输入只读。
import { features, predict } from "./critic";
import type { Frame } from "./model";

export const lambdas = [0,0.5,0.8,0.95,1];
export const defaultLambda = 0.95;
export const defaultAction = 7;
export type Signal = { reward:number; value:number; next:number; bootstrap:boolean; carry:boolean };

export function signal(f: Frame, p: Float64Array, hasFollowing:boolean, timeout=false):Signal {
  // 100 步是任务自身的时限；外部提前重置仍应读取重置前的后继状态。
  const bootstrap = !(f.terminated || f.truncated);
  return { reward:f.reward, value:predict(p,features(f.before,f.step)),
    next:bootstrap ? predict(p,features(f.after,f.step+1)) : 0,
    bootstrap, carry:bootstrap && !timeout && hasFollowing };
}

export function residual(item: Signal,gamma:number) {
  return item.reward + (item.bootstrap ? gamma*item.next : 0) - item.value;
}

export function reverseGAE(items: Signal[], gamma:number, lambda:number) {
  if (!(lambda>=0 && lambda<=1 && gamma>=0 && gamma<=1)) throw new RangeError("γ、λ 应在 [0,1] 内");
  const results = new Array<{delta:number; tail:number; advantage:number; target:number}>(items.length);
  let acc = 0;
  for (let i=items.length-1; i>=0; i--) {
    const s = items[i];
    const delta = residual(s,gamma);
    const tail = s.carry ? gamma*lambda*acc : 0;
    acc = delta+tail;
    results[i] = {delta,tail,advantage:acc,target:s.value+acc};
  }
  return results;
}

// 对一条连续记录独立走三条计算路径，保留各项供展开核对。
export function expansion(items:Signal[],gamma:number,lambda:number) {
  if (!items.length || items.slice(0,-1).some(s=>!s.carry)) throw new RangeError("请选择同回合内连续的有效步");
  let sum = 0, mixture = 0, weighted = 0;
  const terms = items.map((s,k)=>{
    const factor = gamma**k;
    const reward = factor*s.reward;
    sum += reward;
    const bootstrap = s.bootstrap ? gamma**(k+1)*s.next : 0;
    const nStep = sum+bootstrap-items[0].value;
    // 有限段最后一项吸收余下权重，包括 λ=1 的情形。
    const weight = lambda**k*(k===items.length-1 ? 1 : 1-lambda);
    const delta = residual(s,gamma);
    const contribution = (gamma*lambda)**k * delta;
    mixture += weight*nStep;
    weighted += contribution;
    return {reward,sum,bootstrap,nStep,weight,delta,contribution,weighted};
  });
  const reverse = reverseGAE(items,gamma,lambda);
  return {terms,mixture,weighted,reverse};
}
