// 第 09 课：独立复算变换密度、有限窗口梯度和冻结控制，防止显示数据与实际更新脱节。
import assert from "node:assert/strict";
import test, { after } from "node:test";
import { loadFrontendModule } from "./helpers/frontend-module.mjs";

const modules = await Promise.all(["model","gaussian","policyGradient","policyProbe","policyEvaluation"]
  .map(n => loadFrontendModule(`/src/knee/${n}.ts`)));
after(() => Promise.all(modules.map(m => m.close())));
const [model, gaussian, train, probe, evaluation] = modules.map(m => m.module);
const { PolicyTrainer, policyDefaults, inputCount, fixedLoss } = train;
const { logDensity, actor, scoreTerms, torqueOf, logScale } = gaussian;
const { inspectSample, inspectUpdate } = probe;
const close = (a,b,tol=1e-9) => assert.ok(Math.abs(a-b)<tol, `${a} 与 ${b} 不一致`);

test("高斯换元保留区间概率，近限样本无需从力矩反推原样本", () => {
  const mu = .4, sigma = .3;
  const pdf = u => Math.exp(-.5*((u-mu)/sigma)**2) / (sigma*Math.sqrt(2*Math.PI));
  for (const u of [.55,0,-1,1.8]) {
    close(Math.exp(logDensity(u,mu,sigma)), pdf(u)/(1-Math.tanh(u)**2));
  }
  // 用不同坐标的中点积分独立验证 ln π 对应归一化动作，而非力矩密度。
  function area(f,lo,hi) {
    const n=2048, dx=(hi-lo)/n;
    let acc=0;
    for(let i=0;i<n;i++) acc+=dx*f(lo+(i+.5)*dx);
    return acc;
  }
  const toU = tau=>Math.atanh(tau/model.knee.limit);
  const mass = area(pdf,toU(2),toU(4));
  close(area(tau=>Math.exp(logDensity(toU(tau),mu,sigma))/model.knee.limit,2,4),mass,1e-8);
  close(mass,.37573,.00001);
  for (const u of [-30,30]) {
    assert.equal(Math.abs(torqueOf(u)), model.knee.limit);
    assert.ok(Number.isFinite(logDensity(u,mu,sigma)));
  }
});

test("首批只采集一次，留一基线不读取本轨迹的动作，关闭时保持采样不变", () => {
  const p=new PolicyTrainer(), before=p.params.slice(), batch=p.sample();
  assert.equal(p.sample(),batch);
  assert.deepEqual(p.params,before);
  assert.equal(p.rounds,0);
  assert.equal(p.steps,3200);
  const plain=new PolicyTrainer({...policyDefaults,baseline:false}).sample();
  assert.equal(plain.meanReturn,batch.meanReturn);
  const group=batch.trajectories[0];
  const a=group[0][0];
  assert.equal(a.frame.torque.toFixed(6),"1.282036");
  assert.equal(a.weight.toFixed(6),"27.835398");
  const uncentered=plain.trajectories[0][0][0];
  assert.deepEqual(uncentered.frame,a.frame);
  assert.equal(uncentered.base,0);
  assert.equal(uncentered.weight,a.future);
  assert.notDeepEqual(plain.gradient,batch.gradient);
  for (const [i,path] of group.entries()) {
    assert.deepEqual(path[0].frame.before,a.frame.before);
    for (const [t,row] of path.entries()) {
      const g=path.slice(t).reduce((sum,r,j)=>sum+p.config.gamma**j*r.frame.reward,0);
      const other=group.filter((_,k)=>i!==k).map(records=>records[t].future);
      close(row.future,g);
      close(row.base,other.reduce((a,b)=>a+b,0)/other.length);
      close(row.weight,p.config.gamma**t*(g-row.base));
    }
  }
  p.train(1);
  assert.equal(p.last.trajectories,batch.trajectories);
  assert.equal(p.steps,batch.steps);
  assert.notDeepEqual(p.params,before);
  const next=p.sample();
  assert.notEqual(batch.trajectories,next.trajectories);
  assert.deepEqual(next.before,p.last.after);
  p.train(1);
  const control=new PolicyTrainer();
  control.train(2);
  assert.deepEqual(control.params,p.params);
  assert.deepEqual(p.firstUpdate.before,before);
});

test("越界轨迹计入当步失败代价，基线分母固定，截断目标只含窗口内奖励", () => {
  const p=new PolicyTrainer({...policyDefaults,sigma:1});
  const batch=p.sample();
  assert.ok(batch.failures>0 && batch.steps<batch.count*model.knee.steps);
  const group=batch.trajectories.find(g=>g.some(a=>a.at(-1).frame.terminated)&&g.some(a=>a.at(-1).frame.truncated));
  const ended=group.find(path=>path.at(-1).frame.terminated);
  const full=group.find(path=>path.at(-1).frame.truncated);
  for (const path of [ended,full]) assert.equal(path.at(-1).future,path.at(-1).frame.reward);
  assert.ok(ended.at(-1).future<=-model.knee.failure);
  const t=ended.length;
  const sum=group.filter(a=>a!==full).reduce((n,a)=>n+(a[t]?.future??0),0);
  close(full[t].base,sum/(group.length-1));
  assert.throws(()=>new PolicyTrainer({...policyDefaults,paths:1}),RangeError);
});

test("固定动作、观测与评分，八个参数的单项及整批梯度都符合中心差分", () => {
  const p=new PolicyTrainer(), b=p.sample(), records=b.trajectories.flat(2);
  const eps=1e-5;
  for(let i=0;i<b.before.length;i++) {
    const row=records[1];
    const detail=inspectSample(b,row,i,eps,.001);
    close(detail.local,detail.numerical,1e-6);
    const loss=delta=>{
      const params=b.before.slice();
      params[i]+=delta;
      return records.reduce((sum,r)=>sum+fixedLoss(params,r),0)/b.count;
    };
    close(b.gradient[i],(loss(eps)-loss(-eps))/(2*eps),1e-5);
  }
  for (const h of [logScale.min-1,logScale.min,logScale.max,logScale.max+1]) {
    const params=b.before.slice();
    params[inputCount]=h;
    const output=actor(params,records[0].frame.before);
    assert.equal(scoreTerms(records[0].u,output).raw,0);
  }
  assert.deepEqual(b.before,p.params);
});

test("单参数试算不改变首批；真实 Adam 可能提高负评分动作的密度", () => {
  const p=new PolicyTrainer(), b=p.sample(), first=b.trajectories[0][0][0];
  const small=inspectSample(b,first,0,1e-5,.001);
  const large=inspectSample(b,first,0,1e-5,.01);
  assert.ok(small.trialLoss<small.loss && large.trialLoss>large.loss);
  assert.equal(small.contribution.toFixed(6),"-0.820353");
  assert.equal(b.gradient[0].toFixed(6),"-266.240607");
  assert.deepEqual(b.before,p.params);
  p.train(1);
  const a=inspectUpdate(p.last,first,0);
  close(a.m,b.gradient[0]);
  close(a.v,b.gradient[0]**2);
  close(a.delta,-p.config.lr*a.m/(Math.sqrt(a.v)+1e-8));
  assert.equal(a.log.toFixed(6),"0.232551");
  const third=b.trajectories[0][2][0];
  assert.ok(third.weight<0);
  assert.ok(inspectUpdate(p.last,third,0).log > inspectSample(b,third,0,1e-5,.001).log);
});

test("默认策略的第 10、25 与 100 轮可复现，检查低速时仍然存在的角度超差", () => {
  const p=new PolicyTrainer();
  const checkpoints=[0,10,25,100].map(n=>{
    p.train(n-p.rounds);
    return evaluation.policyRecord(p);
  });
  assert.deepEqual(checkpoints.map(c=>c.result.settled),[0,1,0,1]);
  assert.ok(checkpoints[2].result.meanReturn>checkpoints[1].result.meanReturn);
  const tail=model.rollout(checkpoints[2].policy).slice(-model.knee.holdSteps);
  for(const row of tail)assert.deepEqual(model.withinLimits(row.after),{angle:false,speed:true});
  assert.equal(checkpoints[3].result.rmse.toFixed(4),"0.0457");
  assert.equal(p.steps,320000);
});
