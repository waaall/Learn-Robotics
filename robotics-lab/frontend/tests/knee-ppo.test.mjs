// 第 12 课独立复算：保持观测与动作固定，检查密度比、裁剪、梯度、优化和重新采样。
import assert from "node:assert/strict";
import test,{after} from "node:test";
import {loadFrontendModule} from "./helpers/frontend-module.mjs";

const modules=await Promise.all(["ppoObjective","ppoTraining","ppoProbe","gaussian","gaeTraining"]
  .map(n=>loadFrontendModule("/src/knee/"+n+".ts")));
after(()=>Promise.all(modules.map(m=>m.close())));
const [math,training,probe,gaussian,gae]=modules.map(m=>m.module);
const close=(a,b,tol=1e-9)=>assert.ok(Math.abs(a-b)<tol,a+" 与 "+b+" 不一致");
const first=training.frozenBatch(1),later=training.frozenBatch(10);
const {protocol}=training;

test("重要性采样还原可枚举期望，稀有动作提高本例估计方差",()=>{
  const x=probe.importance(probe.lottery);
  close(x.base,4.1);
  close(x.truth,5.9);
  assert.deepEqual(x.ratios,[.4,1,2.5]);
  close(x.corrected.at(-1),x.counts.reduce((s,n,i)=>s+n*x.ratios[i]*probe.lottery.values[i],0)/probe.lottery.n);
  close(x.kl,.3*Math.log(2.5));
  const rare=probe.importance({...probe.lottery,old:[69,30,1]});
  assert.equal(rare.ratios[2],50);
  assert.ok(rare.weighted.sd>x.weighted.sd);
  const more=probe.importance({...probe.lottery,old:[69,30,1],n:4096});
  assert.ok(more.weighted.sd<rare.weighted.sd);
  assert.throws(()=>probe.importance({...probe.lottery,old:[2,3,0]}),RangeError);
});

test("用高斯积分核验方向、雅可比抵消与单点等密度",()=>{
  const p={mu:-.1,sigma:.35},q={mu:.5,sigma:.6};
  const pdf=(x,g)=>Math.exp(-.5*((x-g.mu)/g.sigma)**2)/g.sigma/Math.sqrt(2*Math.PI);
  let integral=0;
  for(let i=-5000;i<=5000;i++){
    const x=i/1000;
    integral+=pdf(x,p)*Math.log(pdf(x,p)/pdf(x,q))/1000;
  }
  close(integral,math.normalKL(p,q));
  assert.notEqual(math.normalKL(p,q),math.normalKL(q,p));
  assert.equal(math.normalKL(p,p),0);
  const u=.25,mirror={mu:2*u-p.mu,sigma:p.sigma};
  close(gaussian.logDensity(u,p.mu,p.sigma),gaussian.logDensity(u,mirror.mu,mirror.sigma));
  close(math.normalKL(p,mirror),2);
  const estimate=probe.distributionProbe(p,q,30000,42);
  close(estimate.sample,estimate.exact,.025);
  const state=probe.trace(first,1)[1].state;
  for(const item of first.batch){
    const v=math.evaluateItem(item,state.params,math.standard);
    close(v.ratio,pdf(item.row.u,v.output)/pdf(item.row.u,item.row.output));
  }
});

test("正负优势、零优势、两侧折点与直接裁剪的斜率分别核对",()=>{
  for(const [a,r,obj,slope] of [[2,1.4,2.4,0],[2,.6,1.2,2],[-2,1.4,-2.8,-2],[-2,.6,-1.6,0],
    [0,2,0,0],[2,1.2,2.4,2],[-2,.8,-1.6,-2],[2,1,2,2]]){
    const x=math.surrogate(r,a);
    close(x.objective,obj);
    close(x.slope,slope);
    assert.equal(x.flat,a!==0 && slope===0);
    const clamp=math.surrogate(r,a,{rule:"clamp",epsilon:.2});
    close(clamp.slope,r<.8||r>1.2?0:a);
    close(math.surrogate(r,a,{rule:"ratio",epsilon:.2}).slope,a);
  }
});

test("首批与后续批次的初始比值为 1，首步逐参数复现第 11 课",()=>{
  for(const data of [first,later,training.frozenBatch(3,43)]){
    const {ratios,gradient,ppo,gae}=training.firstCheck(data);
    assert.ok(ratios.every(r=>r===1));
    assert.deepEqual(data.old.params,gae.before);
    assert.deepEqual(gradient,gae.gradient);
    assert.deepEqual(ppo.params,gae.after);
    assert.equal(ppo.step,data.number);
  }
  const {d,state}=probe.trace(first,1)[1];
  assert.deepEqual([d.count,d.outside,d.flat],[768,277,152]);
  const item=first.batch.find(b=>b.time===2&&b.env===0);
  close(item.row.frame.torque,4.263495,1e-6);
  const v=math.evaluateItem(item,state.params,math.standard);
  close(v.ratio,1.449430,1e-6);
  assert.ok(!v.flat && v.outside);
});

test("四类真实越界样本的八参数梯度、共享参数与 Adam 残余位移",()=>{
  const history=probe.trace(later,4),{d,state}=history[2];
  const choices=probe.examples(later,d.ratios);
  assert.deepEqual([choices.length,d.outside,d.flat],[4,32,17]);
  const original=training.copyOptimizer(state);
  for(const [,i] of choices){
    for(let j=0;j<state.params.length;j++){
      const g=probe.inspectGradient(later.batch,i,state,j);
      close(g.numerical,g.local,1e-6);
      close(g.local/protocol.columns,g.contribution);
      close(g.total,d.gradient[j]);
    }
    const [single,momentum,full,adam]=probe.branches(later.batch,i,state,.001);
    if(math.surrogate(d.ratios[i],later.batch[i].advantage).flat){
      assert.equal(single.norm,0);
      assert.equal(single.v.ratio,d.ratios[i]);
      assert.notEqual(momentum.v.ratio,d.ratios[i]);
      assert.notEqual(full.v.ratio,d.ratios[i]);
    }
    assert.deepEqual(adam.next,history[3].state);
  }
  assert.deepEqual(state,original);
});

test("固定批次六组均不写回旧数据；一次后同参，四次后分开，基线保持不动",()=>{
  const data=structuredClone(first);
  const exp=new training.FixedComparison(data);
  const one=exp.advance();
  assert.equal(one.length,6);
  for(const v of one) assert.deepEqual(v.ratios,one[0].ratios);
  exp.advance();exp.advance();
  const four=exp.advance();
  assert.deepEqual(four.map(r=>[r.updates,r.outside,r.flat]),
    [[1,277,0],[4,634,0],[4,626,626],[4,480,346],[4,436,319],[4,408,312]]);
  assert.deepEqual(four[0],one[0]);
  close(four[4].kl,.108036,1e-6);
  assert.ok(Math.max(...four[4].ratios)>1.2);
  while(exp.pass<16) exp.advance();
  assert.deepEqual(data,first);
});

test("独立训练首批一致，各组重新采集，GAE 基线跨批复现，冻结评估不影响训练",()=>{
  const runs=training.trainingSet(42);
  const baseline=new gae.GaeTrainer(protocol.lambda,42,protocol.length);
  const initial=training.measureTraining(runs);
  const batches=runs.map(r=>r.train().batch);
  for(const b of batches) assert.deepEqual(b,batches[0]);
  baseline.train();
  const next=runs.map(r=>r.train().batch);
  assert.notEqual(next[0][0].oldLog,next[1][0].oldLog);
  baseline.train();
  for(let i=2;i<10;i++){
    for(const r of runs) r.train();
    baseline.train();
  }
  assert.deepEqual(baseline.params,runs[0].params);
  assert.deepEqual(baseline.critic.params,runs[0].critic.params);
  assert.deepEqual(initial[0].params,first.old.params);
  assert.deepEqual(runs.map(r=>r.state.step),[10,40,40,40,40]);
  assert.ok(runs.every(r=>r.steps===7680 && r.critic.rounds===10));
});

test("五种真实训练在相同采样量下复现多种子的闭环评估",()=>{
  for(const seed of [42,43]){
    const runs=training.trainingSet(seed);
    for(let k=0;k<100;k++) for(const r of runs) r.train();
    const results=training.measureTraining(runs);
    assert.ok(results.every(r=>r.steps===76800 && Number.isFinite(r.kl) && r.result.failed===0));
    assert.deepEqual(results.map(r=>r.result.settled),seed===42?[1,1,1,1,1]:[1,0,0,1,1]);
    close(results[3].result.meanReturn,seed===42?-6.1373:-6.6793,.0001);
  }
});
