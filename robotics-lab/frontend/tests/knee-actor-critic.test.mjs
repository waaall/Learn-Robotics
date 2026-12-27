// 第 10 课数值复核：固定后续噪声、价值梯度、终止语义与三种真实训练。
import assert from "node:assert/strict";
import test, { after } from "node:test";
import { loadFrontendModule } from "./helpers/frontend-module.mjs";

const modules = await Promise.all(["model","policyGradient","branches","critic","actorCritic","policyEvaluation"]
  .map(n=>loadFrontendModule("/src/knee/"+n+".ts")));
after(()=>Promise.all(modules.map(m=>m.close())));
const [model,policy,branch,value,ac,evaluation] = modules.map(m=>m.module);
const { PolicyTrainer, addGradient } = policy;
const { gamma, seed } = policy.policyDefaults;
const batch = new PolicyTrainer().sample();
const path = batch.trajectories[0][0], row = path[7];
const close = (a,b,tol=1e-8)=>assert.ok(Math.abs(a-b)<tol,a+" 和 "+b+" 不一致");

test("分支按同一状态抽样，分片不改变前缀，替换动作不改变策略组",()=>{
  const run = (n,torque=row.frame.torque)=> {
    const sim = new branch.Branches(batch.before,row,gamma,torque);
    for(const size of n) sim.advance(size);
    return sim.result();
  };
  const ref=run([100]);
  assert.deepEqual(run([1,9,90]),ref);
  const changed=run([100],model.torques[2]);
  assert.deepEqual(changed.v,ref.v);
  close(changed.a.mean,ref.curve[2]);
  const full=run([4096]);
  assert.deepEqual(full.v.values.slice(0,100),ref.v.values);
  close(full.v.mean,-42.1871,.0001);
  close(full.q.mean,-51.8908,.0001);
  close(full.a.mean,full.q.mean-full.v.mean);
  close(full.a.se,.09551,.00001);
  assert.ok(row.future-row.base>0 && full.a.mean<0);
  assert.equal(branch.summarize([1]).se,null);
  close(branch.summarize([1,3]).se,1);
});

test("有限任务最后一步及越界均保留奖励、清除自举，后继偏差只影响普通转移",()=>{
  const p = new value.Critic(seed,gamma).params;
  const end = path.at(-1);
  const failure = model.step(model.initial(model.knee.maxQ,1),model.knee.limit,2);
  assert.ok(failure.terminated && end.frame.truncated);
  for(const item of [end,{...row,frame:failure}]){
    const out=value.label(item,p,gamma,99);
    assert.equal(out.mask,0);
    assert.equal(out.next,0);
    assert.equal(out.td,item.frame.reward);
  }
  const sim=new branch.Branches(batch.before,end,gamma);
  sim.advance(10);
  close(sim.result().q.mean,end.frame.reward);
  const y=value.label(row,p,gamma);
  close(value.label(row,p,gamma,3).delta-y.delta,3*gamma);
  close(value.features(row.frame.before,8).at(-1),.93);
  close(value.features(row.frame.before,100).at(-1),.01);
});

test("单训与验证数据独立，两个目标共用初始参数，单项梯度与差分一致",()=>{
  const saved = batch.before.slice();
  const frozen=new ac.FrozenExperiment(batch,seed,gamma);
  assert.notEqual(frozen.training[0].frame.before.q,frozen.validation[0].frame.before.q);
  assert.deepEqual(frozen.models.mc.params,frozen.models.td.params);
  const p=frozen.models.mc.params, target=value.label(row,p,gamma);
  for(const y of [row.future,target.td]){
    for(const unit of [0,4,7,31]){
      const out=value.inspectValue(row,p,y,unit);
      const {v,w}=value.valueIndex(unit);
      close(out.g[v],out.dv,1e-6);
      close(out.g[w],out.dw,1e-6);
    }
  }
  const before=frozen.measure();
  frozen.train(100);
  close(before.mc,95.46781,.0001);
  close(frozen.measure().mc,27.56028,.0001);
  close(frozen.measure().td,27.76247,.0001);
  assert.deepEqual(saved,batch.before);
  assert.deepEqual(p,frozen.models.mc.params);
});

test("联合训练用同一首批和旧价值快照，按轨迹数与有效步数分别归一化",()=>{
  const runs=ac.comparison(seed);
  for(const run of runs){
    run.train();
    const {policy:p,value:v}=run.first;
    assert.deepEqual(p.before,batch.before);
    const rows=p.trajectories.flat(2);
    assert.deepEqual(rows.map(r=>r.u),batch.trajectories.flat(2).map(r=>r.u));
    if(!v){
      assert.deepEqual(p.gradient,batch.gradient);
      continue;
    }
    const g=new Float64Array(p.before.length);
    let error=0;
    for(const r of rows){
      const {frame:f}=r;
      const old=value.predict(v.before,value.features(f.before,f.step));
      const next=f.truncated||f.terminated?0:value.predict(v.before,value.features(f.after,f.step+1));
      const score=(run.mode==="td"?f.reward+gamma*next:r.future)-old;
      error-=score;
      close(r.weight,gamma**(f.step-1)*score);
      addGradient(g,r,p.count);
    }
    assert.deepEqual(g,p.gradient);
    close(v.gradient[value.valueIndex(0).bias],error/rows.length);
    assert.notDeepEqual(v.after,v.before);
    assert.notDeepEqual(p.after,p.before);
  }
  assert.deepEqual(runs[1].first.value.before,runs[2].first.value.before);
  assert.notDeepEqual(runs[1].first.value.after,runs[2].first.value.after);
  assert.notDeepEqual(runs[1].first.policy.after,runs[2].first.policy.after);
});

test("三种策略独立续训，原方法逐项复现第 09 课，冻结评估不再读取 Critic",()=>{
  const runs=ac.comparison(seed), reference=new PolicyTrainer();
  const start=ac.checkpoint(runs);
  const saved=start.map(r=>r.params.slice());
  for(let i=0;i<10;i++) for(const r of runs) r.train();
  reference.train(10);
  assert.deepEqual(runs[0].policy.params,reference.params);
  assert.deepEqual(start.map(r=>r.params),saved);
  const records=ac.checkpoint(runs);
  assert.equal(records[2].steps,31770);
  assert.equal(records[1].steps,32000);
  assert.deepEqual(records.map(r=>r.result.settled),[1,1,0]);
  for(const [i,r] of records.entries()){
    runs[i].critic?.params.fill(99);
    const replay=evaluation.policyTrials(()=>r.policy,false);
    close(replay.meanReturn,r.result.meanReturn);
    close(replay.rmse,r.result.rmse);
  }
});
