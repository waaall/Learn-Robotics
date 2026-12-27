// 第 11 课：以真实轨迹和短序列独立复算，覆盖端点、故障传播和训练连续性。
import assert from "node:assert/strict";
import test, {after} from "node:test";
import {loadFrontendModule} from "./helpers/frontend-module.mjs";

const modules=await Promise.all(["gae","gaeProbe","gaeBuffer","gaeTraining","actorCritic","gaussian","critic"]
  .map(n=>loadFrontendModule("/src/knee/"+n+".ts")));
after(()=>Promise.all(modules.map(m=>m.close())));
const [math,probe,buff,training,ac,gaussian,critic]=modules.map(m=>m.module);
const data=probe.referenceData(), p=data.snapshots.at(-1), gamma=data.gamma, l=.95;
const close=(a,b,tol=1e-9)=>assert.ok(Math.abs(a-b)<tol,a+" 和 "+b+" 不一致");
const seq=data.path.slice(6).map((r,i,path)=>math.signal(r.frame,p,i+1<path.length));
const grid=new buff.RolloutBuffer(42,gamma,4,buff.demoStarts()).collect(data.params,8);

test("多步回报逐项抵消，有限混合、直接求和和逆推一致，末项接收余量",()=>{
  const example=math.expansion(seq.slice(0,5),gamma,.8);
  example.terms.forEach((s,i)=>close(s.weight,[.2,.16,.128,.1024,.4096][i]));
  [4.769850,-7.153962,.919172].forEach((v,i)=>close(example.terms[i].nStep,v,1e-6));
  for (const n of [1,2,3,5,24,seq.length]) for(const lambda of [...math.lambdas,.999999]) {
    const exp=math.expansion(seq.slice(0,n),gamma,lambda);
    close(exp.terms.reduce((s,v)=>s+v.weight,0),1);
    close(exp.mixture,exp.weighted);
    close(exp.mixture,exp.reverse[0].advantage);
    if(lambda===0) close(exp.mixture,example.terms[0].delta);
    if(lambda===1){
      const sum=seq.slice(0,n).reduce((s,v,k)=>s+gamma**k*v.reward,0);
      close(exp.reverse[0].target,sum+gamma**n*seq[n-1].next);
      if(n===seq.length) close(exp.reverse[0].target,data.path[6].future);
    }
  }
  assert.throws(()=>math.reverseGAE(seq,gamma,1.1),RangeError);
  assert.throws(()=>math.expansion([...seq,seq[0]],gamma,l),RangeError);
});

test("固定首步重复采样与配对参考互相独立，按 N 分解经验均方误差",()=>{
  const {pairs,scores}=probe.probe(data,6,2);
  scores.advance(512);pairs.advance(4096);scores.advance(512);
  const a=pairs.result().a;
  close(a.mean,3.419723,1e-6);close(a.se,.087831,1e-6);
  const rows=scores.result(a.mean);
  for(const r of rows) {
    close(r.variance+r.bias**2,r.mse);
    close(r.variance,r.sd**2*1023/1024);
  }
  close(rows[0].sd,0);
  close(rows[3].mean,7.640924,1e-6);
  close(rows[3].mse,143.172078,1e-6);
  const end=new probe.RepeatedScores(data.path.at(-1),data.params,p,gamma);
  end.advance(5);
  for(const r of end.result(0)) close(r.mean,math.residual(seq.at(-1),gamma));
});

test("重置前后状态、时间上限与提前切段分开处理，采集保存旧对数密度",()=>{
  const s=buff.scoreBuffer(grid,p,gamma,l);
  assert.ok(grid[1][1].row.frame.terminated && grid[4][2].row.frame.truncated && grid[3][3].timeout);
  for(const [i,j,b,c] of [[0,0,true,true],[1,1,false,false],[4,2,false,false],[3,3,true,false],[7,0,true,false]]) {
    assert.equal(s[i][j].bootstrap,b);assert.equal(s[i][j].carry,c);
    if(!b) close(s[i][j].target,s[i][j].reward);
  }
  const cell=grid[3][3], {frame:f,u,output}=cell.row;
  assert.notDeepEqual(f.after,cell.reset);
  assert.deepEqual(grid[4][3].row.frame.before,cell.reset);
  close(cell.oldLog,gaussian.logDensity(u,output.mu,output.sigma));
  close(s[3][3].target,f.reward+gamma*critic.predict(p,critic.features(f.after,5)));
  const seg=buff.scoreBuffer(grid,p,gamma,1);
  close(seg[0][0].target,grid.reduce((a,r,i)=>a+gamma**i*r[0].row.frame.reward,0)+gamma**8*seg[7][0].next);
});

test("奖励修改只传至同列同回合的过去，五种故障均可观测且不改原始数据",()=>{
  const run=(fault,edit)=>buff.scoreBuffer(grid,p,gamma,l,fault,edit,data.updated);
  const original=run("none");
  const edit={t:4,env:3,offset:5};
  const adjusted=run("none",edit), later=run("none",{t:6,env:3,offset:5});
  original.forEach((line,i)=>line.forEach(({advantage:a},j)=>{
    close(adjusted[i][j].advantage-a,i===4&&j===3?5:0);
    close(later[i][j].advantage-a,i>=4&&i<=6&&j===3?5*(gamma*l)**(6-i):0);
  }));
  close(run("leak",edit)[3][3].advantage-run("leak")[3][3].advantage,4.37);
  close(run("flat",edit)[4][2].advantage-run("flat")[4][2].advantage,0);
  const across={...edit,t:5};
  close(run("flat",across)[5][2].advantage-run("flat")[5][2].advantage,4.37);
  for(const fault of ["zero","reset","updated"]) assert.notEqual(run(fault)[3][3].target,original[3][3].target);
  assert.deepEqual(run("none"),original);
});

test("完整轨迹两端逐轮复现第 10 课的 Actor 与 Critic，含提前失败批次",()=>{
  for(const [lambda,mode] of [[0,"td"],[1,"mc"]]){
    const gae=new training.GaeTrainer(lambda), ref=new ac.JointTrainer(mode);
    for(let i=0;i<10;i++){
      const u=gae.train();ref.train();
      assert.deepEqual(gae.params,ref.policy.params);
      assert.deepEqual(gae.critic.params,ref.critic.params);
      assert.equal(gae.steps,ref.policy.steps);
      assert.deepEqual(u.gradient,ref.last.policy.gradient);
      assert.equal(u.starts.length,training.environmentCount);
    }
    if(!lambda) assert.equal(gae.steps,31770);
  }
});

test("定长采集跨批保留状态和任务时钟，五组初始动作一致且独立更新",()=>{
  const runs=training.gaeComparison(42,8), initial=training.snapshot(runs);
  const traces=runs.map(r=>r.train());
  for(const t of traces) assert.deepEqual(t.starts.map(r=>r.row.u),traces[0].starts.map(r=>r.row.u));
  assert.notDeepEqual(traces[0].gradient,traces[3].gradient);
  const collector=new buff.RolloutBuffer(142,gamma,training.environmentCount);
  const old=collector.collect(initial[0].params,8);
  for(const [i,r] of runs.entries()){
    const second=r.train();
    assert.equal(second.round,2);
    assert.equal(r.steps,2*8*training.environmentCount);
    assert.equal(second.starts[0].row.frame.step,9);
    assert.deepEqual(second.starts[0].row.frame.before,old[7][0].row.frame.after);
    close(second.starts[0].row.discount,gamma**8);
    assert.deepEqual(initial[i].params,traces[i].before);
    assert.notDeepEqual(r.params,traces[i].after);
  }
});
