// 第 08 课：用真实膝关节交互验证抽样、单动作更新、同步时序和闭环评估隔离。
import test, { after } from "node:test";
import assert from "node:assert/strict";
import { loadFrontendModule } from "./helpers/frontend-module.mjs";

const modules = await Promise.all(["model","training","valueNet","dqn","dqnEvaluation"].map(name =>
  loadFrontendModule(`/src/knee/${name}.ts`)));
after(() => Promise.all(modules.map(m=>m.close())));
const [model, training, network, lab, assessment] = modules.map(m=>m.module);
const { torques, initial, knee } = model;
const { ValueNet, huber, parameterIndex } = network;
const { Dqn, Replay, dqnDefaults, tdTarget, inspectTD } = lab;
const { checkpoint, extraStarts, speedCounts } = assessment;
const close = (x,y,tol=1e-10) => assert.ok(Math.abs(x-y)<tol, `${x} 与 ${y} 不一致`);

test("经验池按写入顺序覆盖，支持有放回抽样", () => {
  const pool = new Replay(3);
  assert.throws(()=>pool.sample(1,()=>0), RangeError);
  for (let id=1;id<=8;id++) pool.add({id});
  assert.deepEqual(pool.rows.map(r=>r.id),[7,8,6]);
  assert.deepEqual(pool.sample(3,()=>.5).map(r=>r.id),[8,8,8]);
});

test("不同样本只直接更新各自执行列，Huber 约束输出导数且按批量取平均", () => {
  const net = new ValueNet();
  net.params.fill(0);
  const rows = [{state:initial(),action:0,target:-200},{state:initial(),action:3,target:.25}];
  close(huber(1),.5);
  close(huber(-200),199.5);
  close(net.fitActions(rows),(199.5+.5*.25**2)/2);
  const bias = a=>net.params[parameterIndex(net,a,0).c];
  // 第一次 Adam 更新的矩已做偏差校正。两项梯度分别为 1/2、−0.25/2。
  const update = g=>-net.options.lr*g/(Math.abs(g)+network.adam.eps);
  close(bias(0),update(.5),1e-14);
  close(bias(3),update(-.125),1e-14);
  assert.equal(bias(4),0);
  assert.equal(net.updates,1);
});

test("预热只采样，首次更新保留真实越界和截断前的后继状态", () => {
  const d = new Dqn();
  const first = d.online.params.slice();
  assert.notEqual(d.online.params,d.target.params);
  d.train(dqnDefaults.warmup-1);
  assert.deepEqual(d.online.params,first);
  assert.equal(d.online.updates,0);
  assert.equal(d.epsilon,1);
  d.interact();
  assert.equal(d.online.updates,1);
  assert.notDeepEqual(d.online.params,first);
  assert.deepEqual(d.target.params,first);
  assert.equal(d.batch.length,dqnDefaults.batch);
  const info = d.latest.detail;
  assert.equal(info.row.id,130);
  assert.equal(torques[info.row.action],-2);
  assert.equal(info.y.toFixed(5),"0.37879");
  close(info.y,info.row.frame.reward+d.config.gamma*Math.max(...info.next));
  close(info.delta,info.y-info.q[info.row.action]);
  close(d.latest.after,d.online.forward(info.row.frame.before).scores[info.row.action]);
  assert.ok(d.terminal.frame.terminated && d.cutoff.frame.truncated);
  const last = d.cutoff.frame;
  assert.equal(last.step,knee.steps);
  assert.notDeepEqual(last.after,d.pool.rows[d.cutoff.id].frame.before);
  assert.equal(tdTarget(d.terminal.frame,d.config.gamma,1000),d.terminal.frame.reward);
  const cut = inspectTD(d.cutoff,d.online,d.target,d.config.gamma);
  close(cut.y,last.reward+d.config.gamma*Math.max(...d.target.forward(last.after).scores));
  assert.equal(cut.y.toFixed(5),"-12.84741");
});

test("首次硬同步只改变目标，固定首批与在线估值保持不变", () => {
  const d = new Dqn();
  d.train(909);
  assert.equal(d.online.updates,199);
  assert.equal(d.syncs.length,0);
  const initialTarget = d.target.params.slice();
  d.interact();
  const event = d.syncs[0];
  assert.equal(event.step,910);
  assert.equal(event.update,200);
  assert.deepEqual(event.before.q,event.after.q);
  assert.deepEqual(d.online.params,d.target.params);
  assert.notDeepEqual(d.target.params,initialTarget);
  assert.equal(event.oldLoss.toFixed(5),"13.33927");
  assert.equal(event.newLoss.toFixed(5),"17.21111");
  assert.ok(event.before.delta>0 && event.after.delta<0);
  const fixed = d.probe.slice();
  d.train(400);
  assert.deepEqual(d.probe,fixed);
  assert.equal(d.syncs.length,2);
  close(d.syncs[1].before.y,event.after.y);
});

test("评估、查看历史及暂停不改变训练的抽样序列和参数", () => {
  const d = new Dqn({...dqnDefaults,sync:50,capacity:2048});
  d.train(700);
  const saved = checkpoint(d);
  const frozen = training.evaluate(saved.policy,true,undefined,undefined,extraStarts);
  inspectTD(d.last,d.online,d.target,d.config.gamma);
  d.train(2300);
  const plain = new Dqn(d.config);
  plain.train(3000);
  assert.deepEqual(d.online.params,plain.online.params);
  assert.deepEqual(d.target.params,plain.target.params);
  assert.deepEqual(d.batch,plain.batch);
  assert.equal(d.syncs.length,Math.floor(d.online.updates/d.config.sync));
  assert.deepEqual(training.evaluate(saved.policy,true,undefined,undefined,extraStarts),frozen);
  assert.deepEqual(training.evaluate(saved.policy),saved.result);
  assert.equal(d.pool.rows.length,d.config.capacity);
  const counts = speedCounts(d.pool.rows);
  assert.equal(counts.positive+counts.negative+counts.slow,counts.near);
  assert.ok(counts.near<=counts.size);
});

test("五万步训练降低闭环角度误差，动作变化惩罚对停稳与抗扰动的影响不同", () => {
  const d = new Dqn();
  const start = checkpoint(d);
  d.train(50000);
  assert.equal(d.online.updates,24745);
  assert.equal(d.syncs.length,123);
  close(d.epsilon,d.config.floor);
  const original = checkpoint(d);
  assert.ok(original.result.rmse < start.result.rmse/5);
  assert.equal(original.result.settled,3/8);
  assert.equal(original.result.failed,0);
  const adjusted = new Dqn({...dqnDefaults,change:1});
  adjusted.train(d.steps);
  const modified = checkpoint(adjusted);
  assert.equal(modified.result.settled,7/8);
  assert.equal(training.evaluate(modified.policy,true).settled,0);
  assert.equal(training.evaluate(modified.policy,false,undefined,undefined,extraStarts).settled,37/64);
});
