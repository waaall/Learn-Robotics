// 第 07 课：检查单项反传、逐批梯度归一化与第 06 课训练结果的一致性。
import test, { after } from "node:test";
import assert from "node:assert/strict";
import { loadFrontendModule } from "./helpers/frontend-module.mjs";

const modules = await Promise.all(["model", "training", "valueSamples", "valueNet", "backprop"].map(name =>
  loadFrontendModule(`/src/knee/${name}.ts`)));
after(() => Promise.all(modules.map(m => m.close())));
const [model, training, samples, network, lab] = modules.map(m => m.module);
const { torques, torqueIndex } = model;
const { ValueNet, adam, parameterIndex } = network;
const { traceEpoch, continueTraining, watch, batchDetail, inspectUnit, descent } = lab;
const teacher = new training.Trainer();
teacher.train(10000);
const data = samples.makeDataset(teacher.policy());
const row = data.train[0], action = torqueIndex(0);
const trace = traceEpoch(data);
const start = trace.steps[0].before;
function close(a, b, tol=1e-10) {
  assert.ok(Math.abs(a-b) < tol, `${a} 与 ${b} 的差值超过容差`);
}

test("单项损失沿激活路径传递，跨 ReLU 折点的大扰动不能复现局部导数", () => {
  const p = inspectUnit(start, row, action, 2, 1, 1e-5);
  close(p.dc, p.error);
  close(p.dv, p.h * p.error);
  close(p.db, p.v * p.error);
  close(p.dw, p.db * p.x);
  close(p.dw, p.numeric);
  assert.equal(p.dw.toFixed(6), "-0.015957");
  const off = inspectUnit(start, row, action, 0, 1, 1e-5);
  assert.ok(off.z < 0 && off.dw === 0 && off.dv === 0 && off.numeric === 0);
  const wide = inspectUnit(start, row, action, 0, 1, 1);
  assert.ok(wide.kink && wide.numeric > 0 && wide.dw === 0);
});

test("批梯度等于逐状态逐档单项反传的平均，未选输出行无直接梯度", () => {
  const rows = trace.steps[7].rows;
  const g = start.gradient(rows).slice();
  const sum = new Float64Array(g.length);
  for (const sample of rows) for (let a=0; a<torques.length; a++) {
    const part = start.gradient([sample], a);
    const { c } = parameterIndex(start, a, 0);
    part.forEach((v,i) => {
      if (i >= start.hiddenSize && (i < c || i > c + start.width)) assert.equal(v, 0);
      sum[i] += v;
    });
  }
  g.forEach((v,i) => close(v, sum[i]/(rows.length*torques.length)));
});

test("固定特征时的精确步长规律与共享层造成的未选档变化", () => {
  const before = start.params.slice();
  const scale = start.forward(row.state).h.reduce((s,h)=>s+h*h,1);
  for (const scope of ["bias", "output"]) {
    const { errors, values } = descent(start, row, action, .5, scope, 5);
    const factor = 1-.5*(scope === "bias" ? 1 : scale);
    for (let i=1; i<errors.length; i++) {
      close(errors[i], errors[i-1]*factor);
      assert.equal(values[i][action+1], values[0][action+1]);
    }
  }
  const { values } = descent(start, row, action, .1, "all", 1);
  assert.notEqual(values[1][action+1], values[0][action+1]);
  assert.deepEqual(start.params, before);
});

test("首轮逐批记录复现偏置梯度、Adam 实际步长与预测分解", () => {
  assert.equal(trace.steps.length, 32);
  assert.equal(new Set(trace.steps.flatMap(step => step.rows)).size, data.train.length);
  const { errors, included } = watch(trace,row,action);
  assert.equal(included+1, 8);
  assert.equal(errors.findIndex(v=>v<0),13);
  assert.equal(errors.at(-1).toFixed(5),"-1.17299");
  for (const step of trace.steps) {
    const d = batchDetail(step,row,action);
    const otherErrors = step.rows.filter(s => s !== row)
      .map(s => step.before.forward(s.state).scores[action] - s.target[action]);
    close(d.others, otherErrors.reduce((s,v)=>s+v,0)/(step.rows.length*torques.length));
    close(d.own, step.update===8 ? d.error/(step.rows.length*torques.length) : 0);
    close(d.delta, -step.before.options.lr * d.m / (Math.sqrt(d.v)+adam.eps));
    close(d.delta + d.output + d.hidden, d.next - d.error);
  }
  const last = batchDetail(trace.steps.at(-1),row,action);
  assert.ok(last.nextLoss < last.loss && Math.abs(last.next) > Math.abs(last.error));
});

test("批次检查不改变后续随机顺序、优化器状态或闭环评估", () => {
  const trial = traceEpoch(data);
  const before = watch(trial,row,action);
  const plain = new ValueNet();
  for(let i=0;i<10;i++) plain.epoch(data.train);
  const ten = continueTraining(trial,10);
  assert.deepEqual(trial.net.params,plain.params);
  assert.equal(ten.control.settled,5/8);
  const fifty = continueTraining(trial,50);
  assert.ok(fifty.validation.rmse < ten.validation.rmse);
  assert.equal(fifty.control.settled,0);
  assert.deepEqual(watch(trial,row,action),before);
  const slow = traceEpoch(data,.001);
  assert.deepEqual(slow.steps[0].before.params,start.params);
  assert.deepEqual(slow.steps[0].rows,trial.steps[0].rows);
  assert.notDeepEqual(slow.steps[0].after.params,trial.steps[0].after.params);
});
