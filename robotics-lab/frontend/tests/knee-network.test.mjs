// 第 06 课：在浏览器模块上核验分支回报、梯度与固定训练记录。
import test, { after } from "node:test";
import assert from "node:assert/strict";
import { loadFrontendModule } from "./helpers/frontend-module.mjs";

const modules = await Promise.all(["model", "training", "valueSamples", "valueNet"].map(name =>
  loadFrontendModule(`/src/knee/${name}.ts`)));
after(() => Promise.all(modules.map(m => m.close())));
const [model, training, samples, network] = modules.map(m => m.module);
const { knee, step, initial, rollout, torques } = model;
const { Trainer, defaults, evaluate } = training;
const { makeDataset, targets, sampling, branch } = samples;
const { ValueNet, encode, best, netDefaults } = network;
const reference = new Trainer();
reference.train(10000);
const policy = reference.policy();
const data = makeDataset(policy);
const trace = rollout(policy);

test("训练和验证按状态隔离，首步分支复现相同的后续策略，越界后不累加", () => {
  const all = [...data.train, ...data.validation];
  const states = new Set(all.map(row => JSON.stringify(row.state)));
  assert.equal(states.size, sampling.train + sampling.validation);
  for (const i of [86, 88]) {
    const s = trace[i].before;
    assert.ok(!states.has(JSON.stringify(s)));
    const labels = targets(s, policy);
    assert.equal(torques[best(labels)], i === 86 ? 0 : 2);
    // 独立从首步后的状态开始回放，检查折扣次序和续行长度。
    for (const [a, torque] of torques.entries()) {
      const first = step(s, torque);
      const rest = rollout(policy, first.after).slice(0, sampling.horizon - 1);
      const expected = rest.reduce((sum, f, j) => sum + f.reward * defaults.gamma ** (j + 1), first.reward);
      assert.ok(Math.abs(expected - labels[a]) < 1e-10);
    }
  }
  const failure = initial(knee.maxQ, 2);
  const rows = branch(failure, knee.limit, policy);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].total, step(failure, knee.limit).reward);
  assert.ok(rows[0].total <= -knee.failure);
});

test("逐项读数与前向输出一致，漏缩放只改变速度输入", () => {
  const net = new ValueNet();
  const s = trace[86].before;
  const { x, h, scores } = net.forward(s);
  assert.deepEqual(encode(s, true), [x[0], x[1] * knee.speedScale, x[2]]);
  assert.equal(net.params.length, 425);
  h.forEach((v, j) => {
    const { weights, bias } = net.unit(j);
    assert.equal(v, Math.max(0, weights.reduce((sum, w, i) => sum + x[i] * w, bias)));
  });
  scores.forEach((v, a) => {
    const { terms, bias } = net.output(a, h);
    assert.equal(v, terms.reduce((sum, value) => sum + value, bias));
  });
});

test("默认损失及按行缩放的两层梯度均与中心差分一致", () => {
  const rows = data.train.slice(0, 5);
  for (const weighted of [false, true]) {
    const net = new ValueNet({ ...netDefaults, width: 5, weighted });
    const g = net.gradient(rows);
    const eps = 1e-6;
    for (const [i, v] of net.params.entries()) {
      net.params[i] = v + eps;
      const plus = net.measure(rows).loss;
      net.params[i] = v - eps;
      const minus = net.measure(rows).loss;
      net.params[i] = v;
      assert.ok(Math.abs(g[i] - (plus - minus) / (2 * eps)) < 1e-6, `参数 ${i}`);
    }
  }
});

test("首轮优化降低整体损失，但训练样本 1 的零力矩残差增大", () => {
  const net = new ValueNet();
  const sample = data.train[0];
  const zero = torques.indexOf(0);
  const residual = () => net.forward(sample.state).scores[zero] - sample.target[zero];
  const initialLoss = net.measure(data.train).loss;
  assert.equal(sample.target[zero].toFixed(5), "-0.09443");
  assert.equal(residual().toFixed(5), "0.74803");
  net.epoch(data.train);
  assert.ok(net.measure(data.train).loss < initialLoss);
  assert.equal(residual().toFixed(5), "-1.17299");
  assert.deepEqual(sample.target, targets(sample.state, policy));
});

test("验证误差下降时闭环停稳率可能降低，推理对照不改变续训结果", () => {
  const net = new ValueNet(), control = new ValueNet();
  for (let i = 0; i < 10; i++) net.epoch(data.train);
  assert.equal(net.updates, 320);
  const early = net.measure(data.validation);
  assert.equal(early.rmse.toFixed(3), "4.812");
  assert.equal(evaluate(net.policy()).settled, 5 / 8);
  assert.equal(evaluate(net.policy(true)).settled, 1 / 8);
  for (let i = 0; i < 40; i++) net.epoch(data.train);
  const late = net.measure(data.validation);
  assert.equal(late.rmse.toFixed(3), "3.286");
  assert.ok(late.agreement < early.agreement);
  assert.equal(evaluate(net.policy()).settled, 0);
  for (let i = 0; i < 50; i++) control.epoch(data.train);
  assert.deepEqual(net.params, control.params);
});
