// 第 09 课评估：检查点、随机轨迹与多轮续训相互隔离，表格读数可由回放复算。
import assert from "node:assert/strict";
import test, { after } from "node:test";
import { loadFrontendModule } from "./helpers/frontend-module.mjs";

const loaded = await Promise.all(["model","training","gaussian","policyGradient","policyEvaluation"]
  .map(name => loadFrontendModule(`/src/knee/${name}.ts`)));
after(() => Promise.all(loaded.map(m => m.close())));
const [model, train, gaussian, gradient, assessment] = loaded.map(m => m.module);
const { cases, evaluate, random } = train;
const { assessmentNoise, assessmentSeed, frozenPolicy, policyRecord, policyTrials } = assessment;
const { PolicyTrainer } = gradient;

test("检查点冻结参数，确定性策略的回放和评估使用相同计分", () => {
  const trainer = new PolicyTrainer();
  const initial = policyRecord(trainer);
  const before = model.rollout(initial.policy);
  assert.notEqual(initial.params, trainer.params);
  assert.notEqual(initial.config, trainer.config);
  assert.ok(Math.abs(initial.startSigma-trainer.config.sigma) < 1e-12);
  trainer.train(2);
  assert.notDeepEqual(trainer.params, initial.params);
  assert.deepEqual(model.rollout(initial.policy), before);
  const saved = policyRecord(trainer);
  for (const record of [initial, saved]) {
    for (const disturbed of [false, true]) {
      const trials = policyTrials(() => record.policy, disturbed);
      const expected = evaluate(record.policy, disturbed);
      assert.equal(trials.rmse, expected.rmse);
      assert.equal(trials.meanReturn, expected.meanReturn);
      assert.equal(trials.failed, expected.failed * cases.length);
      assert.equal(trials.settled, expected.settled * cases.length);
      if (!disturbed) assert.deepEqual(record.result, expected);
      for (const frames of trials.runs) {
        for (const f of frames) {
          const { mu } = gaussian.actor(record.params, f.before);
          assert.equal(f.torque, model.knee.limit*Math.tanh(mu));
        }
      }
    }
  }
});

test("各初态的评估噪声独立复现，切换扰动和查看冻结记录不改变续训", () => {
  const trainer = new PolicyTrainer();
  trainer.train(1);
  const record = policyRecord(trainer);
  const sampled = i => frozenPolicy(record.params, assessmentNoise(i));
  const result = policyTrials(sampled, true);
  const limit = model.knee.limit * 0.95;
  let near = 0;
  // 逆序单独复算。每个初态重新生成自己的噪声，不继承上一轨迹结束时的随机状态。
  for (let i = cases.length - 1; i >= 0; i--) {
    const draw = random(assessmentSeed+i);
    const single = model.rollout(s => {
      const { mu, sigma } = gaussian.actor(record.params, s);
      return model.knee.limit * Math.tanh(mu + sigma * gaussian.normal(draw));
    }, cases[i], model.weights, true);
    assert.deepEqual(result.runs[i], single);
    near += single.filter(f => Math.abs(f.torque) >= limit).length / single.length;
  }
  assert.ok(Math.abs(result.near - near/cases.length)<1e-12);
  assert.notDeepEqual(result.runs[0], model.rollout(record.policy));
  const plain = policyTrials(sampled, false);
  for (let i=0; i<cases.length; i++) {
    assert.deepEqual(plain.runs[i].slice(0, model.pulse.start), result.runs[i].slice(0, model.pulse.start));
  }
  trainer.train(2);
  const control = new PolicyTrainer();
  control.train(3);
  assert.equal(trainer.steps, control.steps);
  assert.deepEqual(trainer.params, control.params);
  assert.deepEqual(policyTrials(sampled, true), result);
});
