// 使用正式浏览器模块复算膝关节运动、奖励、价值更新与冻结评估。
import test, { after } from "node:test";
import assert from "node:assert/strict";
import { loadFrontendModule } from "./helpers/frontend-module.mjs";

const model = await loadFrontendModule("/src/knee/model.ts");
const training = await loadFrontendModule("/src/knee/training.ts");
after(async () => Promise.all([model.close(), training.close()]));
const { acceleration, initial, knee, metrics, examples, period, pulse, rescore,
  returns, rollout, step, torques, weights } = model.module;
const { defaults, Trainer, cases, evaluate, baseline, continuous, resetRange } = training.module;
const near = (value, expected, tol = 1e-10) =>
  assert.ok(Math.abs(value - expected) < tol, `${value} 与 ${expected} 的偏差超过 ${tol}`);

test("重力矩、力矩限幅与保持决策周期的积分对照", () => {
  const state = initial(knee.goal);
  near(acceleration(state, 0), -16.35);
  near(acceleration(state, 2), (2 - 1.962) / knee.inertia);
  near(acceleration(state, 2, -2), acceleration(state, 0));
  const a = step(state, 0);
  const b = step(state, 0, 0, weights, 0, 2 * knee.substeps);
  assert.ok(a.after.dq < 0);
  near(a.after.q, b.after.q, 0.0002);
  near(a.after.dq, b.after.dq, 0.001);
  assert.deepEqual(state, initial(knee.goal));
  assert.ok(step(initial(0.4, 1), 2).after.q > 0.4);
  assert.ok(step(initial(0.4, -1), 2).after.q < 0.4);
  assert.equal(step(state, 100).torque, knee.limit);
  assert.equal(step(state, -100).after.prev, -knee.limit);
});

test("四项代价、记录回报与重计分引起的轨迹排序变化", () => {
  const [fast, smooth, still] = examples.map(e => rollout(e.policy));
  const { after, before, torque, cost } = fast[4];
  near(cost.position, weights.position * ((after.q - knee.goal) / knee.angleScale) ** 2);
  near(cost.speed, weights.speed * (after.dq / knee.speedScale) ** 2);
  near(cost.effort, weights.effort * (torque / knee.limit) ** 2);
  near(cost.change, weights.change * ((torque - before.prev) / knee.limit) ** 2);
  const gamma = defaults.gamma;
  const total = frames => returns(frames, gamma)[0];
  near(total(fast), fast.reduce((g, f, i) => g + gamma ** i * f.reward, 0));
  near(returns(fast, 0)[0], fast[0].reward);
  const positionOnly = frames => rescore(frames, { position: 1, speed: 0, effort: 0, change: 0 });
  assert.deepEqual(positionOnly(fast).map(f => f.after), fast.map(f => f.after));
  assert.ok(total(positionOnly(fast)) > total(positionOnly(smooth)));
  assert.ok(total(fast) < total(smooth));
  assert.ok(metrics(fast).first < metrics(smooth).first);
  assert.ok(metrics(fast).settling > metrics(smooth).settling);
  assert.equal(metrics(still).first, null);
  assert.equal(metrics(still).settled, false);
});

test("越界终止优先于截断；失败代价独立于普通奖励分项", () => {
  const last = knee.steps - 1;
  const cutoff = step(initial(), 0, last);
  assert.ok(cutoff.truncated && !cutoff.terminated);
  const fail = step(initial(knee.maxQ, 1), knee.limit, last);
  assert.ok(fail.terminated && !fail.truncated);
  const zero = { position: 0, speed: 0, effort: 0, change: 0 };
  near(rescore([fail], zero)[0].reward, -knee.failure);
  const frames = rollout(() => knee.limit);
  assert.ok(frames.length < knee.steps && frames.at(-1).terminated);
  assert.equal(metrics(frames).failed, true);
});

test("从全零表更新一格，速度和上一动作分别进入状态索引", () => {
  const trainer = new Trainer();
  const zeros = torques.map(() => 0);
  assert.deepEqual(trainer.values(initial()), zeros);
  const u = trainer.learn();
  const { frame, action } = u;
  assert.equal(frame.torque, torques[action]);
  assert.equal(trainer.updates, 1);
  assert.equal(trainer.episodes, 0);
  assert.equal(u.future, 0);
  near(u.value, defaults.alpha * frame.reward);
  assert.deepEqual(trainer.visits(frame.before), torques.map((_, i) => +(i === action)));
  assert.deepEqual(trainer.values({ ...frame.before, prev: 2 }), zeros);
  assert.deepEqual(trainer.values(initial(0, -1)), zeros);
});

test("训练目标仅对真正终止的样本清除后继估值", () => {
  const trainer = new Trainer();
  let terminated = false, bootstrapped = false;
  for (let i = 0; i < 20000 && !(terminated && bootstrapped); i++) {
    const u = trainer.learn();
    if (u.frame.terminated) {
      terminated = true;
      assert.equal(u.future, 0);
      assert.equal(u.target, u.frame.reward);
    }
    if (u.frame.truncated && u.future !== 0) {
      bootstrapped = true;
      near(u.target, u.frame.reward + defaults.gamma * u.future);
      near(u.delta, u.target - u.old);
      near(u.value, u.old + defaults.alpha * u.delta);
    }
  }
  assert.ok(terminated && bootstrapped);
});

test("冻结策略不受后续更新影响；评估不改变训练或其他轨迹的随机序列", () => {
  const trainer = new Trainer();
  const frozen = trainer.policy();
  const before = rollout(frozen);
  trainer.train(10);
  evaluate(trainer.policy());
  trainer.train(30);
  const reference = new Trainer();
  reference.train(40);
  assert.deepEqual(trainer.last, reference.last);
  assert.deepEqual(rollout(frozen), before);
  const sample = trainer.policy();
  const expected = evaluate(sample);
  const individual = cases.map(s => rollout(trainer.policy(), s));
  near(expected.meanReturn, individual.reduce((sum, rows) =>
    sum + returns(rows, defaults.gamma)[0], 0) / cases.length);
  near(evaluate(sample, false, weights, 0).meanReturn,
    individual.reduce((sum, rows) => sum + rows[0].reward, 0) / cases.length);
  const visits = trainer.visits(initial());
  evaluate(sample, true);
  assert.deepEqual(trainer.visits(initial()), visits);
  assert.deepEqual(evaluate(sample), expected);
});

test("量化与连续 PD 共享限幅，外力仅作用于指定采样区间", () => {
  for (const policy of [baseline, continuous]) {
    const frames = rollout(policy, initial(), weights, true);
    assert.equal(frames.length, knee.steps);
    assert.ok(frames.every(f => Math.abs(f.torque) <= knee.limit));
    assert.equal(frames.every(f => torques.includes(f.torque)), policy === baseline);
    const active = frames.filter(f => f.external !== 0);
    assert.equal(active.length, pulse.steps);
    near((active[0].step - 1) * period, 0.9);
    near(active.at(-1).step * period, 0.96);
    assert.ok(active.every(f => f.external === pulse.torque));
  }
});

test("固定回合数下从零训练，多种子冻结评估优于初始表", () => {
  const before = evaluate(new Trainer().policy());
  const runs = Array.from({ length: 3 }, (_, i) => {
    const trainer = new Trainer({ ...defaults, seed: defaults.seed + i });
    trainer.train(5000);
    assert.equal(trainer.episodes, 5000);
    assert.ok(trainer.updates <= knee.steps * 5000);
    return evaluate(trainer.policy());
  });
  // 分箱和有限训练可能导致种子间差异，不要求单次演示达到相同精度。
  for (const result of runs) {
    assert.ok(result.meanReturn > before.meanReturn);
    assert.ok(result.rmse < before.rmse * 0.5);
    assert.ok(result.failed < before.failed);
  }
  assert.ok(runs.reduce((s, r) => s + r.settled, 0) / runs.length >= 0.5);
});

test("固定采样预算下对额外初态进行有扰动和无扰动评估", () => {
  // 取各区间中点，不复用页面的八组对照初态；测试初态不参与更新。
  const angles = 12, speeds = 8;
  const starts = Array.from({ length: angles * speeds }, (_, i) => initial(
    resetRange.maxAngle * ((i % angles) + 0.5) / angles,
    2 * resetRange.maxSpeed * (Math.floor(i / angles) + 0.5) / speeds - resetRange.maxSpeed,
  ));
  function check(name, policy, disturbance) {
    const rows = starts.map(start => metrics(rollout(policy, start, weights, disturbance)));
    const stats = {
      name, disturbance,
      settled: rows.filter(row => row.settled).length,
      failed: rows.filter(row => row.failed).length,
      rmse: rows.reduce((sum, row) => sum + row.rmse, 0) / rows.length,
    };
    if (process.env.KNEE_REPORT) console.log(JSON.stringify(stats));
    assert.equal(stats.failed, 0);
    assert.ok(stats.rmse < 0.1);
  }
  const strategies = [["量化 PD", baseline], ["连续 PD", continuous]];
  for (const seed of [67, 68, 69]) {
    const trainer = new Trainer({ ...defaults, seed });
    for (let step = 0; step < 500_000; step++) trainer.learn();
    strategies.push(["Q " + seed, trainer.policy()]);
  }
  for (const [name, policy] of strategies) {
    check(name, policy, false);
    check(name, policy, true);
  }
});
