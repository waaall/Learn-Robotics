// 第 05 课数值回归：复现真实样本、核对分箱与访问统计，并验证重训预算。
import test, { after } from "node:test";
import assert from "node:assert/strict";
import { loadFrontendModule } from "./helpers/frontend-module.mjs";

const modules = await Promise.all(["model", "training", "bins", "coverage"].map(name =>
  loadFrontendModule(`/src/knee/${name}.ts`)));
after(() => Promise.all(modules.map(m => m.close())));
const [model, training, bins, analysis] = modules.map(m => m.module);
const { knee, torques, initial, weights } = model;
const { Trainer, defaults, evaluate } = training;
const { size, bin, grids, coarse, original, capacity, offset } = bins;
const { project, contrast, replay, cellOf, exampleCase, retrain } = analysis;

test("边缘阈值归属内侧，全部分箱索引不重叠且不越出表容量", () => {
  for (const grid of grids) {
    for (const axis of [grid.angle, grid.speed]) {
      assert.equal(bin(0, axis), axis.length);
      axis.forEach((value, i) => {
        assert.equal(bin(value, axis), axis.length + i);
        assert.equal(bin(-value, axis), axis.length - i);
        assert.equal(bin(value + 1e-6, axis), axis.length + i + 1);
        assert.equal(bin(-value - 1e-6, axis), axis.length - i - 1);
      });
    }
    const samples = edges => {
      const pos = edges.map(v => v + 1e-6);
      return [...pos.map(v => -v).reverse(), 0, ...pos];
    };
    const rows = new Set();
    for (const angle of samples(grid.angle)) {
      for (const dq of samples(grid.speed)) {
        for (const prev of torques) {
          const index = offset({ q: knee.goal + angle, dq, prev }, grid);
          assert.ok(index >= 0 && index < capacity(grid));
          rows.add(index);
        }
      }
    }
    assert.equal(rows.size * torques.length, capacity(grid));
  }
});

test("种子 42 的两步回放在粗网格合并，原表保留速度方向；回放不改变训练计数", () => {
  const trainer = new Trainer();
  trainer.train(10000);
  const trained = trainer.coverage();
  const records = replay({ trainer, options: defaults, w: weights, disturbance: false });
  const pair = contrast(records[exampleCase(records)]);
  assert.deepEqual(pair.map(frame => frame.step), [87, 89]);
  const [a, b] = pair;
  assert.deepEqual([a.before.prev, b.before.prev, a.torque, b.torque], [2, 2, 0, 4]);
  assert.notEqual(cellOf(a, original), cellOf(b, original));
  assert.equal(cellOf(a, coarse), cellOf(b, coarse));
  for (const grid of grids) {
    const view = project(records.flat(), grid, a.before.prev);
    assert.equal(view.samples, 508);
    assert.equal(view.hits.reduce((a, b) => a + b), view.samples);
    assert.equal(view.actions.reduce((a, b) => a + b), view.samples);
    assert.equal(view.seen, view.actions.filter(n => n > 0).length);
    assert.equal(view.ratio, view.seen / (size(grid.angle) * size(grid.speed) * torques.length));
  }
  assert.deepEqual(trainer.coverage(), trained);
  assert.equal(trainer.updates, 995771);
});

test("重复记录只增加计数，上一动作不同时从切片排除", () => {
  const a = model.step(initial(), 2);
  const b = model.step(initial(), 0);
  const c = model.step(a.after, 2);
  const p = project([a, b, a, c], original, 0);
  assert.equal(p.samples, 3);
  assert.equal(p.hits[cellOf(a, original)], 3);
  assert.equal(p.seen, 2);
  assert.equal(contrast([a, b]).length, 0);
});

test("每个种子各方案均从零开始，预算按动作步计且不舍入", () => {
  const seeds = [defaults.seed, defaults.seed + 1];
  const steps = 10001;
  const rows = [...retrain(steps, seeds)].map(part => part.result).filter(Boolean);
  assert.equal(rows.length, grids.length * seeds.length);
  for (const row of rows) {
    assert.equal(row.updates, steps);
    assert.ok(row.seen > 0 && row.seen <= Math.min(steps, capacity(row.grid)));
    const trainer = new Trainer({ ...defaults, seed: row.seed }, weights, row.grid);
    for (let i = 0; i < steps; i++) trainer.learn();
    assert.equal(row.rmse, evaluate(trainer.policy()).rmse);
    assert.equal(row.seen, trainer.coverage().seen);
  }
});
