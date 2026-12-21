// 复算轨迹、概率与回报，并通过真实应用切换全部四节课。
import test, { after } from "node:test";
import assert from "node:assert/strict";
import { loadFrontendModule } from "./helpers/frontend-module.mjs";
import { mountApp, MockLab } from "./helpers/app-harness.mjs";

const model = await loadFrontendModule("/src/cart-model.ts");
after(() => model.close());
const {
  step,
  origin,
  rollout,
  track,
  coastPolicy,
  fastPolicy,
  discount,
  distribution,
} = model.module;

test("滑行保持速度，制动方向取决于隐藏状态，撞墙停下", () => {
  const first = step(origin, 1, 0);
  assert.equal(first.reward, -2.5);
  assert.deepEqual(step(first.next, 0, 1).next, { x: 2, v: 1 });
  for (const v of [-1, 1])
    assert.deepEqual(step({ x: 4, v }, -v, 0).next, { x: 4, v: 0 });
  assert.deepEqual(step(origin, -1, 0).next, origin);
});

test("折扣改变策略排序，正向求和与反向递推相同", () => {
  const totals = (gamma) =>
    [fastPolicy, coastPolicy].map((policy) => {
      const rows = rollout(policy, 0.5);
      const value = discount(rows, gamma).at(-1).sum;
      assert.ok(
        Math.abs(
          value - rows.reduceRight((acc, row) => row.reward + gamma * acc, 0),
        ) < 1e-10,
      );
      return value;
    });
  assert.deepEqual(totals(1), [5.5, 6]);
  assert.deepEqual(totals(0), [-2.5, -2.5]);
  const [fast, slow] = totals(0.9);
  assert.ok(fast > slow);
});

test("失效、分支合并、时间截断与同时抵达", () => {
  const numbers = [0.1, 0.9, 0.6, 0.7];
  assert.deepEqual(
    distribution(origin, 1, 0.25, 4, () => numbers.shift()),
    [
      ["(1, 1)", { prob: 0.75, count: 3 }],
      ["(0, 0)", { prob: 0.25, count: 1 }],
    ],
  );
  assert.deepEqual(distribution({ x: 3, v: 2 }, 1, 0.25, 20), [
    ["(5, 2)", { prob: 1, count: 20 }],
  ]);
  assert.equal(step(origin, 1, 0, 0.5, 1).reward, -0.5);
  assert.equal(step(origin, 0, track.limit - 1).end, "时间截断");
  assert.equal(step({ x: 7, v: 1 }, 0, track.limit - 1).end, "到达终点");
});

test("目录内四节课独立运行，不请求仿真会话", async () => {
  const loaded = await loadFrontendModule("/src/main.tsx");
  const lab = new MockLab();
  const fetch = lab.fetch;
  lab.fetch = async (path) =>
    path === "/api/courses"
      ? {
          ok: true,
          json: async () => [
            {
              id: "rl",
              title: "强化学习",
              lessons: ["loop", "observation", "return", "mdp"].map((mode) => ({
                id: "rl-" + mode,
                experiment_id: "rl-" + mode,
                adapter: "line-cart",
                runtime: "browser",
                mode,
                title: mode,
                concepts:
                  mode === "loop"
                    ? Array.from({ length: 5 }, (_, i) => ({
                        title: "概念" + i,
                        text: "讲解",
                        formula: "x",
                      }))
                    : [],
                steps: ["操作"],
                observations: [],
                sources: [],
              })),
            },
          ],
        }
      : fetch(path);
  const app = await mountApp(loaded.module.App, lab);
  try {
    const doc = app.dom.window.document;
    const body = () => doc.querySelector(".cart-lab").textContent;
    await app.click("右推 +1");
    assert.match(body(), /累计奖励 -2.5/);
    assert.equal(doc.querySelectorAll(".intro-stage").length, 5);
    await app.click("运行三种策略");
    assert.match(body(), /三者中回报最高的是「只推一次」/);
    const cells = () =>
      [...doc.querySelectorAll(".replay-cell[data-done=true] strong")].map(
        (cell) => cell.textContent,
      );
    assert.deepEqual(cells(), []);
    await app.click("单步更新");
    assert.deepEqual(cells(), ["Q 12"]);
    await app.click("单步更新");
    assert.deepEqual(cells(), ["Q 12", "Q 12"]);
    await app.click("上一步");
    assert.deepEqual(cells(), ["Q 12"]);
    await app.click("终点奖金 + 过程成本");
    assert.deepEqual(cells(), []);
    for (let i = 0; i < 8; i++) await app.click("单步更新");
    assert.equal(app.button("单步更新").disabled, true);
    assert.deepEqual(cells(), [
      "Q 6",
      "Q 8.5",
      "Q 9",
      "Q 9.5",
      "Q 10",
      "Q 10.5",
      "Q 11",
      "Q 11.5",
    ]);
    await app.click("重置回传");
    assert.deepEqual(cells(), []);
    await app.click("训练 1 轮");
    assert.match(body(), /已训练 1 轮/);
    await app.click("训练 5000 轮");
    assert.match(body(), /平均回报 6.00/);
    await app.click("清空学习记录");
    assert.match(body(), /已训练 0 轮/);
    await app.click("下一课");
    await app.click("滑行 0");
    assert.match(body(), /观测 x = 5/);
    await app.flush(() => doc.querySelector(".cart-lab input").click());
    assert.match(body(), /状态 \(x, v\) = \(5, 1\)/);
    await app.click("下一课");
    await app.click("省力");
    assert.equal(doc.querySelectorAll(".cart-lab tbody tr").length, 8);
    await app.click("下一课");
    await app.click("采样 1000 次");
    assert.match(body(), /轨迹记录 · 0 步/);
    assert.match(body(), /\/ 1000/);
    assert.equal(lab.sessionsCreated, 0);
  } finally {
    await app.close();
    await loaded.close();
  }
});

test("首课训练只依赖交互，起点分数能复算，分批训练与一次训练一致", async () => {
  const loaded = await loadFrontendModule("/src/cart-learning.ts");
  try {
    const { start, train, evaluate, scores } = loaded.module;
    const initial = start(),
      once = train(initial, 1),
      trained = train(once, 4999);
    assert.equal(initial.q.size, 0);
    assert.deepEqual(trained, train(start(), 5000));
    const first = trained.first;
    assert.equal(
      scores(trained.q, origin, 0)[first.action + 1],
      first.reward + first.future,
    );
    const frozen = structuredClone(trained);
    const result = evaluate(trained.q);
    assert.equal(result.mean, 6);
    assert.equal(result.wins, result.n);
    assert.ok(result.mean > evaluate(initial.q).mean);
    assert.deepEqual(trained, frozen);
  } finally {
    await loaded.close();
  }
});

test("单步回传只修改当前动作，终点不自举，起点估计可用轨迹复算", async () => {
  const loaded = await loadFrontendModule("/src/cart-learning.ts");
  try {
    const { backupTrace } = loaded.module;
    for (const costs of [false, true]) {
      const trace = backupTrace(costs);
      assert.equal(trace[0].future, 0);
      let sum = 0;
      for (const [i, record] of trace.entries()) {
        sum += record.reward;
        assert.equal(record.old, 0);
        assert.equal(record.value, sum);
        if (i > 0) {
          assert.equal(record.future, trace[i - 1].value);
          assert.deepEqual(record.nextValues, [0, record.future, 0]);
          if (!costs) assert.equal(record.reward, 0);
        }
      }
      assert.equal(sum, costs ? 6 : 12);
    }
  } finally {
    await loaded.close();
  }
});
