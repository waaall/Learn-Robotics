// 在真实应用内检查课程导航、同帧观测、轨迹重计分与冻结策略训练。
import test, { after } from "node:test";
import assert from "node:assert/strict";
import { act } from "react";
import { mountApp, MockLab } from "./helpers/app-harness.mjs";
import { loadFrontendModule } from "./helpers/frontend-module.mjs";

const loaded = await loadFrontendModule("/src/main.tsx");
after(() => loaded.close());

async function openKnee() {
  const lab = new MockLab();
  const fetch = lab.fetch;
  const concepts = { mdp: 6, policy: 20, "actor-critic": 22, gae: 20, ppo: 29 };
  const examples = {
    mdp: [1, 2], policy: [5, 3, 6, 11, 14], "actor-critic": [6, 8, 10, 14, 17, 19], gae: [3, 7, 9, 12, 15, 17], ppo: [3, 8, 11, 16, 18, 24, 27],
  };
  const lessons = ["observation", "return", "mdp", "coverage", "network", "backprop", "dqn", "policy", "actor-critic", "gae", "ppo"].map(mode => ({
    id: "rl-" + mode, experiment_id: "rl-" + mode, adapter: "knee-joint",
    runtime: "browser", title: mode, mode,
    concepts: Array.from({ length: concepts[mode] ?? 1 }, (_, i) =>
      ({ title: "膝关节" + i, text: "说明", formula: "q_" + i })),
    examples: (examples[mode] ?? [0]).map(conceptIndex =>
      ({ title: "算例" + conceptIndex, code: "# 仅展示\nraise Exception()", note: "不执行", conceptIndex })),
    steps: Array.from({ length: ({ policy: 6, "actor-critic": 6, gae: 8 })[mode] ?? 0 }, (_, i) => "操作 " + (i+1)),
    observations: [], sources: [],
  }));
  lab.fetch = (path, options) => path === "/api/courses"
    ? Promise.resolve({ ok: true, json: async () => [{ id: "rl", title: "强化学习", lessons }] })
    : fetch(path, options);
  const app = await mountApp(loaded.module.App, lab);
  const doc = app.dom.window.document;
  const query = selector => doc.querySelector(selector);
  const toggle = selector => app.flush(() => query(selector).click());
  async function until(label) {
    for (let i = 0; i < 100 && !app.button(label)?.matches(":enabled"); i++) {
      await act(() => new Promise(resolve => setTimeout(resolve, 10)));
    }
    assert.ok(app.button(label)?.matches(":enabled"));
  }
  const change = (selector, value) => app.flush(() => {
    const field = query(selector);
    field.value = String(value);
    field.dispatchEvent(new app.dom.window.Event("change", { bubbles: true }));
  });
  return { ...app, query, toggle, change, until, content: () => query(".kn-lab").textContent };
}

test("膝关节实验无需会话，按决策步同步播放，课程进度与旧小车分开", async () => {
  const app = await openKnee();
  const { click, query, content } = app;
  try {
    assert.match(query(".theory-example code").textContent, /raise Exception/);
    assert.match(content(), /-16\.350/);
    await click("标记本课完成");
    assert.deepEqual(JSON.parse(localStorage.getItem("robotics-lab.completed")), ["rl-observation:knee-joint"]);
    await click("相反速度");
    await click("播放");
    await app.tick(40);
    await click("暂停");
    assert.equal(query(".kn-player output").textContent, "0.02 s");
    await click("+1 步");
    assert.match(content(), /第 2 步/);
    await click("积分精度");
    assert.match(content(), /1 ms × 20/);
    await click("切换至力矩曲线");
    assert.match(content(), /切换至角速度曲线/);
    assert.equal(app.lab.sessionsCreated, 0);
  } finally {
    await app.close();
  }
});

test("第 04 课的初态预测和独立试算不写入，切换模式保留真实更新及当前步骤", async () => {
  const app = await openKnee();
  const { click, query, toggle } = app;
  const { HTMLInputElement, Event } = app.dom.window;
  const count = () => query(".kn-counter").textContent;
  try {
    await click("下一课");
    await click("下一课");
    assert.match(query(".q-modes [aria-pressed=true]").textContent, /引导学习/);
    assert.match(query(".q-steps [aria-current]").textContent, /全零 Q 表/);
    assert.equal(query(".q-notes").querySelectorAll(".formula").length, 2);
    assert.match(query(".q-notes .theory-example").textContent, /算例1/);
    assert.equal(query(".q-manual").open, false);
    await click("完整讲义");
    assert.equal(query(".q-manual").open, true);
    assert.equal(query("#lesson-theory").querySelectorAll(".formula").length, 6);
    assert.equal(query("#lesson-theory").querySelectorAll(".theory-example").length, 2);
    await click("固定选择 0 N·m");
    assert.match(query(".q-feedback").textContent, /首步 -2 N·m/);
    await click("查看末步");
    assert.match(query(".q-feedback").textContent, /越界终止/);
    assert.match(count(), /0 次更新/);
    await click("下一步：单步更新");
    assert.match(query(".q-notes .theory-example").textContent, /算例2/);
    await click("学习 1 步");
    assert.match(count(), /1 次更新/);
    const actual = () => query(".q-update .kn-math").textContent;
    const record = actual();
    assert.match(record, /-2\.00381/);
    assert.match(query(".q-sample").textContent, /最大估值选择 · 6 N·m/);
    const written = () => query(".q-update tbody tr:nth-child(2) td[data-selected=true]").textContent;
    const value = written();
    const slider = query(".q-trial input");
    await app.flush(() => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(slider, "0");
      slider.dispatchEvent(new Event("input", { bubbles: true }));
    });
    assert.equal(query(".q-trial output b").textContent, "0.00000");
    assert.equal(written(), value);
    await click("自由实验");
    assert.equal(actual(), record);
    await click("+1 步");
    assert.equal(actual(), record);
    await click("引导学习");
    assert.match(query(".q-steps [aria-current]").textContent, /单步更新/);
    assert.match(count(), /1 次更新/);
    await click("末段诊断");
    await click("越界终止");
    assert.match(query(".q-diagnosis [role=status]").textContent, /判定正确/);
    await toggle(".kn-eval input");
    assert.equal(query(".q-diagnosis [role=status]"), null);
    assert.match(count(), /1 次更新/);
    assert.equal(app.lab.sessionsCreated, 0);
  } finally {
    await app.close();
  }
});

test("第 04 课从一条转移续训至两次评估，按冻结记录诊断超差步", async () => {
  const app = await openKnee();
  const { click, query, until } = app;
  const progress = () => query(".kn-counter").textContent;
  try {
    await click("下一课");
    await click("下一课");
    await click("单步更新");
    await click("学习 1 步");
    await click("训练对照");
    await click("训练至 5000 回合");
    await until("将当前策略保留为对照快照");
    assert.match(progress(), /5000 回合.*496104 次更新/);
    assert.ok(app.button("继续训练 5000 回合").disabled);
    await click("将当前策略保留为对照快照");
    await click("上升");
    await click("继续训练 5000 回合");
    await until("进入末段诊断");
    const done = progress();
    assert.match(done, /10000 回合.*995771 次更新/);
    const results = [...query(".q-summary").querySelectorAll("tbody tr")].map(row =>
      [...row.querySelectorAll("td")].map(td => td.textContent));
    assert.deepEqual(results, [["-9.859", "8/8", "100.0%"], ["-8.774", "3/8", "37.5%"]]);
    assert.match(query(".q-assessment [role=status]").textContent, /与预测不同/);
    await click("进入末段诊断");
    await click("仅角速度超差");
    assert.match(query(".q-diagnosis [role=status]").textContent, /判定正确/);
    await click("定位第 86 步");
    assert.equal(query(".kn-player output").textContent, "1.72 s");
    assert.match(query(".kn-analysis:has(.kn-map) .kn-callout").textContent, /0\.0128 rad.*0\.1497 rad\/s/);
    assert.equal(progress(), done);
    await click("训练对照");
    await click("清空 Q 表");
    assert.match(query(".q-comparison").textContent, /上次训练的快照/);
    assert.equal(query(".q-assessment [role=status]"), null);
    assert.match(progress(), /0 次更新/);
  } finally {
    await app.close();
  }
});

test("从第 04 课进入第 05 课后读取冻结记录，切换分箱不重新训练", async () => {
  const app = await openKnee();
  const { click, query, content } = app;
  try {
    await click("下一课");
    await click("下一课");
    await click("单步更新");
    await click("学习 1 步");
    await click("下一课");
    assert.match(query(".bin-source").textContent, /1 次更新/);
    assert.equal(query(".bin-maps").querySelectorAll(".bin-map").length, 2);
    const records = query(".bin-maps > .kn-row").textContent;
    const original = query(".bin-map").textContent;
    await click("全域加密");
    assert.equal(query(".bin-maps > .kn-row").textContent, records);
    assert.equal(query(".bin-map").textContent, original);
    assert.match(content(), /33 × 25 箱/);
    await click("从零对照训练");
    await click("停止重训");
    assert.match(content(), /已停止/);
    assert.equal(app.lab.sessionsCreated, 0);
  } finally {
    await app.close();
  }
});

test("第 06 课浏览器训练、检查点回看与推理输入对照相互独立", async () => {
  const app = await openKnee();
  const { click, query, toggle, until } = app;
  try {
    for (let i = 0; i < 4; i++) await click("下一课");
    await until("第 89 步");
    await click("第 89 步");
    const row = () => query("table[aria-label=各档估值与仿真回报] tbody tr").textContent;
    const before = row();
    await click("训练 10 轮");
    await until("第 10 轮");
    assert.notEqual(row(), before);
    assert.match(query(".kn-costs").textContent, /62.5%/);
    await toggle(".kn-analysis .kn-row:has(h4) input[type=checkbox]");
    assert.match(query(".kn-costs").textContent, /12.5%/);
    await toggle(".kn-analysis .kn-row:has(h4) input[type=checkbox]");
    await click("第 0 轮");
    assert.equal(row(), before);
    await click("训练 1 轮");
    await until("第 11 轮");
    await click("重置网络");
    assert.equal(row(), before);
    assert.equal(app.lab.sessionsCreated, 0);
  } finally {
    await app.close();
  }
});

test("第 07 课可回看首轮梯度，续训不覆盖批次记录", async () => {
  const app = await openKnee();
  const { click, query, until } = app;
  try {
    for (let i = 0; i < 5; i++) await click("下一课");
    await until("首次过零");
    const at = () => query("input[aria-label=检查第几次更新]").value;
    assert.equal(at(), "8");
    await click("首次过零");
    assert.equal(at(), "13");
    await click("最后一批");
    const report = () => query(".kn-analysis:has(.grad-plot)").textContent;
    const saved = report();
    assert.match(saved, /-1.172993/);
    await click("继续训练至第 10 轮");
    assert.match(query("table[aria-label=反传训练与闭环评估]").textContent, /5\/8/);
    assert.equal(report(), saved);
    await click("样本 1 所在批次");
    assert.equal(at(), "8");
    assert.equal(app.lab.sessionsCreated, 0);
  } finally {
    await app.close();
  }
});

test("第 08 课从空池训练，重置后仍能回放保留的 DQN", async () => {
  const app = await openKnee();
  const { click, query, until, content } = app;
  try {
    for (let i=0; i<6; i++) await click("下一课");
    assert.match(content(), /到首次更新/);
    await click("到首次更新");
    await until("最近抽样首条");
    assert.match(query(".kn-math").textContent, /0.37879/);
    await click("最近越界");
    assert.match(query(".kn-math").textContent, /越界，无后继项/);
    await click("到下次同步");
    await until("定位最近同步");
    assert.match(query("table[aria-label=固定样本同步对照]").textContent, /17.21111/);
    await click("保留所选策略作对照");
    await click("重置训练");
    assert.match(content(), /已保留：910 步/);
    assert.equal(query(".dq-config").disabled,false);
    assert.equal(query("table[aria-label=固定样本同步对照]"),null);
    assert.equal(app.lab.sessionsCreated,0);
  } finally {
    await app.close();
  }
});

test("重计分改变策略排序而不改变轨迹，参数可传入第 04 课", async () => {
  const app = await openKnee();
  const { click, query, toggle, content } = app;
  try {
    await click("下一课");
    const path = () => query(".kn-plot path.kn-a").getAttribute("d");
    const trajectory = path();
    assert.match(content(), /最高回报：平稳跟踪/);
    await click("仅位置");
    assert.match(content(), /最高回报：快速响应/);
    assert.equal(path(), trajectory);
    await click("下一课");
    await click("单步更新");
    await toggle(".kn-config input[type=checkbox]");
    assert.match(content(), /角速度 0 · 力矩 0 · 动作变化 0/);
    await click("学习 1 步");
    assert.match(content(), /第 1 步/);
    assert.equal(query(".kn-config fieldset").disabled, true);
    assert.equal(query(".kn-analysis tbody tr:last-child td[data-selected=true]").textContent, "1");
    await click("清空 Q 表");
    assert.equal(query(".kn-config fieldset").disabled, false);
    assert.equal(app.lab.sessionsCreated, 0);
  } finally {
    await app.close();
  }
});

test("训练快照独立保留，重置与扰动对照不改变训练步数", async () => {
  const app = await openKnee();
  const { click, query, toggle } = app;
  try {
    await click("下一课");
    await click("下一课");
    await click("自由实验");
    await click("训练 100 回合");
    // 等待训练批次释放主线程并发布评估结果。
    for (let n = 0; n < 10 && !query(".time-series"); n++) {
      await app.flush(() => {});
      if (!query(".time-series")) await new Promise(resolve => setTimeout(resolve, 2));
    }
    assert.equal(query(".kn-counter b").textContent, "100");
    const point = query(".kn-map tbody tr:nth-child(2) .kn-point:enabled");
    assert.ok(point);
    await app.flush(() => point.click());
    assert.equal(query("[aria-label=评估初态]").value, "1");
    assert.equal(query(".kn-player output").textContent, "1.72 s");
    assert.equal(point.getAttribute("aria-pressed"), "true");
    const trained = query(".kn-counter").textContent;
    await click("将当前策略保留为对照快照");
    const curve = () => query(".kn-plot path.kn-b").getAttribute("d");
    const saved = curve();
    assert.equal(saved, query(".kn-plot path.kn-a").getAttribute("d"));
    // 纵轴随两条轨迹自动缩放，清空后比较相同评估条件下的物理读数。
    const snapshotRow = () => query("table[aria-label=冻结策略对照] tbody tr:last-child").textContent;
    const report = snapshotRow();
    await click("引导学习");
    await click("训练对照");
    assert.equal(snapshotRow(), report);
    await click("自由实验");
    assert.equal(query("[aria-label=评估初态]").value, "1");
    assert.equal(curve(), saved);
    await toggle(".kn-eval input");
    await toggle(".kn-eval input");
    assert.equal(query(".kn-counter").textContent, trained);
    await click("清空 Q 表");
    assert.equal(query(".kn-counter b").textContent, "0");
    assert.equal(snapshotRow(), report);
    assert.notEqual(query(".kn-plot path.kn-a").getAttribute("d"), curve());
    assert.equal(app.lab.sessionsCreated, 0);
  } finally {
    await app.close();
  }
});

// 三课共用的导航只定位。开关不重建实验，也不关闭正在阅读的推导。
async function checkGuide({ query, click, toggle, change, flush }, count, formulas, examples) {
  const units = () => [...query(".pp-content").querySelectorAll(".pp-unit:not([hidden])")];
  const original = units();
  const guide = query(".pp-rail [role=switch]");
  const menu = query(".pp-menu").querySelectorAll("button");
  assert.equal(menu.length, count);
  assert.equal(original.length, count);
  assert.equal(query(".q-modes"), null);
  assert.equal(guide.getAttribute("aria-checked"), "true");
  assert.equal(query(".q-manual").open, false);
  for (const [i, unit] of original.entries()) {
    assert.equal(unit.querySelector(".ppo-help").textContent, "操作引导操作 " + (i + 1));
    await flush(() => menu[i].click());
    assert.equal(menu[i].getAttribute("aria-current"), "location");
    assert.equal(unit.ownerDocument.activeElement, unit);
  }
  await change(".pp-rail select", query(".pp-rail select").options[0].value);
  assert.equal(menu[0].getAttribute("aria-current"), "location");
  await click("实验引导");
  assert.equal(guide.getAttribute("aria-checked"), "false");
  assert.equal(query(".ppo-help"), null);
  for (const unit of original) await toggle("#" + unit.id + " .pp-brief button");
  const texts = (node, selector) => [...node.querySelectorAll(selector)].map(e => e.textContent);
  for (const [selector, total] of [[".formula annotation", formulas], [".theory-example h4", examples]]) {
    const all = texts(query(".q-manual"), selector);
    assert.equal(all.length, total);
    assert.deepEqual(original.flatMap(unit => texts(unit, selector)), all);
  }
  assert.equal(query(".pp-content").querySelectorAll(".pp-notes .kn-callout").length, 1);
  await toggle(".pp-notes summary");
  await click("实验引导");
  assert.ok(query(".pp-notes details").open);
  assert.equal(units().length, count);
  assert.ok(units().every((node, i) => node === original[i]));
}

test("第 09 课单页显示六项实验，换样后核对预测，开关引导保留分布和试算", async () => {
  const app = await openKnee();
  const { click, query, toggle, change } = app;
  const counters = () => [...query(".pp-counters").querySelectorAll("b")].map(e => e.textContent);
  try {
    for (let i = 2; i < 9; i++) await click("下一课");
    await checkGuide(app, 6, 20, 5);
    assert.deepEqual(counters(), ["3200", "0", "0"]);
    await click("高斯采样");
    const feedback = () => query("#policy-density .pp-prediction [role=status]");
    await click("理论区间概率");
    assert.equal(feedback(), null);
    await click("换一批噪声");
    assert.match(feedback().textContent, /预测正确.*37\.573%.*1518.*37\.06%/);
    const density = query("#policy-density .kn-math").textContent;
    await click("轨迹与基线");
    await click("轨迹 3");
    await click("用轨迹 3 第 1 步核对梯度");
    assert.match(query(".pg-record b").textContent, /轨迹 3 · 第 1 步/);
    await change('select[aria-label=试算学习率]', "0.01");
    await toggle("#policy-gradient .pp-prediction button");
    assert.ok(query("#policy-gradient .pp-prediction [role=status]"));
    await change("select[aria-label=梯度样本轨迹]", 0);
    assert.equal(query("#policy-gradient .pp-prediction [role=status]"), null);
    assert.match(query("#policy-gradient").textContent, /-1\.91283/);
    await click("实验引导");
    assert.equal(feedback(), null);
    assert.equal(query("select[aria-label=试算学习率]").value, "0.01");
    assert.equal(query("#policy-density .kn-math").textContent, density);
    await click("实验引导");
    assert.match(feedback().textContent, /1518/);
    await click("换一批噪声");
    assert.equal(feedback(), null);
    await click("命中次数");
    await click("换样验证");
    assert.match(feedback().textContent, /与预测不符/);
    assert.deepEqual(counters(), ["3200", "0", "0"]);
    await click("完整讲义");
    assert.ok(query(".q-manual").open);
  } finally {
    await app.close();
  }
});

test("第 09 课首批只用一次，回看与续训独立，跨种子保留摘要和最近策略", async () => {
  const app = await openKnee();
  const { click, query, change, until, toggle } = app;
  const counters = () => [...query(".pp-counters").querySelectorAll("b")].map(e=>e.textContent);
  const saved = () => query("table[aria-label=连续策略评估摘要] tbody");
  try {
    for (let i = 2; i < 9; i++) await click("下一课");
    await click("梯度与更新");
    await click("更新 1 轮");
    await click("连续策略训练");
    await until("再训练 1 轮");
    assert.deepEqual(counters(), ["3200", "1", "1"]);
    assert.equal(query(".pg-settings").disabled, true);
    await click("再训练 10 轮");
    await until("再训练 1 轮");
    await change("select[aria-label=评估检查点]", 1);
    await click("保留所选策略作对照");
    await click("回放第 1 轮");
    assert.equal(query("select[aria-label=回放检查点]").value, "1");
    await change("select[aria-label=评估初态]", 2);
    await change("select[aria-label=对照策略]", "pd");
    await toggle("#policy-replay input[type=checkbox]");
    const before = query("#policy-replay tbody").textContent;
    await click("实验引导");
    await click("实验引导");
    assert.equal(query("#policy-replay tbody").textContent, before);
    assert.deepEqual(counters(), ["35200", "11", "1"]);
    await click("连续策略训练");
    await click("再训练 1 轮");
    await until("再训练 1 轮");
    assert.deepEqual(counters(), ["38400", "12", "1"]);
    await click("闭环评估");
    assert.equal(query("#policy-replay tbody").textContent, before);
    assert.equal(query("select[aria-label=评估初态]").value, "2");
    assert.equal(query("select[aria-label=对照策略]").value, "pd");
    await click("连续策略训练");
    await click("重置训练");
    await change("select[aria-label=训练种子]", 43);
    assert.match(query(".pp-menu [aria-current]").textContent, /连续策略训练/);
    assert.equal(query("select[aria-label=对照策略]").value, "saved");
    assert.match(saved().textContent, /第 1 轮.*种子 42/);
    await click("再训练 1 轮");
    await until("保留所选策略作对照");
    await click("保留所选策略作对照");
    assert.equal(saved().rows.length, 2);
    assert.match(saved().textContent, /种子 43/);
    assert.equal(app.lab.sessionsCreated, 0);
  } finally {
    await app.close();
  }
});

test("第 09 课逐项试算、首批更新与重置后的评估对照相互独立", async () => {
  const app=await openKnee();
  const {click,query,content,until}=app;
  try {
    for(let i=0;i<7;i++) await click("下一课");
    await click("实验引导");
    const samples=()=>query("table[aria-label=同组轨迹的相对评分]").textContent;
    const start=samples();
    assert.match(start,/27\.835398/);
    assert.match(content(),/-3\.461840/);
    await click("轨迹 3");
    await click("更新 1 轮");
    await until("保留所选策略作对照");
    assert.match(content(),/0\.218690/);
    assert.match(content(),/与单项优化的局部方向相反/);
    await click("再训练 10 轮");
    await until("最新批次");
    await until("保留所选策略作对照");
    await click("最新批次");
    assert.notEqual(samples(),start);
    await click("首批");
    assert.equal(samples(),start);
    await click("保留所选策略作对照");
    await click("重置训练");
    assert.match(content(),/已保留：第 11 轮/);
    assert.equal(query(".pg-settings").disabled,false);
    assert.equal(samples(),start);
    assert.equal(app.lab.sessionsCreated,0);
  } finally {
    await app.close();
  }
});

for (const [number, mode, train, reset] of [
  [10, "actor-critic", "三组更新 1 轮", "重置对照"],
  [11, "gae", "五组更新 1 轮", "重置五组"],
  [12, "ppo", "五组更新 1 轮", "重置五组"],
]) test(`第 ${number} 课续训保留评估条件，检查点可跟随最新或固定，重置后恢复默认`, async () => {
  const app = await openKnee();
  const { click, query, change, flush, until } = app;
  const replay = "#" + mode + "-replay ";
  const field = label => replay + 'select[aria-label="' + label + '"]';
  const checkpoint = field("对照检查点");
  const checks = () => [...query(replay.trim()).querySelectorAll("input[type=checkbox]")];
  const conditions = () => [
    ...checks().map(e => e.checked),
    ...["评估初态", "策略 A", "策略 B"].map(label => query(field(label)).value),
  ];
  try {
    for (let i = 2; i < number; i++) await click("下一课");
    await until("实验引导");
    await click("实验引导");
    const defaults = conditions();
    await flush(() => checks().forEach(e => e.click()));
    await change(field("评估初态"), 2);
    await change(field("策略 A"), 0);
    await change(field("策略 B"), 2);
    await click(train);
    await until(train);
    assert.deepEqual(conditions(), [true, true, "2", "0", "2"]);
    assert.match(query(checkpoint).selectedOptions[0].textContent, /跟随最新 · 第 1 轮/);
    await change(checkpoint, 0);
    const before = query(replay + "tbody").textContent;
    await click(train);
    await until(train);
    assert.equal(query(checkpoint).value, "0");
    assert.equal(query(replay + "tbody").textContent, before);
    assert.deepEqual(conditions(), [true, true, "2", "0", "2"]);
    await change(checkpoint, -1);
    assert.match(query(checkpoint).selectedOptions[0].textContent, /第 2 轮/);
    assert.notEqual(query(replay + "tbody").textContent, before);
    await click(reset);
    assert.deepEqual(conditions(), defaults);
    assert.match(query(checkpoint).selectedOptions[0].textContent, /第 0 轮/);
  } finally {
    await app.close();
  }
});

test("第 10 课单页显示六项实验，后继偏移验证保留试算和观测位置", async () => {
  const app = await openKnee();
  const { click, query, toggle } = app;
  try {
    for (let i=0;i<8;i++) await click("下一课");
    await checkGuide(app, 6, 22, 6);
    await click("并非全部相同");
    assert.match(query(".pp-prediction [role=status]").textContent, /判断正确/);
    await click("第 1 步");
    assert.equal(query(".pp-prediction [role=status]"), null);
    await toggle("#actor-critic-paths .q-choices button");
    assert.match(query(".pp-prediction [role=status]").textContent, /判断正确/);
    await click("一步 TD 误差");
    assert.match(query("#actor-critic-td .ac-record").textContent, /第 1 步/);
    await click("返回第 8 步");
    const feedback = () => query("#actor-critic-td .pp-prediction [role=status]");
    const delta = () => query("#actor-critic-td .kn-costs div:last-child strong").textContent;
    await click("增加 2.76");
    assert.equal(feedback(), null);
    assert.equal(delta(), "-2.0864");
    await click("后继估值 +3");
    assert.match(feedback().textContent, /预测正确.*-2\.0864.*0\.6736/);
    await click("实验引导");
    assert.equal(delta(), "0.6736");
    await click("实验引导");
    assert.match(feedback().textContent, /预测正确/);
    await click("重新预测");
    await click("清除偏移");
    await toggle("#actor-critic-td .q-choices button");
    assert.equal(feedback(), null);
    await click("偏移验证");
    assert.match(feedback().textContent, /与预测不符.*0\.6736/);
    await click("查看末步");
    assert.equal(query("#actor-critic-td input"), null);
    assert.equal(feedback(), null);
    await toggle("#actor-critic-td .q-choices button");
    assert.match(feedback().textContent, /判断正确.*掩码为 0/);
    await click("返回第 8 步");
    assert.equal(delta(), "-2.0864");
    await click("完整讲义");
    assert.ok(query(".q-manual").open);
  } finally {
    await app.close();
  }
});

test("第 10 课并列记录两种训练，冻结评估只读联合检查点，跨种子摘要保留", async () => {
  const app = await openKnee();
  const { click, query, until, toggle } = app;
  const progress = () => [...query(".pp-counters").querySelectorAll("b")].map(el => el.textContent);
  try {
    for (let i=0;i<8;i++) await click("下一课");
    await click("Critic 单训");
    await click("单训 1 轮");
    await until("单训 1 轮");
    assert.deepEqual(progress(), ["1", "0"]);
    await click("一步 TD 误差");
    const compare = () => query("table[aria-label='单训前后的 TD 误差']").textContent;
    const before = compare();
    assert.match(before, /-2\.0864/);
    await click("闭环评估");
    assert.match(query("#actor-critic-replay .q-start").textContent, /第 0 轮/);
    await click("前往三组联合训练");
    await click("三组更新 1 轮");
    await until("保留评估摘要");
    await click("保留评估摘要");
    await click("选择检查点并评估");
    assert.deepEqual(progress(), ["1", "1"]);
    assert.match(query("#actor-critic-replay tbody").textContent, /3200/);
    await click("A 更小");
    await click("实验引导");
    assert.equal(query("#actor-critic-replay .pp-prediction"), null);
    await click("实验引导");
    assert.ok(query("#actor-critic-replay .pp-prediction [role=status]"));
    await toggle("#actor-critic-replay input[type=checkbox]");
    assert.equal(query("#actor-critic-replay .pp-prediction [role=status]"), null);
    assert.deepEqual(progress(), ["1", "1"]);
    await click("三组联合训练");
    await click("重置对照");
    assert.ok(query("table[aria-label=联合训练摘要]"));
    assert.deepEqual(progress(), ["1", "0"]);
    assert.equal(compare(), before);
    assert.equal(app.lab.sessionsCreated, 0);
  } finally {
    await app.close();
  }
});

test("第 10 课的单训、后继估值和联合对照互不覆盖",async()=>{
  const app=await openKnee();
  const {click,until,content,query}=app;
  try {
    for(let i=0;i<8;i++) await click("下一课");
    await click("实验引导");
    assert.match(content(),/44\.1516/);
    await click("末步");
    assert.match(content(),/后继项置零/);
    await click("第 8 步");
    assert.match(content(),/11\.581917/);
    await click("单训 1 轮");
    await until("单训 1 轮");
    assert.match(content(),/独立拟合 1 轮/);
    await click("检查 TD");
    await click("三组更新 1 轮");
    await until("首轮更新");
    const scores=()=>query("table[aria-label=三种评分的整批更新]").textContent;
    const first=scores();
    assert.match(first,/-35\.02494/);
    assert.match(first,/-1\.16391/);
    await click("重置单训");
    assert.equal(scores(),first);
    await click("三组更新 1 轮");
    await until("重置对照");
    await click("最近更新");
    assert.notEqual(scores(),first);
    await click("首轮更新");
    assert.equal(scores(),first);
    await click("重置对照");
    assert.match(content(),/联合对照 0 轮/);
    assert.equal(app.lab.sessionsCreated,0);
  } finally {
    await app.close();
  }
});

test("第 11 课单页显示八项实验，λ 验证区分片段与任务末步并保留选择", async () => {
  const app = await openKnee();
  const { click, query, until, toggle } = app;
  try {
    for (let i = 0; i < 9; i++) await click("下一课");
    await until("复现第 7 步");
    await checkGuide(app, 8, 20, 6);
    const feedback = () => query("#gae-mix .pp-prediction [role=status]");
    await click("保留后继估值");
    assert.equal(feedback(), null);
    await click("设为 λ = 1 验证");
    assert.match(feedback().textContent, /预测正确.*-44\.01916.*0\.919172/);
    assert.match(query(".pp-counters").textContent, /单条 λ 1\.00.*矩阵 λ 0\.95.*五组训练 0/);
    await click("使用全部剩余步");
    assert.equal(feedback(), null);
    await click("λ 0.95");
    await click("末项置零");
    await click("λ 1");
    assert.match(feedback().textContent, /预测正确.*已结束本次任务.*0\.00000/);
    await click("复现第 7 步");
    await toggle("#gae-horizon .q-choices button");
    assert.match(query(".pp-prediction [role=status]").textContent, /判断正确.*9\.538/);
    await toggle('[aria-label="展开 2 步"]');
    assert.equal(query(".pp-prediction [role=status]"), null);
    await click("多步抵消");
    assert.match(query("#gae-expand .kn-math").textContent, /-7\.153/);
    await click("优势加权");
    await click("实验引导");
    await click("实验引导");
    assert.equal(query("#gae-mix .ga-segment input").value, "2");
    assert.match(query(".pp-menu [aria-current]").textContent, /优势加权/);
    await click("完整讲义");
    assert.ok(query(".q-manual").open);
  } finally {
    await app.close();
  }
});

test("第 11 课复制 λ 只生效一次，故障和冻结回放均不改变五组训练", async () => {
  const app = await openKnee();
  const { click, query, until, toggle } = app;
  const counters = () => [...query(".pp-counters").querySelectorAll("b")].map(b => b.textContent);
  try {
    for (let i = 0; i < 9; i++) await click("下一课");
    await until("优势加权");
    await click("优势加权");
    await click("五步权重示例");
    assert.deepEqual(counters(), ["0.80", "0.95", "0"]);
    await click("多环境采集");
    await click("清空采集");
    await click("采集一行");
    await click("故障定位");
    await click("补齐采集与逆推");
    await click("复制实验 03");
    await click("检验重置后奖励 +5");
    assert.deepEqual(counters(), ["0.80", "0.80", "0"]);
    assert.equal(query(".ga-impact").querySelectorAll("[data-affected=true]").length, 1);
    assert.match(query(".ga-impact [data-affected=true]").textContent, /\+5\.00/);
    assert.ok(query(".ga-impact [data-error=true]"));
    await click("仅新回合首行");
    assert.match(query("#gae-diagnose .pp-prediction [role=status]").textContent, /3\.6800/);
    await click("闭环评估");
    assert.match(query("#gae-replay .q-start").textContent, /第 0 轮/);
    await click("前往五组训练");
    await click("五组更新 1 轮");
    await until("保留评估摘要");
    const gradients = () => query("table[aria-label=五组梯度]").textContent;
    const record = gradients();
    assert.match(record, /-261\.26601/);
    await click("实验引导");
    await toggle("#gae-mix .ga-switch button");
    assert.deepEqual(counters(), ["0.00", "0.80", "1"]);
    await click("实验引导");
    await toggle("#gae-replay input[type=checkbox]");
    await click("两者相同");
    assert.ok(query("#gae-replay .pp-prediction [role=status]"));
    await toggle("#gae-replay input[type=checkbox]");
    assert.equal(query("#gae-replay .pp-prediction [role=status]"), null);
    assert.equal(gradients(), record);
    assert.deepEqual(counters(), ["0.00", "0.80", "1"]);
    assert.equal(app.lab.sessionsCreated, 0);
  } finally {
    await app.close();
  }
});

test("第 11 课多步展开、采集、逆推、梯度与跨协议摘要独立",async()=>{
  const app=await openKnee();
  const {click,until,content,query,toggle}=app;
  try {
    for(let i=0;i<9;i++) await click("下一课");
    await until("实验引导");
    await click("实验引导");
    assert.match(content(),/0\.919172/);
    await click("五步权重示例");
    assert.match(content(),/40\.960%/);
    await click("清空采集");
    await click("采集一行");
    assert.match(content(),/已采 1 \/ 8/);
    await click("显示完整批次");
    await click("清除递推");
    await click("逆推一行");
    assert.match(content(),/逆推 1 \/ 8/);
    await click("显示完整批次");
    await click("检验重置后奖励 +5");
    assert.ok(query('.ga-grid [data-wrong=true]'));
    await click("清除故障与偏移");
    assert.equal(query('.ga-grid [data-wrong=true]'),null);
    await click("五组更新 1 轮");
    await until("保留评估摘要");
    assert.match(content(),/-261\.26601/);
    await click("保留评估摘要");
    await click("重置五组");
    assert.ok(query('table[aria-label=多种子摘要]'));
    await toggle('table[aria-label=多环境采集矩阵] button');
    assert.match(content(),/第 1 行 · 环境 0/);
    assert.equal(app.lab.sessionsCreated,0);
  } finally {
    await app.close();
  }
});

test("第 12 课单页展示十项实验，引导开关保留操作、原理与观测位置", async () => {
  const app = await openKnee();
  const { click, query, toggle, change } = app;
  try {
    for (let i = 0; i < 10; i++) await click("下一课");
    const guide = query('.pp-rail [role=switch]');
    const units = () => [...query(".pp-content").querySelectorAll(".pp-unit:not([hidden])")];
    const original = units();
    assert.equal(original.length, 10);
    assert.equal(query(".q-modes"), null);
    assert.equal(guide.getAttribute("aria-checked"), "true");
    assert.ok(original.every(unit => unit.querySelector(".ppo-help")));
    assert.equal(query(".q-manual").open, false);
    await click("取决于优势");
    const feedback = () => query("#ppo-sample .pp-prediction [role=status]");
    assert.equal(feedback(), null);
    await click("回看更新前");
    assert.equal(query("#ppo-sample input").value, "0");
    assert.match(feedback().textContent, /与预测不符.*1\.00000/);
    await click("第 10 批");
    assert.equal(feedback(), null);
    const selected = query("#ppo-sample .kn-math").textContent;
    await click("裁剪规则");
    await click("斜率非零");
    assert.equal(query("#ppo-clip [role=status]"), null);
    await click("反号验证");
    const result = query("#ppo-clip .ppo-verdict").textContent;
    assert.match(result, /预测正确.*0\.000 → -2\.000/);
    const slider = query("#ppo-clip input");
    assert.equal(slider.value, "-2");
    await click("实验引导");
    assert.equal(guide.getAttribute("aria-checked"), "false");
    assert.equal(query(".ppo-help"), null);
    assert.equal(query("#ppo-clip input"), slider);
    assert.equal(units().length, 10);
    assert.ok(units().every((node,i) => node === original[i]));
    assert.match(query(".pp-menu [aria-current]").textContent, /裁剪规则/);
    const manual = query("#lesson-theory");
    const formulas = node => [...node.querySelectorAll(".formula annotation")].map(el => el.textContent);
    const examples = node => [...node.querySelectorAll(".theory-example h4")].map(el => el.textContent);
    assert.equal(formulas(manual).length, 29);
    assert.equal(examples(manual).length, 7);
    for (const unit of original) await toggle("#" + unit.id + " .pp-brief button");
    assert.deepEqual(original.flatMap(formulas), formulas(manual));
    assert.deepEqual(original.flatMap(examples), examples(manual));
    await toggle("#ppo-clip .pp-notes summary");
    await click("实验引导");
    assert.ok(query("#ppo-clip .pp-notes details").open);
    assert.equal(query("#ppo-clip .ppo-verdict").textContent, result);
    await click("重新预测");
    await click("斜率为零");
    await click("优势反号");
    assert.match(query("#ppo-clip .ppo-verdict").textContent, /预测正确.*-2\.000 → 0\.000/);
    await click("下折点");
    assert.equal(query("#ppo-clip .ppo-verdict"), null);
    assert.match(query("#ppo-clip .ppo-help").textContent, /左斜率/);
    await change(".pp-rail select", "sample");
    assert.match(query(".pp-menu [aria-current]").textContent, /动作密度/);
    assert.equal(query("#ppo-sample .kn-math").textContent, selected);
    await click("完整讲义");
    assert.ok(query(".q-manual").open);
  } finally {
    await app.close();
  }
});

test("第 12 课回看不重复计算，续算从最新检查点开始，重置只作用于本组", async () => {
  const app = await openKnee();
  const { click, query, until } = app;
  try {
    for (let i = 0; i < 10; i++) await click("下一课");
    await click("固定批次");
    await click("计算至第 8 次");
    const read = () => query("table[aria-label=六种固定批次优化]").textContent;
    const eighth = read();
    await click("回看第 4 次");
    assert.notEqual(read(), eighth);
    const position = () => query(".pp-checkpoints [role=status]").textContent;
    assert.match(position(), /已计算至第 8 次.*当前查看第 4 次/);
    await click("实验引导");
    await click("五组更新 1 轮");
    await until("保留评估摘要");
    await click("实验引导");
    assert.match(position(), /已计算至第 8 次.*当前查看第 4 次/);
    await click("计算第 9 次更新");
    assert.match(position(), /已计算至第 9 次.*当前查看第 9 次/);
    await click("回看第 8 次");
    assert.equal(read(), eighth);
    await click("重置六组");
    assert.match(position(), /已计算至第 0 次/);
    assert.match(query(".pp-counters").textContent, /已训练 1 轮/);
    await click("闭环评估");
    assert.match(query("#ppo-replay table").textContent, /768/);
    await click("均未停稳");
    assert.match(query("#ppo-replay .pp-prediction [role=status]").textContent, /判断正确/);
    await app.toggle("#ppo-replay input[type=checkbox]");
    assert.equal(query("#ppo-replay .pp-prediction [role=status]"), null);
    assert.match(query(".pp-counters").textContent, /已训练 1 轮/);
  } finally {
    await app.close();
  }
});

test("第 12 课的密度、梯度、固定批次与五组训练彼此独立",async()=>{
  const app=await openKnee();
  const {click,until,content,query}=app;
  try {
    for(let i=0;i<10;i++) await click("下一课");
    await until("第 10 批");
    assert.match(content(),/1\.449430/);
    await click("实验引导");
    await click("稀有动作 C");
    assert.match(query('table[aria-label=离散重加权]').textContent,/50\.0000/);
    await click("第 10 批");
    assert.match(content(),/32 \/ 768/);
    await click("代入实验 01");
    await click("同点等密度");
    assert.match(query('table[aria-label=四条梯度分叉]').textContent,/1\.345526/);
    await click("计算至第 4 次");
    const fixed=()=>query('table[aria-label=六种固定批次优化]').textContent;
    assert.match(fixed(),/0\.10804/);
    const before=fixed();
    await click("五组更新 1 轮");
    await until("保留评估摘要");
    assert.match(query('table[aria-label=五种独立训练]').textContent,/768/);
    await click("保留评估摘要");
    await click("重置五组");
    assert.ok(query('table[aria-label=多种子摘要]'));
    assert.equal(fixed(),before);
    assert.equal(app.lab.sessionsCreated,0);
  } finally {
    await app.close();
  }
});
