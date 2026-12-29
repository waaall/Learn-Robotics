// 第 09 课：核对单步力矩替换的闭环后果，以及固定噪声下两种坐标中的区间频率。
import test, { after } from "node:test";
import assert from "node:assert/strict";
import { act, createElement } from "react";
import { mountApp } from "./helpers/app-harness.mjs";
import { loadFrontendModule } from "./helpers/frontend-module.mjs";

const loaded = await loadFrontendModule("/src/knee/PolicyLab.tsx");
after(() => loaded.close());

test("连续制动与分布实验相互独立；同一批样本更换坐标后保留区间计数", async () => {
  const lesson = { mode: "policy", steps: [], concepts: [] };
  const app = await mountApp(() => createElement(loaded.module.PolicyLab, { lesson }));
  await app.click("自由实验");
  const { document, HTMLInputElement, Event } = app.dom.window;
  const [brake, density] = document.querySelectorAll(".kn-analysis");
  const read = () => density.querySelector(".kn-callout").textContent;
  const first = () => density.querySelector(".kn-math").textContent;
  try {
    // 调整 σ 仍使用同一个标准正态样本；切换随机序列时首个样本随之变化。
    const original = first();
    assert.match(original, /0\.648692.*4\.265611/);
    assert.match(read(), /1533 \/ 4096.*37\.573%.*0\.00%/);
    const slider = density.querySelector('input[aria-label="标准差 σ"]');
    await app.flush(() => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(slider,"1");
      slider.dispatchEvent(new Event("input",{ bubbles:true }));
    });
    assert.match(first(), /0\.648692.*6\.250379/);
    assert.match(read(), /472 \/ 4096.*9\.69%/);
    const changed = first();
    await app.click("换一批噪声");
    assert.notEqual(first(), changed);
    await app.click("恢复初始分布");
    assert.equal(first(), original);
    for (const plot of density.querySelectorAll("svg")) {
      const bins = [...plot.querySelectorAll("title")].map(t => t.textContent.match(/(\d+) 项，其中 (\d+) 项/));
      for (const i of [1,2]) assert.equal(bins.reduce((n,b) => n+Number(b[i]),0), i === 1 ? 4096 : 1533);
    }

    // 等待真实 DQN 训练完成；替换为中间力矩后，本步速度通过，之后仍会超速。
    for (let i = 0; i < 250 && !app.button("3 N·m"); i++) {
      await act(() => new Promise(resolve => setTimeout(resolve,20)));
    }
    const result = () => brake.querySelector(".kn-callout").textContent;
    assert.match(result(), /第 86 步末角速度 -0\.16509.*0\.20866/);
    await app.click("3 N·m");
    assert.match(result(), /0\.00027.*合格.*0\.25071.*未连续停稳/);
    await app.click("4 N·m");
    assert.match(result(), /0\.16563.*超速/);
    assert.equal(first(), original);
  } finally {
    await app.close();
  }
});
