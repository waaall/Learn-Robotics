// 沿已记录的轨迹逆序更新 Q 值，保留每步的奖励、输入估计和写入结果。
import { useState } from "react";
import { backupTrace } from "./cart-learning";
import { actionNames, Equation } from "./cart-lab";
import { label, track } from "./cart-model";
import "./cart-replay.css";

export function ValueReplay() {
  const [withCosts, mode] = useState(false);
  const [count, seek] = useState(0);
  const trace = backupTrace(withCosts);
  const length = trace.length;
  // 游标之前的更新才可见；退回一步同时还原高亮、表格与算式。
  const current = trace[count - 1];
  const next = trace[count];
  const route = trace.slice().reverse();
  const goal = trace[0].row.next.x;
  const active = current?.row;
  return (
    <>
      <p>
        箭头表示“把右边算出的分数写进左边的格子”。先看这步得了多少分，再到下一状态
        s′ 的三个动作 a′ 中找最高分，加在一起。到达终点就没有下一步，第二项取
        0。这里未来每一分都按原值计算。
      </p>
      <p>
        <b>先走完，再回看。</b>小车已从 0 右推一次，随后一路滑行到 {goal}
        。从最后一步开始回看，每次只改一个格子。向左传的是未来收益的估计，小车没有倒着开，环境也没有重新发奖金。
      </p>
      <div className="intro-work value-replay">
        <div className="cart-tools" role="group" aria-label="回看计分方式">
          {[false, true].map((costs) => (
            <button
              key={String(costs)}
              className="button"
              aria-pressed={withCosts === costs}
              onClick={() => {
                if (costs !== withCosts) {
                  mode(costs);
                  seek(0);
                }
              }}
            >
              {costs ? "终点奖金 + 过程成本" : "只给终点奖金"}
            </button>
          ))}
        </div>
        <p>
          {withCosts
            ? "恢复原规则：每步扣 " +
              track.cost +
              " 分，施力再扣 " +
              track.effort +
              " 分。"
            : "先去掉时间和推力成本，只有最后一步获得 " + track.bonus + " 分。"}
          切换规则会从零开始。
        </p>
        <div className="replay-direction">
          <b>小车运动 →</b>
          <b>← 价值更新</b>
        </div>
        <div
          className="replay-track"
          role="list"
          aria-label="轨迹中每个动作的即时奖励与估计分"
        >
          {route.map(({ row, t, reward, value, old }) => {
            const done = t >= length - count;
            return (
              <div
                key={t}
                role="listitem"
                className="replay-cell"
                data-done={done}
                aria-current={current?.t === t ? "step" : undefined}
              >
                <b>位置 {row.state.x}</b>
                <span>{row.action === 1 ? "右推" : "滑行"}</span>
                <span>r {reward}</span>
                <strong>Q {done ? value : old}</strong>
                <small>
                  {current?.t === t
                    ? "刚更新"
                    : done
                      ? "已更新"
                      : next?.t === t
                        ? "下一格"
                        : "待更新"}
                </small>
              </div>
            );
          })}
          <div className="replay-cell replay-end" role="listitem">
            <b>终点 {goal}</b>
            <span>结束</span>
            <span>未来</span>
            <strong>0 分</strong>
            <small>无动作</small>
          </div>
        </div>
        <div className="cart-tools">
          <button
            className="button"
            disabled={!count}
            onClick={() => seek(count - 1)}
          >
            上一步
          </button>
          <button
            className="button primary"
            disabled={!next}
            onClick={() => seek(count + 1)}
          >
            单步更新{next ? " · 位置 " + next.row.state.x : ""}
          </button>
          <button className="button" onClick={() => seek(0)}>
            重置回传
          </button>
          <b>
            {count} / {length}
          </b>
        </div>
        <div aria-live="polite">
          {current && active ? (
            <>
              <strong>
                位置 {active.state.x} → {active.next.x}　
                {actionNames[current.action + 1]}　Q：{current.old} →{" "}
                {current.value}
              </strong>
              <p>
                更新前状态 {label(active.state)}，本步奖励 {current.reward} 分。
                {active.end ? (
                  "下一状态是终点，未来收益为 0。"
                ) : (
                  <>
                    下一状态 {label(active.next)} 的左推、滑行、右推估计依次为{" "}
                    {current.nextValues.join("、")}，取最高分 {current.future}。
                  </>
                )}
              </p>
              <Equation
                tex={String.raw`Q(s_{${current.t}},${current.action})\leftarrow ${current.reward}+${active.end ? "0" : "\\max(" + current.nextValues.join(",") + ")"}=${current.value}`}
              />
              <p>
                {active.end ? (
                  "最后一步的分数已经写入表中。下一次更新会读取这个分数。"
                ) : next ? (
                  "这一步没有到达终点。它的估计分包含了从下一位置继续前进的收益。"
                ) : (
                  <>
                    起点右推当下得 {current.reward} 分，后续估计为{" "}
                    {current.future} 分，合计 {current.value} 分。
                    {withCosts
                      ? "这与上一段「只推一次」的总回报一致。"
                      : "切换到「终点奖金 + 过程成本」，再回看同一条轨迹。"}
                  </>
                )}
              </p>
            </>
          ) : (
            <p>
              上排 r 记录每次动作实际得到的奖励，下排 Q
              是可修改的估计。先点「单步更新」，算出从位置 {next.row.state.x}{" "}
              到终点的动作价值。
            </p>
          )}
        </div>
      </div>
      <p>
        这里每个位置只展示轨迹中执行的那个动作。其余动作没有试过，估计暂为
        0，并不表示真实收益为
        0。这次倒序回看利用了完整记录，不能据此断定所有动作的优劣。下一段从空表开始，按实际运动顺序边走边学。
      </p>
    </>
  );
}
