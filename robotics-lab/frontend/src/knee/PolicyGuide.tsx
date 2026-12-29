// 第 09 课的前两项实验独立运行。实验 03–06 共用同一个策略训练器。
import { createGuide } from "./ExperimentGuide";

const path = [
  { id: "brake", title: "单步制动", scope: "冻结 DQN", effect: "只替换第 86 步的力矩，后续动作由原网络根据新状态计算。", concepts: [0] },
  { id: "density", title: "高斯采样", scope: "独立分布", effect: "只改变直方图的分布和样本。训练使用实验 05 的初始标准差和种子。", concepts: [1, 2, 3, 4, 5, 6] },
  { id: "paths", title: "轨迹与基线", scope: "批次回看", effect: "实验 03、04 共用批次、轨迹和步号。切换记录不会重新采样。", concepts: [7, 8, 9, 10, 11] },
  { id: "gradient", title: "梯度与更新", scope: "试算与训练", effect: "差分和单项试算只改副本。「更新 1 轮」用首批执行一次 Adam，计入实验 05。", concepts: [12, 13, 14, 15, 16, 17], exercise: true },
  { id: "train", title: "连续策略训练", scope: "整批更新", effect: "首批只用一次，后续每轮重新采集。回看旧检查点时，续训仍从最新参数开始。", concepts: [18] },
  { id: "replay", title: "闭环评估", scope: "冻结回放", effect: "读取实验 05 的检查点。改变初态、采样方式或扰动不会增加训练步数。", concepts: [19] },
] as const;

export const { Guide: PolicyGuide, Unit: PolicyUnit, Jump, Prediction } = createGuide(path);
