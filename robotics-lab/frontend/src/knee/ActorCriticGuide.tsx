// 第 10 课：按原讲义顺序连接六个实验。分支、单训与联合训练有各自的数据来源。
import { createGuide } from "./ExperimentGuide";

const path = [
  { id: "paths", title: "同起点轨迹", scope: "原批次回看", effect: "实验 01–04 共用选中的轨迹和步号。切换记录不更新网络。", concepts: [0, 1] },
  { id: "branches", title: "同状态分支", scope: "配对采样", effect: "只替换 Q 分支的首步力矩，原轨迹和训练集保持不变。", concepts: [2, 3, 4, 5, 6] },
  { id: "critic", title: "Critic 单训", scope: "只更新价值网络", effect: "冻结 Actor，用独立数据拟合 MC 和 TD 两份 Critic。实验 04 读取所选网络。", concepts: [7, 8, 9, 10, 11] },
  { id: "td", title: "一步 TD 误差", scope: "后继估值试算", effect: "读取实验 03 的当前参数。偏移只改变本页的 TD 目标和评分，不写回网络。", concepts: [12, 13, 14, 15], exercise: true },
  { id: "train", title: "三组联合训练", scope: "重新采集训练", effect: "三组独立更新策略。MC 和 TD 各自初始化 Critic，不继承实验 03 的参数或 04 的偏移。", concepts: [16, 17, 18, 19, 20] },
  { id: "replay", title: "闭环评估", scope: "冻结回放", effect: "只读取实验 05 的策略检查点。评估时不调用 Critic，采样和扰动不增加训练轮数。", concepts: [21] },
] as const;

export const { Guide: ActorCriticGuide, Unit: AcUnit, Jump, Prediction } = createGuide(path);
