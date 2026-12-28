// 第 11 课按实验编号组织讲义，标明每一步读取的记录和可改变的量。
import { createGuide } from "./ExperimentGuide";

const path = [
  { id: "horizon", title: "评价步数", scope: "固定轨迹", effect: "固定动作和奖励，只改变评价长度或读取的 Critic 检查点。", concepts: [0, 1] },
  { id: "expand", title: "多步抵消", scope: "逐项复算", effect: "与实验 01、03 共用起始动作、评价步数和 Critic。", concepts: [2, 3, 4, 5] },
  { id: "mix", title: "优势加权", scope: "单条试算", effect: "这里的 λ 只改变本段的权重和评分。矩阵与五组训练各自取值。", concepts: [6, 7, 8, 9, 10] },
  { id: "variance", title: "偏差与方差", scope: "重复采样", effect: "沿用实验 01 的首步和 Critic，重新采样到任务结束。五种 λ 共用样本，不更新网络。", concepts: [11, 12, 13] },
  { id: "collect", title: "多环境采集", scope: "独立批次", effect: "按行采集，按列逆推。实验 06 读取这批记录，实验 07 另行采集。", concepts: [14, 15] },
  { id: "diagnose", title: "故障定位", scope: "矩阵试算", effect: "只改实验 05 的评分副本。复制 λ 只生效一次，不会联动两个滑块。", concepts: [16], exercise: true },
  { id: "train", title: "五组训练", scope: "在线训练", effect: "五组各自采集并更新 Actor 和 Critic，不读取实验 03、06 的 λ 或试算记录。", concepts: [17, 18] },
  { id: "replay", title: "闭环评估", scope: "冻结回放", effect: "只读实验 07 的检查点。切换初态、施加扰动或按策略采样均不增加训练轮数。", concepts: [19] },
] as const;

export const { Guide: GaeGuide, Unit: GaeUnit, Jump, Prediction } = createGuide(path);
