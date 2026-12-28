// 第 12 课的实验顺序与原理索引。切换学习模式只改变实验的可见范围。
import { createGuide } from "./ExperimentGuide";

// 原理索引沿用课时数据的排列。操作提示、公式和 Python 算例均从同一课时读取。
const path = [
  { id: "sample", title: "动作密度", scope: "记录回看", effect: "查看预先复算的更新记录，不执行新训练。", concepts: [0, 1] },
  { id: "importance", title: "重要性采样", scope: "独立抽样", effect: "只对三个离散动作抽样，不使用膝关节训练数据。", concepts: [2, 3, 4] },
  { id: "ratio", title: "连续密度比", scope: "分布试算", effect: "读取实验 01 的动作，调整分布不会改动检查点。", concepts: [5, 6, 7, 8, 9] },
  { id: "first", title: "首次更新", scope: "独立复算", effect: "沿用实验 01 的批次，从该批起点分别复算一次更新。", concepts: [10, 11] },
  { id: "clip", title: "裁剪规则", scope: "单项试算", effect: "仅在点击代入时复制实验 01 的优势与比值。这里的 ε 不传给训练。", concepts: [12, 13, 14, 15, 16] },
  { id: "gradient", title: "梯度分叉", scope: "独立复算", effect: "四条分支从同一检查点出发，均不写回原记录。", concepts: [17, 18, 19, 20] },
  { id: "kl", title: "KL 散度", scope: "分布试算", effect: "读取实验 01 的观测，在本实验中改变分布和抽样数。", concepts: [21, 22, 23, 24, 25] },
  { id: "fixed", title: "固定批次", scope: "固定批次更新", effect: "复用一批旧动作，只更新 Actor。回看历史不会回退优化器。", concepts: [26] },
  { id: "train", title: "重新采集", scope: "在线训练", effect: "五组各自采集并更新 Actor 和 Critic，不继承实验 08 的参数。", concepts: [27] },
  { id: "replay", title: "闭环评估", scope: "冻结回放", effect: "读取实验 09 的检查点。扰动、采样和回放都不会增加训练轮数。", concepts: [28], exercise: true },
] as const;

export const { Guide: PpoGuide, Unit: PpoUnit, Jump, Prediction } = createGuide(path);
