// 第 12 课：样本推导、固定旧批次优化与重新采集训练使用独立的实验状态。
import { PpoTrace } from "./PpoTrace";
import { PpoFixed } from "./PpoFixed";
import { PpoTrainingLab } from "./PpoTrainingLab";
import "./ppo.css";

export function PpoLab() {
  return <><PpoTrace/><PpoFixed/><PpoTrainingLab/></>;
}
