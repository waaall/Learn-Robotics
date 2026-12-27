// 第 11 课入口：固定记录、矩阵诊断与实际训练分别管理，离开课时取消待执行任务。
import { useEffect, useState } from "react";
import { GaeTrace } from "./GaeTrace";
import { GaeBufferLab } from "./GaeBufferLab";
import { GaeTrainingLab } from "./GaeTrainingLab";
import { referenceData, type ReferenceData } from "./gaeProbe";
import "./gae.css";

export function GaeLab() {
  const [data,setData]=useState<ReferenceData>();
  useEffect(()=>{
    const timer=setTimeout(()=>setData(referenceData()),0);
    return ()=>clearTimeout(timer);
  },[]);
  if(!data) return <section className="kn-analysis panel" role="status">正在复现第 10 课首批与 MC 单训检查点…</section>;
  return <>
    <GaeTrace data={data}/>
    <GaeBufferLab data={data}/>
    <GaeTrainingLab/>
  </>;
}
