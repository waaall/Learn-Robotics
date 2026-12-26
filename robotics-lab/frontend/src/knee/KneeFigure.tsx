// 单关节实验的剖面示意：小腿与足部作为一个刚体，绕固定膝轴旋转。
import { useId } from "react";

type KneeFigureProps = {
  q: number;
  dq: number;
  goal: number;
  torque: number;
  compareQ?: number;
};

const current = "#167a80";
const reference = "#4859ad";
const comparison = "#c47430";
const degrees = (angle: number) => angle * 180 / Math.PI;
const rotation = (angle: number) => `rotate(${-degrees(angle)})`;

// 竖直向下为零位。屏幕纵轴向下，正角对应 SVG 的负旋转。
function radialPoint(angle: number, radius: number) {
  return { x: radius * Math.sin(angle), y: radius * Math.cos(angle) };
}

const shank = "M-19 9 L-18 35 -11 114 -7 125 H7 L11 114 18 35 19 9 Z";
const foot = "M-13 127 H12 L17 143 15 149 H-45 L-48 145 -44 139 -23 134 Z";

function Protractor() {
  return (
    <g>
      <path d="M-168 0a168 168 0 0 0 336 0" stroke="#a7bbc9" fill="none" />
      <path d="M-85 0a85 85 0 0 0 170 0 M-158 0H158" fill="none" stroke="#d5e2e8" strokeDasharray="3 5" />
      <path d="M0 0V176" stroke="#8298a8" strokeWidth="1.5" strokeDasharray="5 4" />
      {Array.from({ length: 37 }, (_, i) => {
        const angle = (i - 18) * 5;
        const major = angle % 30 === 0;
        const { x, y } = radialPoint(angle * Math.PI / 180, 193);
        return (
          <g key={angle}>
            <path transform={`rotate(${-angle})`} d={`M0 168v${major ? 9 : 4}`}
              stroke={major ? "#6b8599" : "#afc0cd"} strokeWidth={major ? 1.6 : 1} />
            {major && Math.abs(angle) < 90 && (
              <text x={x} y={y + 5} textAnchor="middle" fill="#4d6578">
                {angle > 0 ? "+" : ""}{angle}°
              </text>
            )}
          </g>
        );
      })}
    </g>
  );
}

function Shank({ id }: { id: string }) {
  return (
    <g strokeLinejoin="round">
      <path d={shank} fill={`url(#${id}-metal)`} stroke="#3a586c" strokeWidth="1.5" />
      <path d="M-12 25H12V37L7 106H-7L-12 37Z" fill={`url(#${id}-shell)`} stroke="#0b6169" />
      <path d="M-8 30L-4 100" stroke="#a6e8e4" strokeOpacity=".6" strokeWidth="1.5" />
      <path d="M-5 36H6 M-5 41H6 M-5 46H6 M-3 94H4 M-3 99H4"
        stroke="#13525f" strokeLinecap="round" strokeWidth="2.5" />
      <rect x="-10" y="112" width="20" height="19" rx="3" fill="#4b6475" stroke="#263f52" />
      <path d={foot} fill={`url(#${id}-metal)`} stroke="#314e63" strokeWidth="1.5" />
      <path d="M-48 144H17L15 149H-45Z" fill="#263f52" />
      <path d="M-38 141L-20 136H-13" stroke={current} strokeWidth="3" fill="none" />
      <circle cy="128" r="10" fill="#d2dfe5" stroke="#344e60" strokeWidth="2" />
      <circle cy="128" r="5" fill={current} />
      <path d="M0 151V168" stroke={current} strokeWidth="2" />
      <circle cy="168" r="4.5" fill={current} stroke="#fff" strokeWidth="1.5" />
    </g>
  );
}

function Pivot({ id, torque }: { id: string; torque: number }) {
  return (
    <g>
      <circle r="23" fill="#203d50" stroke="#fff" strokeWidth="2" />
      <circle r="18" fill={`url(#${id}-metal)`} stroke="#b9cdd7" />
      {[0, 90, 180, 270].map(angle =>
        <circle key={angle} transform={`rotate(${angle})`} cy="14" r="2" fill="#425c6d" />)}
      <circle r="10" fill="#284a5d" />
      <circle r="6" fill="#acc2ce" />
      <path d="M-14 -18L-25 -39H-94" stroke="#6b8599" fill="none" />
      <text x="-100" y="-34" textAnchor="end">固定膝轴</text>
      <text x="-65" y="-10" textAnchor="end" fill="#274b6f">
        {torque === 0 ? "零力矩" : torque > 0 ? "正力矩" : "负力矩"}
      </text>
      {/* 正力矩使角度增加，箭头方向不随运动方向改变。 */}
      {torque !== 0 && (
        <g transform={torque > 0 ? undefined : "scale(1 -1)"} strokeLinecap="round">
          <path d="M-27 -23A35.47 35.47 0 0 0 -31 17" stroke="white" strokeWidth="6" fill="none" />
          <path d="M-27 -23A35.47 35.47 0 0 0 -31 17" stroke="#274b6f" strokeWidth="3" fill="none" />
          <path d="M-38 17L-25 26 -27 11Z" fill="#274b6f" stroke="white" strokeWidth="1" />
        </g>
      )}
    </g>
  );
}

export function KneeFigure({ q, dq, goal, torque, compareQ }: KneeFigureProps) {
  const id = useId();
  const hasComparison = compareQ !== undefined;
  const caption = `固定膝轴，角度 ${degrees(q).toFixed(1)}°，角速度 ${dq.toFixed(2)} rad/s，`
    + `目标 ${degrees(goal).toFixed(1)}°，力矩 ${torque.toFixed(2)} N·m`
    + (hasComparison ? `，对照角度 ${degrees(compareQ).toFixed(1)}°` : "");

  return (
    <svg viewBox="0 0 414 312" role="img" aria-label={caption} fontSize="15" fill="#29485e"
      style={{ display: "block", width: "100%", minHeight: 246, maxHeight: 346, background: "#f2f7fa", borderRadius: 6 }}>
      <defs>
        <linearGradient id={`${id}-metal`}>
          <stop stopColor="#879fae" /><stop offset=".26" stopColor="#e8f0f4" />
          <stop offset=".65" stopColor="#b6cad5" /><stop offset="1" stopColor="#718c9f" />
        </linearGradient>
        <linearGradient id={`${id}-shell`}>
          <stop stopColor="#339b9e" /><stop offset=".5" stopColor={current} /><stop offset="1" stopColor="#095360" />
        </linearGradient>
        <g id={`${id}-mass`}>
          <circle r="8" fill="#fff" stroke="#173449" strokeWidth="1.5" />
          <path d="M0 0V-8A8 8 0 0 1 8 0ZM0 0V8A8 8 0 0 1 -8 0Z" fill="#173449" />
        </g>
      </defs>
      <g transform="translate(207 72)">
        <Protractor />
        <path d="M-21 -56H21L14 -16H-14Z" fill={`url(#${id}-metal)`} stroke="#526c80" />
        <path d="M-10 -53H10L7 -30H-7Z" fill="#416175" />
        <rect x="-38" y="-62" width="76" height="10" rx="2" fill="#314f64" />
        <path d="M-31 -57h6M25 -57h6" stroke="#bdd1dc" strokeWidth="4" strokeLinecap="round" />
        <path d="M0 0V168" stroke={reference} strokeWidth="2" strokeDasharray="6 4" transform={rotation(goal)} />
        <g transform={rotation(q)}><Shank id={id} /></g>
        {/* 重合处保留对照轮廓，避免参考姿态完全被遮挡。 */}
        {hasComparison && (
          <g transform={rotation(compareQ)} stroke={comparison} fill={comparison} fillOpacity=".08" strokeWidth="1.8">
            <path d={shank} strokeDasharray="5 3" />
            <path d={foot} strokeDasharray="5 3" />
            <path d="M0 149V162" strokeDasharray="3 3" />
            <circle cy="168" r="6" fill="none" />
          </g>
        )}
        <use href={`#${id}-mass`} {...radialPoint(q, 72)} />
        <path d="M0 157L11 168 0 179 -11 168Z" transform={rotation(goal)}
          fill="none" stroke={reference} strokeWidth="2" />
        <Pivot id={id} torque={torque} />
      </g>
      <g transform={`translate(${hasComparison ? 36 : 84} 291)`}>
        <circle r="5" fill={current} /><text x="13" y="5">实际</text>
        <path d="M81 0H109 M95 -6L101 0 95 6 89 0Z" stroke={reference} strokeWidth="2" fill="#f2f7fa" />
        <text x="114" y="5">目标</text>
        <use href={`#${id}-mass`} x="193" /><text x="208" y="5">质心</text>
        {hasComparison && (
          <>
            <path d="M274 0H301" stroke={comparison} strokeWidth="2.4" strokeDasharray="5 3" />
            <text x="308" y="5">对照</text>
          </>
        )}
      </g>
    </svg>
  );
}
