import { useMemo, useState, useEffect } from "react";
import { useInspectionData } from "./useInspectionData";
import { useModels, formatModelName } from "./useModels";
import ModelSelector from "./ModelSelector";
import UnityPanel from "./UnityPanel";
import { XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, PieChart, Pie, Cell, BarChart, Bar, AreaChart, Area } from "recharts";

// ── Constants ──
const DEFECT_TYPES = ["Bent", "Color", "Flip", "Scratch"];
const DEFECT_COLORS = { Good: "#22c55e", Bent: "#f97316", Color: "#a855f7", Flip: "#3b82f6", Scratch: "#ef4444" };
const STATUS_LABELS = { Good: "양품", Bent: "휘어짐", Color: "색상이상", Flip: "뒤집힘", Scratch: "스크래치" };

// ── Gauge Component ──
function Gauge({ value, label, unit = "%", target, size = 110 }) {
  const r = (size - 16) / 2;
  const c = Math.PI * r;
  const numericValue = typeof value === "number";
  const pct = numericValue ? Math.min(value / 100, 1) : 0;
  const color = !numericValue ? "#64748b" : value >= (target || 95) ? "#22c55e" : value >= (target || 95) * 0.95 ? "#eab308" : "#ef4444";

  return (
    <div className="flex flex-col items-center">
      <svg width={size} height={size / 2 + 20} viewBox={`0 0 ${size} ${size / 2 + 20}`}>
        <path d={`M 8,${size / 2 + 8} A ${r},${r} 0 0 1 ${size - 8},${size / 2 + 8}`} fill="none" stroke="#1e293b" strokeWidth="8" strokeLinecap="round" />
        <path d={`M 8,${size / 2 + 8} A ${r},${r} 0 0 1 ${size - 8},${size / 2 + 8}`} fill="none" stroke={color} strokeWidth="8" strokeLinecap="round" strokeDasharray={`${c * pct} ${c}`} style={{ transition: "stroke-dasharray 0.8s ease" }} />
        <text x={size / 2} y={size / 2 + 4} textAnchor="middle" fill="#f8fafc" fontSize="19" fontWeight="700" fontFamily="'JetBrains Mono','SF Mono',monospace">{numericValue ? value.toFixed(1) : "N/A"}{numericValue ? unit : ""}</text>
      </svg>
      <span style={{ fontSize: 12, color: "#b8c2d6", marginTop: -4 }}>{label}</span>
    </div>
  );
}

// ── Stat Card ──
function StatCard({ label, value, sub, color = "#22c55e", icon }) {
  return (
    <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 10, padding: "14px 16px", flex: 1, minWidth: 140 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <span style={{ color: "#b8c2d6", fontSize: 12, fontWeight: 700, textTransform: "uppercase", letterSpacing: 1 }}>{label}</span>
        <span style={{ fontSize: 14 }}>{icon}</span>
      </div>
      <div style={{ fontSize: 28, fontWeight: 800, color, marginTop: 6, fontVariantNumeric: "tabular-nums", fontFamily: "'JetBrains Mono','SF Mono',monospace" }}>{value}</div>
      {sub && <div style={{ fontSize: 12, color: "#b8c2d6", marginTop: 2 }}>{sub}</div>}
    </div>
  );
}

// ── Defect Heatmap ──
function getDefectGridCell(defect, index) {
  const source = `${defect.id}-${defect.timestamp}-${defect.groundTruth}-${index}`;
  let hash = 0;
  for (let i = 0; i < source.length; i++) {
    hash = (hash * 31 + source.charCodeAt(i)) % 9973;
  }
  return {
    r: hash % 5,
    c: Math.floor(hash / 5) % 5,
  };
}

function DefectHeatmap({ defects }) {
  const grid = Array.from({ length: 5 }, () => Array(5).fill(0));
  defects.forEach((defect, index) => {
    const { r, c } = getDefectGridCell(defect, index);
    grid[r][c]++;
  });
  const max = Math.max(1, ...grid.flat());

  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 3, padding: 8 }}>
      {grid.flat().map((v, i) => {
        const intensity = v / max;
        const bg = intensity === 0 ? "#0f172a" : `rgba(239, 68, 68, ${0.15 + intensity * 0.85})`;
        return <div key={i} style={{ aspectRatio: "1", background: bg, borderRadius: 4, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 11, color: intensity > 0.4 ? "#fff" : "#8b98ad", fontWeight: 600 }}>{v > 0 ? v : ""}</div>;
      })}
    </div>
  );
}

// ── Main Dashboard ──
export default function Dashboard() {
  const { products, statistics, connected, ready, resetHistory, downloadCsv, downloadPdf } = useInspectionData(1000);
  // 활성 모델은 서버가 들고 있다. 로컬 state 로 두면 대시보드 표시와
  // 실제 추론 모델이 어긋날 수 있다.
  const {
    models: availableModels,
    active: activeModel,
    selectModel,
    switching: modelSwitching,
    error: modelError,
  } = useModels();

  // 10건 단위로 스냅샷을 만들어 추세를 계산한다.
  // useMemo로 파생하면 이펙트에서 setState를 호출하지 않아도 되고,
  // RESET으로 이력이 비면 자동으로 초기화된다.
  const trendData = useMemo(() => {
    const count = products.length;
    if (count === 0) return [];

    const points = [];
    // 최신순 배열이므로 오래된 순으로 뒤집어 구간을 자른다.
    const chronological = [...products].reverse();

    for (let end = 10; end <= chronological.length; end += 10) {
      const window = chronological.slice(Math.max(0, end - 50), end);
      const labeledWindow = window.filter(x => x.hasLabel);
      const defectCount = window.filter(x => x.prediction !== "Good").length;
      const correctCount = labeledWindow.filter(x => x.isCorrect).length;
      points.push({
        t: end,
        defectRate: (defectCount / window.length) * 100,
        accuracy: labeledWindow.length ? (correctCount / labeledWindow.length) * 100 : null,
      });
    }

    return points.slice(-30);
  }, [products]);

  // ── 지표 계산 ──
  // 서버가 전체 누적 기준으로 계산한 값을 우선 사용하고,
  // 서버 값이 없을 때만 화면에 로드된 이력으로 대체한다.
  const local = useMemo(() => {
    const total = products.length;
    const labeled = products.filter(p => p.hasLabel);
    const base = labeled;
    const tp = base.filter(p => p.groundTruth !== "Good" && p.prediction !== "Good").length;
    const tn = base.filter(p => p.groundTruth === "Good" && p.prediction === "Good").length;
    const fp = base.filter(p => p.groundTruth === "Good" && p.prediction !== "Good").length;
    const fn = base.filter(p => p.groundTruth !== "Good" && p.prediction === "Good").length;
    const n = base.length;
    const precision = (tp + fp) > 0 ? (tp / (tp + fp)) * 100 : 0;
    const recall = (tp + fn) > 0 ? (tp / (tp + fn)) * 100 : 0;
    return {
      total,
      fn,
      accuracy: n > 0 ? ((tp + tn) / n) * 100 : 0,
      precision,
      recall,
      f1: (precision + recall) > 0 ? (2 * precision * recall / (precision + recall)) : 0,
      avgInference: total > 0
        ? products.reduce((s, p) => s + Number(p.inferenceTime), 0) / total
        : 0,
    };
  }, [products]);

  const total = statistics?.total_count ?? local.total;
  // 구버전 Unity 빌드는 스폰 보고 API가 없으므로 완료 검사 수보다 작게 보이지 않게 한다.
  const spawned = Math.max(statistics?.spawned_count ?? 0, total);
  const incomplete = Math.max(0, spawned - total);
  const defects = products.filter(p => p.prediction !== "Good");
  const defectCount = statistics?.defect_count ?? defects.length;
  const goodCount = statistics?.good_count ?? (local.total - defects.length);
  const accuracy = statistics?.labeled_count ? statistics.accuracy : null;
  const precision = statistics?.labeled_count ? statistics.precision : null;
  const recall = statistics?.labeled_count ? statistics.recall : null;
  const f1 = statistics?.labeled_count ? statistics.f1_score : null;
  const avgInference = statistics?.average_inference_ms ?? local.avgInference;
  const ppm = (statistics?.throughput_ppm ?? 0).toFixed(1);
  const fn = statistics?.labeled_count ? local.fn : "N/A";

  const defectByType = DEFECT_TYPES.map(t => ({ name: STATUS_LABELS[t], value: defects.filter(d => d.prediction === t).length, color: DEFECT_COLORS[t] }));
  const pieData = [{ name: "양품", value: Math.max(0, total - defectCount), color: DEFECT_COLORS.Good }, ...defectByType.filter(d => d.value > 0)];

  const latestProduct = products[0];

  return (
    <div style={{ background: "#020617", color: "#e8edf5", minHeight: "100vh", fontFamily: "'Malgun Gothic', 'Apple SD Gothic Neo', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif" }}>
      {/* Header */}
      <div className="dashboard-header" style={{ background: "linear-gradient(135deg, #0f172a 0%, #1e293b 100%)", borderBottom: "1px solid #1e3a5f", padding: "12px 24px", display: "flex", alignItems: "stretch", flexDirection: "column", gap: 8 }}>
        <div className="dashboard-brand" style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{ width: 10, height: 10, borderRadius: "50%", background: connected ? "#22c55e" : "#ef4444", boxShadow: connected ? "0 0 8px #22c55e" : "0 0 8px #ef4444", animation: connected ? "pulse 2s infinite" : "none" }} />
          <div>
            <div style={{ fontSize: 15, fontWeight: 800, letterSpacing: 1, color: "#f1f5f9" }}>VISION AI DEFECT INSPECTOR</div>
            <div style={{ fontSize: 11.5, color: "#a9b4c7", letterSpacing: 0.5 }}>비전 AI 기반 불량품 자동 분류 시스템 · Unity 6 연동</div>
          </div>
        </div>
        <div className="dashboard-header-actions" style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
          <button onClick={downloadPdf} title="현재 대시보드 결과를 A4 PDF 보고서로 다운로드" style={{ background: "#7c2d12", color: "#ffedd5", border: "1px solid #ea580c", borderRadius: 6, padding: "5px 12px", fontSize: 12, fontWeight: 700, cursor: "pointer", letterSpacing: 0.5 }}>
            PDF 다운로드
          </button>
          <button onClick={downloadCsv} title="현재 세션 검사 이력을 CSV로 다운로드" style={{ background: "#1e3a5f", color: "#dbeafe", border: "1px solid #2563eb", borderRadius: 6, padding: "5px 12px", fontSize: 12, fontWeight: 700, cursor: "pointer", letterSpacing: 0.5 }}>
            CSV 다운로드
          </button>
          {import.meta.env.PROD && import.meta.env.VITE_GPU_GATEWAY !== "1" &&
            <a href={import.meta.env.VITE_GPU_URL || "https://purge-kindle-record.ngrok-free.dev"} target="_blank" rel="noreferrer" style={{color:"#38bdf8"}}>Real AI · GPU</a>}
          <ModelSelector
            models={availableModels}
            active={activeModel}
            onSelect={selectModel}
            switching={modelSwitching}
            error={modelError}
          />
          <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12.5 }}>
            <span style={{ color: "#b8c2d6" }}>추론 서버</span>
            <span style={{ color: connected ? "#22c55e" : "#ef4444", fontWeight: 700 }}>
              {connected ? "CONNECTED" : "OFFLINE"}
            </span>
          </div>
          <div style={{ fontSize: 12.5, color: "#b8c2d6" }}>
            처리량 <span style={{ color: "#3b82f6", fontWeight: 700, fontFamily: "'JetBrains Mono','SF Mono',monospace" }}>{ppm} PPM</span>
          </div>
          <button onClick={resetHistory} style={{ background: "#334155", color: "#f1f5f9", border: "none", borderRadius: 6, padding: "5px 14px", fontSize: 12, fontWeight: 700, cursor: "pointer", letterSpacing: 0.5 }}>
            ⟲ RESET
          </button>
        </div>
      </div>

      <div className="dashboard-shell">
        <div className="dashboard-layout">
          <div className="dashboard-main">
            {/* Row 1: Stats */}
            <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
          <StatCard label="전체 스폰" value={spawned.toLocaleString()} sub="생성된 제품" color="#38bdf8" icon="🏭" />
          <StatCard label="검사 완료" value={total.toLocaleString()} sub={`${ppm} PPM`} color="#3b82f6" icon="📊" />
          <StatCard label="양품" value={goodCount.toLocaleString()} sub={`${total > 0 ? ((goodCount / total) * 100).toFixed(1) : 0}%`} color="#22c55e" icon="✅" />
          <StatCard label="불량" value={defectCount.toLocaleString()} sub={`${total > 0 ? ((defectCount / total) * 100).toFixed(1) : 0}%`} color="#ef4444" icon="⚠️" />
          <StatCard label="미검사/미완료" value={incomplete.toLocaleString()} sub="스폰 - 검사 완료" color="#f59e0b" icon="⏳" />
          <StatCard label="평균 추론" value={`${avgInference.toFixed(1)}ms`} sub={`모델: ${formatModelName(activeModel)}`} color="#a855f7" icon="⚡" />
          <StatCard label="미검출(FN)" value={fn} sub={typeof fn === "number" ? (fn > 0 ? "주의 필요" : "양호") : "정답 라벨 없음"} color={fn > 0 ? "#ef4444" : "#64748b"} icon="🔍" />
            </div>

        {/* Row 2: Gauges + Latest Inspection + Pie */}
            <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
          {/* Gauges */}
          <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 10, padding: 16, flex: "1 1 320px", minWidth: 280 }}>
            <div style={{ fontSize: 12, fontWeight: 700, color: "#a9b4c7", textTransform: "uppercase", letterSpacing: 1, marginBottom: 12 }}>시스템 성능 지표</div>
            <div style={{ display: "flex", justifyContent: "space-around", flexWrap: "wrap", gap: 8 }}>
              <Gauge value={accuracy} label="Accuracy" target={98} />
              <Gauge value={precision} label="Precision" target={97} />
              <Gauge value={recall} label="Recall" target={99.5} />
              <Gauge value={f1} label="F1-Score" target={98} />
            </div>
          </div>

          {/* Latest Inspection */}
          <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 10, padding: 16, flex: "1 1 260px", minWidth: 220 }}>
            <div style={{ fontSize: 12, fontWeight: 700, color: "#a9b4c7", textTransform: "uppercase", letterSpacing: 1, marginBottom: 12 }}>실시간 검사 결과</div>
            {latestProduct ? (
              <div>
                <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 10 }}>
                  <div style={{ width: 70, height: 70, borderRadius: 8, background: latestProduct.prediction === "Good" ? "linear-gradient(135deg, #064e3b, #065f46)" : "linear-gradient(135deg, #7f1d1d, #991b1b)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 28 }}>
                    {latestProduct.prediction === "Good" ? "✓" : "✗"}
                  </div>
                  <div>
                    <div style={{ fontSize: 13, fontWeight: 700, color: DEFECT_COLORS[latestProduct.prediction] }}>
                      {STATUS_LABELS[latestProduct.prediction]}
                    </div>
                    <div style={{ fontSize: 12, color: "#b8c2d6" }}>{latestProduct.id}</div>
                    <div style={{ fontSize: 12, color: "#b8c2d6" }}>신뢰도: {(latestProduct.confidence * 100).toFixed(1)}%</div>
                    <div style={{ fontSize: 12, color: "#b8c2d6" }}>추론: {latestProduct.inferenceTime}ms</div>
                  </div>
                </div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  {["Good", ...DEFECT_TYPES].map(t => (
                    <span key={t} style={{ fontSize: 10.5, padding: "2px 6px", borderRadius: 4, background: latestProduct.prediction === t ? DEFECT_COLORS[t] + "30" : "#1e293b", color: latestProduct.prediction === t ? DEFECT_COLORS[t] : "#8b98ad", border: `1px solid ${latestProduct.prediction === t ? DEFECT_COLORS[t] : "transparent"}` }}>
                      {STATUS_LABELS[t]}
                    </span>
                  ))}
                </div>
              </div>
            ) : <div style={{ color: "#8b98ad", fontSize: 12.5 }}>{connected ? "Unity 검사 대기 중..." : "추론 서버에 연결할 수 없습니다"}</div>}
          </div>

          {/* Pie Chart */}
          <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 10, padding: 16, flex: "1 1 260px", minWidth: 220 }}>
            <div style={{ fontSize: 12, fontWeight: 700, color: "#a9b4c7", textTransform: "uppercase", letterSpacing: 1, marginBottom: 4 }}>양품/불량 비율</div>
            <ResponsiveContainer width="100%" height={160}>
              <PieChart>
                <Pie data={pieData} cx="50%" cy="50%" innerRadius={35} outerRadius={60} dataKey="value" strokeWidth={0}>
                  {pieData.map((d, i) => <Cell key={i} fill={d.color} />)}
                </Pie>
                <Tooltip contentStyle={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 6, fontSize: 11, color: "#e2e8f0" }} />
              </PieChart>
            </ResponsiveContainer>
            <div style={{ display: "flex", justifyContent: "center", gap: 10, flexWrap: "wrap" }}>
              {pieData.map((d, i) => (
                <span key={i} style={{ fontSize: 10.5, display: "flex", alignItems: "center", gap: 3 }}>
                  <span style={{ width: 8, height: 8, borderRadius: 2, background: d.color, display: "inline-block" }} />
                  <span style={{ color: "#b8c2d6" }}>{d.name} {d.value}</span>
                </span>
              ))}
            </div>
          </div>
            </div>

        {/* Row 3: Trend Charts */}
            <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
          {/* Defect Rate Trend */}
          <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 10, padding: 16, flex: "1 1 400px", minWidth: 340 }}>
            <div style={{ fontSize: 12, fontWeight: 700, color: "#a9b4c7", textTransform: "uppercase", letterSpacing: 1, marginBottom: 8 }}>불량률 추이 (실시간)</div>
            <ResponsiveContainer width="100%" height={180}>
              <AreaChart data={trendData}>
                <defs>
                  <linearGradient id="gRed" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#ef4444" stopOpacity={0.3} />
                    <stop offset="100%" stopColor="#ef4444" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="t" tick={{ fill: "#a9b4c7", fontSize: 11 }} axisLine={{ stroke: "#1e293b" }} />
                <YAxis domain={[0, 100]} ticks={[0, 25, 50, 75, 100]} tick={{ fill: "#a9b4c7", fontSize: 11 }} axisLine={{ stroke: "#1e293b" }} unit="%" />
                <Tooltip contentStyle={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 6, fontSize: 11, color: "#e2e8f0" }} />
                <Area type="monotone" dataKey="defectRate" stroke="#ef4444" fill="url(#gRed)" strokeWidth={2} name="불량률" dot={false} />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          {/* Accuracy Trend */}
          <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 10, padding: 16, flex: "1 1 400px", minWidth: 340 }}>
            <div style={{ fontSize: 12, fontWeight: 700, color: "#a9b4c7", textTransform: "uppercase", letterSpacing: 1, marginBottom: 8 }}>정확도 추이 (실시간)</div>
            <ResponsiveContainer width="100%" height={180}>
              <AreaChart data={trendData}>
                <defs>
                  <linearGradient id="gGreen" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#22c55e" stopOpacity={0.3} />
                    <stop offset="100%" stopColor="#22c55e" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="t" tick={{ fill: "#a9b4c7", fontSize: 11 }} axisLine={{ stroke: "#1e293b" }} />
                <YAxis domain={[(dataMin) => Math.max(0, Math.floor(dataMin / 10) * 10), 100]} tickFormatter={(v) => Math.round(v)} tick={{ fill: "#a9b4c7", fontSize: 11 }} axisLine={{ stroke: "#1e293b" }} unit="%" />
                <Tooltip contentStyle={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 6, fontSize: 11, color: "#e2e8f0" }} />
                <Area type="monotone" dataKey="accuracy" stroke="#22c55e" fill="url(#gGreen)" strokeWidth={2} name="정확도" dot={false} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
            </div>

        {/* Row 4: Bar Chart + Heatmap + Recent Log */}
            <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
          {/* Defect Type Bar */}
          <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 10, padding: 16, flex: "1 1 320px", minWidth: 280 }}>
            <div style={{ fontSize: 12, fontWeight: 700, color: "#a9b4c7", textTransform: "uppercase", letterSpacing: 1, marginBottom: 8 }}>불량 유형별 분포</div>
            <ResponsiveContainer width="100%" height={180}>
              <BarChart data={defectByType} barSize={32}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="name" tick={{ fill: "#b8c2d6", fontSize: 11 }} axisLine={{ stroke: "#1e293b" }} />
                <YAxis allowDecimals={false} tick={{ fill: "#a9b4c7", fontSize: 11 }} axisLine={{ stroke: "#1e293b" }} />
                <Tooltip contentStyle={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 6, fontSize: 11, color: "#e2e8f0" }} />
                <Bar dataKey="value" name="건수" radius={[4, 4, 0, 0]}>
                  {defectByType.map((d, i) => <Cell key={i} fill={d.color} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          {/* Heatmap */}
          <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 10, padding: 16, flex: "0 1 220px", minWidth: 180 }}>
            <div style={{ fontSize: 12, fontWeight: 700, color: "#a9b4c7", textTransform: "uppercase", letterSpacing: 1, marginBottom: 8 }}>결함 위치 히트맵</div>
            <DefectHeatmap defects={defects} />
            <div style={{ fontSize: 10.5, color: "#8b98ad", textAlign: "center", marginTop: 6 }}>제품 표면 5×5 영역 (모의 분포)</div>
          </div>

          {/* Recent Log */}
          <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 10, padding: 16, flex: "1 1 360px", minWidth: 300 }}>
            <div style={{ fontSize: 12, fontWeight: 700, color: "#a9b4c7", textTransform: "uppercase", letterSpacing: 1, marginBottom: 8 }}>검사 이력</div>
            <div style={{ maxHeight: 200, overflowY: "auto" }}>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11.5 }}>
                <thead>
                  <tr style={{ borderBottom: "1px solid #1e293b" }}>
                    {["ID", "판정", "실제", "신뢰도", "추론", "결과"].map(h => (
                      <th key={h} style={{ padding: "4px 6px", textAlign: "left", color: "#a9b4c7", fontWeight: 700 }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {products.slice(0, 20).map((p, i) => (
                    <tr key={i} style={{ borderBottom: "1px solid #0f172a", background: i % 2 === 0 ? "transparent" : "#0c1322" }}>
                      <td style={{ padding: "3px 6px", color: "#94a3b8" }}>{p.id}</td>
                      <td style={{ padding: "3px 6px", color: DEFECT_COLORS[p.prediction], fontWeight: 600 }}>{STATUS_LABELS[p.prediction]}</td>
                      <td style={{ padding: "3px 6px", color: "#b8c2d6" }}>{p.hasLabel ? STATUS_LABELS[p.groundTruth] : "라벨 없음"}</td>
                      <td style={{ padding: "3px 6px", color: "#94a3b8" }}>{(p.confidence * 100).toFixed(1)}%</td>
                      <td style={{ padding: "3px 6px", color: "#94a3b8" }}>{p.inferenceTime}ms</td>
                      <td style={{ padding: "3px 6px" }}>
                        <span style={{ color: p.isCorrect == null ? "#64748b" : p.isCorrect ? "#22c55e" : "#ef4444", fontWeight: 700 }}>{p.isCorrect == null ? "-" : p.isCorrect ? "✓" : "✗"}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
            </div>

        {/* Row 5: System Info Bar */}
            <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 10, padding: "10px 16px", display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8, fontSize: 11.5, color: "#a9b4c7" }}>
          <span>시뮬레이터: <span style={{ color: "#3b82f6" }}>Unity 6</span> · 물리 스텝 20ms</span>
          <span>카메라: 5MP GigE · 30fps · HW Trigger</span>
          <span>AI 모델: <span style={{ color: "#a855f7" }}>{formatModelName(activeModel) || "—"}</span></span>
          <span>PLC: Modbus TCP · 10ms cycle</span>
          <span>액추에이터: 공압 50ms</span>
          <span>총 지연: <span style={{ color: avgInference < 100 ? "#22c55e" : "#ef4444" }}>{(50 + 10 + avgInference + 20).toFixed(0)}ms</span> / 200ms</span>
            </div>
          </div>

          <aside className="unity-column">
            <UnityPanel ready={ready} />
            {activeModel?.startsWith("Real AI") && <LiveResults product={latestProduct} />}
          </aside>
        </div>
      </div>

      <style>{`
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }
        ::-webkit-scrollbar { width: 4px; }
        ::-webkit-scrollbar-track { background: #0f172a; }
        ::-webkit-scrollbar-thumb { background: #334155; border-radius: 4px; }
      `}</style>
    </div>
  );
}

function LiveResults({ product }) {
  const [metrics, setMetrics] = useState({})
  useEffect(() => {
    const base = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000"
    fetch(base + "/api/live/comparison").then(r => r.json()).then(setMetrics).catch(() => setMetrics(null))
  }, [])
  return <section style={{ padding: 14, color: "#f1f5f9", background: "#0f172a" }}>
    <strong>MVTec 실제 이미지 · PatchCore 이상 영역</strong>
    {product?.sample && <>
      <p>{product.id} · {product.groundTruth} → {product.prediction} · 이상 점수 {product.anomalyScore.toFixed(3)} / 기준 {product.threshold.toFixed(3)}</p>
      <div style={{display:"flex", gap:8}}>
        {["원본","히트맵","합성"].map((label,i) => <div key={label} style={{flex:1,minWidth:0}}>
          <img style={{width:"100%"}} alt={label} src={product.sample+"?view="+i}/>{label}
        </div>)}
      </div>
    </>}
    <h4>오프라인 비교 · 공통 평가 35장</h4>
    {!metrics && "평가 결과 조회 실패"}
    {Object.entries(metrics ?? {}).map(([name,m]) => <p key={name}>{name}<br/>
      이진 정확도 {(100*m.accuracy).toFixed(1)}% · 유형 정확도 {(100*m.type_accuracy).toFixed(1)}% · F1 {m.f1.toFixed(3)} · P95 {m.p95_ms.toFixed(1)}ms</p>)}
  </section>
}
