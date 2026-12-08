export default function UnityPanel({ ready = true }) {
  return (
    <section
      aria-label="Unity WebGL 시뮬레이션"
      style={{
        background: "#0f172a",
        border: "1px solid #1e293b",
        borderRadius: 10,
        overflow: "hidden",
      }}
    >
      <div
        style={{
          padding: "12px 16px",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
          borderBottom: "1px solid #1e293b",
        }}
      >
        <div>
          <div style={{ color: "#e8edf5", fontSize: 13, fontWeight: 700 }}>
            Unity WebGL 시뮬레이션
          </div>
          <div style={{ color: "#8b98ad", fontSize: 11, marginTop: 3 }}>
            가상 생산라인 실시간 화면
          </div>
        </div>
        <span
          style={{
            color: "#22c55e",
            background: "#064e3b",
            border: "1px solid #065f46",
            borderRadius: 999,
            padding: "4px 9px",
            fontSize: 11,
            fontWeight: 700,
            whiteSpace: "nowrap",
          }}
        >
          WebGL
        </span>
      </div>
      <div
        style={{
          width: "100%",
          aspectRatio: "16 / 9",
          background: "#020617",
        }}
      >
        {ready ? (
          <iframe
            src={import.meta.env.VITE_GPU_GATEWAY === "1" ? "/unity/index.html?gpu=1" : import.meta.env.DEV && (import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000") === "http://127.0.0.1:8000"
              ? "/unity/index.html?local=1" : "/unity/index.html"}
            title="Unity WebGL 시뮬레이션"
            allow="fullscreen; autoplay"
            scrolling="no"
            style={{
              display: "block",
              width: "100%",
              height: "100%",
              border: 0,
              overflow: "hidden",
            }}
          />
        ) : (
          <div
            style={{
              width: "100%",
              height: "100%",
              display: "grid",
              placeItems: "center",
              color: "#8b98ad",
              fontSize: 13,
            }}
          >
            검사 이력 초기화 중...
          </div>
        )}
      </div>
    </section>
  );
}
