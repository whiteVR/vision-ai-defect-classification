import { formatModelName } from "./useModels";

/**
 * 모델 선택 드롭다운. 표시 전용 컴포넌트다.
 *
 * 상태는 부모(Dashboard)가 useModels 훅으로 들고 있다. 이 컴포넌트가
 * 직접 훅을 부르면 부모와 사본이 둘로 갈라져, 모델을 바꿨을 때 헤더의
 * 드롭다운만 갱신되고 하단 '평균 추론' 카드는 옛 이름을 계속 보여준다.
 */
export default function ModelSelector({ models, active, onSelect, switching, error }) {
  if (error) {
    return (
      <div style={{ fontSize: 12.5, color: "#ef4444" }} title={error}>
        모델 목록 실패
      </div>
    );
  }

  return (
    <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
      <select
        value={active}
        disabled={switching || models.length === 0}
        onChange={(event) => onSelect(event.target.value)}
        style={{
          background: "#1e293b",
          color: "#e2e8f0",
          border: "1px solid #334155",
          borderRadius: 6,
          padding: "4px 8px",
          fontSize: 12.5,
          fontFamily: "'Malgun Gothic', 'Apple SD Gothic Neo', -apple-system, sans-serif",
          cursor: switching ? "wait" : "pointer",
          opacity: switching ? 0.6 : 1,
        }}
      >
        {models.length === 0 && <option value="">불러오는 중…</option>}
        {models.map((name) => (
          <option key={name} value={name}>
            {name.startsWith("Real AI") ? name : "Simulation · " + formatModelName(name)}
          </option>
        ))}
      </select>
      {switching && <span style={{ fontSize: 11.5, color: "#a9b4c7" }}>교체 중…</span>}
    </div>
  );
}
