import { useCallback, useEffect, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000";

// 서버 내부 키를 사람이 읽을 표기로 바꾼다.
// 목록에 없는 키가 와도 formatModelName 이 처리하므로
// 서버에 모델이 추가되어도 대시보드를 고칠 필요가 없다.
const KNOWN_LABELS = {
  patchcore: "PatchCore",
  cascade_efficientnet_b0: "Cascade · EfficientNet-B0",
  cascade_resnet50: "Cascade · ResNet-50",
};

const TOKEN_LABELS = {
  cascade: "Cascade",
  patchcore: "PatchCore",
  efficientnet: "EfficientNet",
  resnet: "ResNet",
  yolov8n: "YOLOv8n",
  ensemble: "Ensemble",
  b0: "B0",
  b1: "B1",
  18: "18",
  50: "50",
};

export function formatModelName(key) {
  if (!key) return "";
  if (KNOWN_LABELS[key]) return KNOWN_LABELS[key];

  // cascade_efficientnet_b0 → ["cascade", "efficientnet", "b0"]
  const parts = key.split("_").map((part) => TOKEN_LABELS[part] ?? part);
  if (parts.length > 1 && parts[0] === "Cascade") {
    return `Cascade · ${parts.slice(1).join("-")}`;
  }
  return parts.join("-");
}

/** 상태를 건드리지 않는 순수 fetch. 이펙트와 수동 갱신이 공유한다. */
async function fetchModels() {
  const response = await fetch(`${API_BASE}/api/models`);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

/**
 * 서버에 등록된 모델 목록을 가져오고 교체한다.
 *
 * 목록을 하드코딩하지 않으므로 mock_inference.py 에 모델이 추가되거나
 * 제거되어도 대시보드가 자동으로 따라간다.
 *
 * @param {() => void} onSwitch 모델 교체 성공 시 호출. 서버가 이력을
 *   비우므로 대시보드 상태도 함께 초기화하는 데 쓴다.
 */
export function useModels(onSwitch) {
  const [models, setModels] = useState([]);
  const [active, setActive] = useState("");
  const [switching, setSwitching] = useState(false);
  const [error, setError] = useState(null);

  // 상태 갱신을 .then 콜백 안에서만 수행한다. 이펙트 본문에서 동기적으로
  // setState 를 부르면 react-hooks/set-state-in-effect 규칙에 걸린다.
  // cancelled 플래그는 응답 도착 전 언마운트된 경우를 막는다.
  useEffect(() => {
    let cancelled = false;

    fetchModels()
      .then((data) => {
        if (cancelled) return;
        setModels(data.available ?? []);
        setActive(data.active ?? "");
        setError(null);
      })
      .catch((e) => {
        if (!cancelled) setError(e.message);
      });

    return () => {
      cancelled = true;
    };
  }, []);

  const refresh = useCallback(() => {
    fetchModels()
      .then((data) => {
        setModels(data.available ?? []);
        setActive(data.active ?? "");
        setError(null);
      })
      .catch((e) => setError(e.message));
  }, []);

  const selectModel = useCallback(
    (name) => {
      if (!name || name === active || switching) return;
      setSwitching(true);

      fetch(`${API_BASE}/api/model`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: name }),
      })
        .then((response) => {
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          return response.json();
        })
        .then((data) => {
          // 서버가 정규화한 키를 신뢰한다. 요청한 이름과 다를 수 있다.
          setActive(data.model);
          if (data.available) setModels(data.available);
          setError(null);
          if (onSwitch) onSwitch();
        })
        .catch((e) => setError(e.message))
        .finally(() => setSwitching(false));
    },
    [active, switching, onSwitch],
  );

  return { models, active, selectModel, switching, error, refresh };
}
