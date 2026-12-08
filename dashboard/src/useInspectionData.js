import { useState, useEffect, useRef, useCallback } from "react";

// 로컬 개발은 기본값을 쓰고, Vercel 배포 시에는 환경변수로 덮어쓴다.
// .env.local 에 VITE_API_BASE=http://127.0.0.1:8000 을 넣어두면 된다.
const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000";

// 서버 라벨을 대시보드 표시명으로 변환한다.
const SERVER_TO_DISPLAY = {
  none: "Good",
  good: "Good",
  bent: "Bent",
  color: "Color",
  flip: "Flip",
  scratch: "Scratch",
};

function toDisplay(serverLabel) {
  return SERVER_TO_DISPLAY[(serverLabel ?? "").toLowerCase()] ?? "Good";
}

/** 서버 응답 한 건을 대시보드가 쓰는 형태로 정규화한다. */
function normalize(item) {
  // prediction은 good/defect 이진값이고, 유형은 defect_type에 담겨 온다.
  const prediction =
    item.prediction === "good" ? "Good" : toDisplay(item.defect_type);

  // 실제 정답이 없는 운영 데이터는 성능 지표에서 제외한다.
  const hasLabel = Boolean(item.ground_truth);
  const groundTruth = hasLabel ? toDisplay(item.ground_truth) : null;

  return {
    id: item.image_id,
    sample: item.heatmap_url?.startsWith("/api/live/image/") ? API_BASE + item.heatmap_url : null,
    threshold: item.threshold,
    groundTruth,
    prediction,
    hasLabel,
    confidence: item.confidence,
    anomalyScore: item.anomaly_score,
    inferenceTime: Number(item.inference_ms ?? 0).toFixed(1),
    timestamp: new Date(item.timestamp).getTime(),
    isCorrect: hasLabel ? groundTruth === prediction : null,
  };
}

/**
 * FastAPI에서 검사 이력과 통계를 주기적으로 가져온다.
 * @param {number} pollMs 폴링 간격(ms). 기본 1초.
 * @param {number} limit  가져올 최근 이력 개수. 최대 500.
 */
export function useInspectionData(pollMs = 1000, limit = 300) {
  const [products, setProducts] = useState([]);
  const [statistics, setStatistics] = useState(null);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState(null);
  const [paused, setPaused] = useState(false);
  const [ready, setReady] = useState(false);

  // 새 데이터가 없으면 리렌더를 건너뛰기 위해 마지막 상태를 기억한다.
  const signatureRef = useRef("");
  const initializedRef = useRef(false);

  const fetchOnce = useCallback(async () => {
    try {
      const [historyRes, statsRes] = await Promise.all([
        fetch(`${API_BASE}/api/history?limit=${limit}`),
        fetch(`${API_BASE}/api/statistics`),
      ]);

      if (!historyRes.ok || !statsRes.ok) {
        throw new Error(`HTTP ${historyRes.status}/${statsRes.status}`);
      }

      const history = await historyRes.json();
      const stats = await statsRes.json();

      const signature = `${history.length}:${
        history.length ? history[history.length - 1].image_id : ""
      }`;

      if (signature !== signatureRef.current) {
        signatureRef.current = signature;
        // 서버는 오래된 순으로 주므로 최신이 위에 오도록 뒤집는다.
        setProducts(history.map(normalize).reverse());
      }

      setStatistics(stats);
      setConnected(true);
      setError(null);
    } catch (e) {
      setConnected(false);
      setError(e.message);
    }
  }, [limit]);

  const initialize = useCallback(async () => {
    setReady(false);
    setProducts([]);
    setStatistics(null);
    signatureRef.current = "";

    try {
      const response = await fetch(`${API_BASE}/api/reset`, { method: "POST" });
      if (!response.ok) {
        throw new Error(`초기화 실패: HTTP ${response.status}`);
      }
      setReady(true);
      return true;
    } catch (e) {
      setConnected(false);
      setError(e.message);
      return false;
    }
  }, []);

  useEffect(() => {
    if (paused) return undefined;

    // 이펙트 본문에서 setState가 동기 호출되지 않도록 첫 조회도 타이머로 넘긴다.
    // (react-hooks/set-state-in-effect 규칙 준수)
    let cancelled = false;
    initializedRef.current = false;
    const run = async () => {
      if (cancelled) return;

      const initialized = await initialize();
      if (!initialized || cancelled) return;

      initializedRef.current = true;
      await fetchOnce();
    };

    const poll = () => {
      if (!cancelled && initializedRef.current) fetchOnce();
    };

    const initial = setTimeout(run, 0);
    const timer = setInterval(poll, pollMs);

    return () => {
      cancelled = true;
      clearTimeout(initial);
      clearInterval(timer);
    };
  }, [fetchOnce, initialize, pollMs, paused]);

  /** 서버 누적 이력을 비운다. */
  const resetHistory = useCallback(async () => {
    try {
      await fetch(`${API_BASE}/api/reset`, { method: "POST" });
      signatureRef.current = "";
      setProducts([]);
      await fetchOnce();
    } catch (e) {
      setError(e.message);
    }
  }, [fetchOnce]);

  const downloadCsv = useCallback(async () => {
    const response = await fetch(`${API_BASE}/api/export.csv`);
    if (!response.ok) throw new Error(`CSV 다운로드 실패: HTTP ${response.status}`);

    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "inspection-history.csv";
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  }, []);

  const downloadPdf = useCallback(async () => {
    const iframe = document.querySelector('iframe[title="Unity WebGL 시뮬레이션"]');
    const unityScreenshot = iframe?.contentWindow
      ? await new Promise((resolve) => {
          const timeout = window.setTimeout(() => {
            window.removeEventListener("message", onMessage);
            resolve(undefined);
          }, 2000);
          const onMessage = (event) => {
            if (event.source !== iframe.contentWindow) return;
            if (event.data?.type === "unity-screenshot") {
              window.clearTimeout(timeout);
              window.removeEventListener("message", onMessage);
              resolve(event.data.image);
            }
            if (event.data?.type === "unity-screenshot-error") {
              window.clearTimeout(timeout);
              window.removeEventListener("message", onMessage);
              resolve(undefined);
            }
          };
          window.addEventListener("message", onMessage);
          iframe.contentWindow.postMessage({ type: "request-unity-screenshot" }, "*");
        })
      : undefined;

    const response = await fetch(`${API_BASE}/api/export.pdf`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ unity_screenshot: unityScreenshot }),
    });
    if (!response.ok) throw new Error(`PDF 다운로드 실패: HTTP ${response.status}`);

    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    const disposition = response.headers.get("content-disposition") ?? "";
    const filename = disposition.match(/filename="([^"]+)"/)?.[1] ?? "Inspector Report.pdf";
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  }, []);

  return {
    products, // 최신순 정규화된 검사 이력
    statistics, // 서버가 계산한 집계 및 지표
    connected, // 서버 연결 상태
    error,
    paused,
    setPaused,
    ready,
    resetHistory,
    downloadCsv,
    downloadPdf,
    apiBase: API_BASE,
    refresh: fetchOnce,
  };
}
