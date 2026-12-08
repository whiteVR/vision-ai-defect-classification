from __future__ import annotations

import json
import os
import re
import csv
import io
from pathlib import Path
from time import monotonic

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.app.mock_inference import MockInferenceEngine, MockInferenceInput
from backend.app.report import build_inspector_report
from backend.app.store import InspectionStore
from backend.app.schemas import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
    SpawnRequest,
    StatisticsResponse,
)


def _allowed_origins() -> list[str]:
    """CORS 허용 출처. 배포 시 ALLOWED_ORIGINS 환경변수로 좁힌다.

    미설정이거나 "*" 이면 모든 출처를 허용한다(로컬 개발 기본값).
    여러 개는 콤마로 구분한다. 예: "https://foo.vercel.app,https://bar.vercel.app"
    """
    raw = os.environ.get("ALLOWED_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


app = FastAPI(title="Vision AI Defect Classification API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, str]:
    """루트 확인 및 업타임 핑 용도. 서비스가 살아 있으면 200을 반환한다."""
    return {"status": "ok", "service": "vision-ai-defect-classification"}

# 5클래스 지표의 클래스 순서. 혼동행렬의 행/열 순서와 동일하다.
CLASSES: tuple[str, ...] = ("good", "bent", "color", "flip", "scratch")

# uvicorn --reload 는 모듈을 다시 임포트하므로 engine 이 기본 모델로 돌아간다.
# 선택한 모델을 파일에 남겨 재시작 후에도 유지한다.
_STATE_FILE = Path(__file__).with_name(".active_model")


def _load_active_model() -> str:
    try:
        return json.loads(_STATE_FILE.read_text(encoding="utf-8"))["model"]
    except Exception:
        return ""


def _save_active_model(model: str) -> None:
    try:
        _STATE_FILE.write_text(json.dumps({"model": model}), encoding="utf-8")
    except OSError:
        pass  # 쓰기 실패해도 서비스는 계속한다.


# 우선순위: 런타임 선택(.active_model 파일) > 배포 기본값(ACTIVE_MODEL 환경변수) > 엔진 기본값.
# 프리티어는 파일시스템이 휘발성이라 파일이 안 남으므로, 배포 시작 모델은 환경변수로 고정한다.
engine = MockInferenceEngine()
live = None
live_mode = None
live_modes = ()
comparison = {}
if os.getenv("VISION_REAL_AI") == "1":
    import json
    from backend.app.live import Inspector, MODES, OUT
    live = Inspector().load()
    live_modes = MODES
    comparison = json.loads((OUT / "comparison.json").read_text(encoding="utf8"))["metrics"]


@app.get("/api/live/comparison")
def live_comparison():
    return comparison


@app.get("/api/live/image/{index}")
async def live_image(index: int, view: int = 1):
    if live is None or index not in live.test or view not in (0, 1, 2):
        raise HTTPException(404)
    output = io.BytesIO()
    live.images(index)[view].save(output, "PNG")
    return StreamingResponse(iter([output.getvalue()]), media_type="image/png")
_initial_model = _load_active_model() or os.environ.get("ACTIVE_MODEL", "").strip()
if _initial_model:
    engine.set_model(_initial_model)

store = InspectionStore()
session_id = store.current_session()
history: list[PredictResponse] = store.load_history(session_id)
spawned_count = 0
started_at = monotonic()


def _observe_spawn_from_image_id(image_id: str) -> None:
    """구버전 Unity 클라이언트의 순번 ID를 스폰 수 하한선으로 사용한다."""
    global spawned_count
    match = re.search(r"(?:_|-)(\d+)(?:_|-|$)", image_id or "")
    if match:
        spawned_count = max(spawned_count, int(match.group(1)))


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_name=live_mode or engine.model_name,
        device="mock",
    )


@app.post("/api/predict", response_model=PredictResponse)
async def predict(request: Request) -> PredictResponse:
    payload = await _parse_predict_request(request)
    if live_mode:
        result = live.predict(payload, _normalize_label(payload.ground_truth or payload.defect_type_hint), live_mode)
    else:
        result = engine.predict(MockInferenceInput(image_id=payload.image_id, defect_type_hint=payload.defect_type_hint))
        result.ground_truth = _normalize_label(payload.ground_truth)
    result.session_id = payload.session_id or session_id
    result.status = "completed"

    history.append(result)
    store.record_inspection(session_id, result)
    store.record_event(session_id, "inspection.completed", result.image_id, result.model_dump(mode="json"))
    _observe_spawn_from_image_id(result.image_id)
    return result


@app.post("/api/spawn")
def spawn(payload: SpawnRequest) -> dict[str, int | str]:
    """생성된 제품 수를 기록한다. 검사 완료 수와는 별도의 라인 지표다."""
    global spawned_count
    product_session = payload.session_id or session_id
    spawned_count += 1
    store.record_event(product_session, "spawned", payload.image_id, payload.model_dump(mode="json"))
    return {"image_id": payload.image_id, "spawned_count": spawned_count}


@app.post("/api/reset")
def reset() -> dict[str, int]:
    """검사 이력을 초기화한다. Unity 시뮬레이션을 다시 시작할 때 호출한다."""
    global started_at, spawned_count, session_id, history
    cleared = len(history)
    history.clear()
    spawned_count = 0
    session_id, stored_cleared = store.reset_session()
    cleared = max(cleared, stored_cleared)
    started_at = monotonic()
    return {"cleared": cleared}


@app.get("/api/models")
def list_models() -> dict:
    """등록된 모델 목록과 현재 활성 모델을 반환한다.

    대시보드가 마운트될 때 드롭다운을 채우기 위한 읽기 전용 엔드포인트다.
    POST /api/model 은 이력을 초기화하므로 조회 목적으로 쓰면 안 된다.
    """
    return {"active": live_mode or engine.model_name, "available": [*engine.available_models(), *live_modes]}


@app.post("/api/model")
def set_model(payload: dict) -> dict:
    """활성 모델을 교체하고 검사 이력을 초기화한다.

    모델이 섞인 이력으로 통계를 내면 모델별 비교가 무의미해지므로,
    교체 시점에 이력을 비운다. 선택한 모델은 파일에 기록되어
    --reload 로 서버가 재시작되어도 유지된다.
    """
    global started_at, spawned_count, session_id, history
    global live_mode
    requested = payload.get("model", "")
    if requested not in [*engine.available_models(), *live_modes]:
        raise HTTPException(400, "Unknown model")
    cleared = len(history)
    history.clear()
    spawned_count = 0
    session_id, _ = store.reset_session()
    history = []
    started_at = monotonic()

    live_mode = requested if requested in live_modes else None
    active = live_mode or engine.set_model(requested)
    if not live_mode:
        _save_active_model(active)

    return {
        "model": active,
        "available": [*engine.available_models(), *live_modes],
        "cleared": cleared,
    }


@app.get("/api/statistics", response_model=StatisticsResponse)
def statistics() -> StatisticsResponse:
    """대시보드용 이진(양품/불량) 기준 통계.

    기존 스키마를 유지하므로 대시보드 수정 없이 동작한다.
    결함 '유형' 분류 성능은 /api/statistics/detailed 를 사용할 것.
    """
    total_count = len(history)
    good_count = sum(1 for item in history if item.prediction == "good")
    defect_count = total_count - good_count
    defect_rate = (defect_count / total_count * 100) if total_count else 0.0
    average_inference_ms = (
        sum(item.inference_ms for item in history) / total_count
        if total_count
        else 0.0
    )
    elapsed_minutes = max((monotonic() - started_at) / 60, 1 / 60)

    metrics = _compute_metrics()
    counts = store.counts(session_id)

    return StatisticsResponse(
        session_id=session_id,
        spawned_count=max(spawned_count, counts["spawned_count"]),
        total_count=total_count,
        inspection_completed_count=total_count,
        inspection_failed_count=0,
        in_flight_count=max(0, max(spawned_count, counts["spawned_count"]) - total_count),
        good_count=good_count,
        defect_count=defect_count,
        defect_rate=round(defect_rate, 2),
        average_inference_ms=round(average_inference_ms, 2),
        throughput_ppm=round(total_count / elapsed_minutes, 2),
        **metrics,
    )


@app.get("/api/statistics/detailed")
def statistics_detailed() -> dict:
    """논문용 전체 통계. 이진 지표와 5클래스 지표를 함께 반환한다.

    response_model 을 지정하지 않으므로 schemas.py 수정이 필요 없다.
    """
    labeled = [item for item in history if item.ground_truth]
    latencies = [item.inference_ms for item in history]

    return {
        "model": live_mode or engine.model_name,
        "session_id": session_id,
        "total_count": len(history),
        "labeled_count": len(labeled),
        "latency_ms": _describe(latencies),
        "binary": _compute_metrics(),
        "multiclass": _compute_multiclass(labeled),
        "confidence": _confidence_split(labeled),
    }


@app.get("/api/history", response_model=list[PredictResponse])
def get_history(limit: int = 50) -> list[PredictResponse]:
    safe_limit = max(1, min(limit, 500))
    return store.load_history(session_id, safe_limit)


@app.get("/api/session")
def current_session() -> dict[str, object]:
    return {"session_id": session_id, "status": "active", **store.counts(session_id)}


@app.get("/api/events")
def events(after: str | None = None) -> list[dict[str, object]]:
    """현재 세션의 이벤트 조회. SSE/WebSocket 전환 전의 안정적인 이벤트 계약이다."""
    return store.events_after(session_id, after)


@app.get("/api/export.csv")
def export_csv() -> StreamingResponse:
    """현재 세션의 검사 이력을 Excel 호환 UTF-8 CSV로 내려받는다."""
    rows = store.load_history(session_id, 500)
    output = io.StringIO(newline="")
    output.write("\ufeff")
    writer = csv.writer(output)
    writer.writerow([
        "session_id",
        "image_id",
        "status",
        "prediction",
        "defect_type",
        "ground_truth",
        "confidence",
        "anomaly_score",
        "threshold",
        "inference_ms",
        "timestamp",
        "model", "sample_url",
    ])
    for item in rows:
        writer.writerow([
            item.session_id or session_id,
            item.image_id,
            item.status,
            item.prediction,
            item.defect_type,
            item.ground_truth or "",
            item.confidence,
            item.anomaly_score,
            item.threshold,
            item.inference_ms,
            item.timestamp,
            live_mode or engine.model_name, item.heatmap_url or "",
        ])

    filename = f"inspection-{session_id}.csv"
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _pdf_response(unity_screenshot: str | None = None) -> StreamingResponse:
    report, filename = build_inspector_report(
        statistics(),
        store.load_history(session_id, 500),
        session_id,
        live_mode or engine.model_name,
        unity_screenshot,
        comparison=comparison if live_mode else None,
    )
    return StreamingResponse(
        iter([report]),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/export.pdf")
def export_pdf() -> StreamingResponse:
    """현재 세션의 전체 검사 결과를 A4 PDF 보고서로 내려받는다."""
    return _pdf_response()


@app.post("/api/export.pdf")
async def export_pdf_with_screenshot(request: Request) -> StreamingResponse:
    payload = await request.json()
    return _pdf_response(payload.get("unity_screenshot"))


# ============================================================
# 지표 계산
# ============================================================


def _predicted_class(item: PredictResponse) -> str:
    """PredictResponse 에서 5클래스 예측값을 뽑는다.

    prediction 은 good/defect 이진값이므로, 결함 유형은 defect_type 을 본다.
    """
    if item.prediction == "good" or item.defect_type in {"none", "", None}:
        return "good"
    return _normalize_label(item.defect_type) or "good"


def _compute_metrics() -> dict[str, float | int]:
    """
    정답 라벨이 있는 건에 한해 이진(양품/불량) 기준 지표를 계산한다.
    불량을 Positive로 둔다.
    """
    labeled = [item for item in history if item.ground_truth]
    if not labeled:
        return {
            "labeled_count": 0,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
        }

    tp = fp = tn = fn = 0
    for item in labeled:
        actual_defect = item.ground_truth != "good"
        predicted_defect = item.prediction != "good"

        if actual_defect and predicted_defect:
            tp += 1
        elif not actual_defect and not predicted_defect:
            tn += 1
        elif not actual_defect and predicted_defect:
            fp += 1
        else:
            fn += 1

    total = len(labeled)
    accuracy = (tp + tn) / total * 100
    precision = (tp / (tp + fp) * 100) if (tp + fp) else 0.0
    recall = (tp / (tp + fn) * 100) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    return {
        "labeled_count": total,
        "accuracy": round(accuracy, 2),
        "precision": round(precision, 2),
        "recall": round(recall, 2),
        "f1_score": round(f1, 2),
    }


def _compute_multiclass(labeled: list[PredictResponse]) -> dict:
    """5클래스(양품 + 결함 4종) 기준 혼동행렬과 지표를 계산한다.

    이진 지표는 '불량을 다른 종류의 불량으로 오분류한 건'을 정답으로 세므로
    결함 유형 분류 성능을 과대평가한다. 논문에는 이 값을 사용해야 한다.
    """
    empty = {
        "classes": list(CLASSES),
        "confusion_matrix": [[0] * len(CLASSES) for _ in CLASSES],
        "accuracy": 0.0,
        "macro_precision": 0.0,
        "macro_recall": 0.0,
        "macro_f1": 0.0,
        "per_class": {},
        "type_confusion_count": 0,
        "false_negative_count": 0,
        "false_positive_count": 0,
    }
    if not labeled:
        return empty

    index = {name: i for i, name in enumerate(CLASSES)}
    matrix = [[0] * len(CLASSES) for _ in CLASSES]

    for item in labeled:
        actual = item.ground_truth
        predicted = _predicted_class(item)
        if actual not in index or predicted not in index:
            continue  # 알 수 없는 라벨은 집계에서 제외한다.
        matrix[index[actual]][index[predicted]] += 1

    total = sum(sum(row) for row in matrix)
    if total == 0:
        return empty

    correct = sum(matrix[i][i] for i in range(len(CLASSES)))

    per_class: dict[str, dict] = {}
    macro_p = macro_r = macro_f = 0.0
    for i, name in enumerate(CLASSES):
        tp = matrix[i][i]
        fp = sum(matrix[j][i] for j in range(len(CLASSES)) if j != i)
        fn = sum(matrix[i][j] for j in range(len(CLASSES)) if j != i)
        support = tp + fn

        precision = (tp / (tp + fp)) if (tp + fp) else 0.0
        recall = (tp / support) if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        macro_p += precision
        macro_r += recall
        macro_f += f1

        per_class[name] = {
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "support": support,
        }

    n = len(CLASSES)
    good_i = index["good"]

    # 미검출: 실제 불량인데 양품으로 판정 (제조 현장에서 가장 치명적)
    false_negative = sum(matrix[i][good_i] for i in range(n) if i != good_i)
    # 과검출: 실제 양품인데 불량으로 판정
    false_positive = sum(matrix[good_i][j] for j in range(n) if j != good_i)
    # 유형 혼동: 불량은 맞혔으나 종류를 틀림 (이진 지표에서는 '정답'으로 잡힘)
    type_confusion = sum(
        matrix[i][j]
        for i in range(n)
        for j in range(n)
        if i != good_i and j != good_i and i != j
    )

    return {
        "classes": list(CLASSES),
        "confusion_matrix": matrix,
        "accuracy": round(correct / total * 100, 2),
        "macro_precision": round(macro_p / n * 100, 2),
        "macro_recall": round(macro_r / n * 100, 2),
        "macro_f1": round(macro_f / n * 100, 2),
        "per_class": per_class,
        "type_confusion_count": type_confusion,
        "false_negative_count": false_negative,
        "false_positive_count": false_positive,
    }


def _confidence_split(labeled: list[PredictResponse]) -> dict:
    """정답/오답 신뢰도 분포를 분리한다.

    두 분포가 겹치지 않으면 신뢰도 임계값으로 오분류를 걸러낼 수 있다.
    suggested_threshold 는 그 경계값이며, 겹칠 경우 null 이 된다.
    """
    correct = [i.confidence for i in labeled if _predicted_class(i) == i.ground_truth]
    wrong = [i.confidence for i in labeled if _predicted_class(i) != i.ground_truth]

    threshold = None
    if correct and wrong and max(wrong) < min(correct):
        threshold = round((max(wrong) + min(correct)) / 2, 3)

    return {
        "correct": _describe(correct),
        "incorrect": _describe(wrong),
        "separable": threshold is not None,
        "suggested_threshold": threshold,
    }


def _describe(values: list[float]) -> dict:
    """평균·표준편차·최소·최대를 계산한다. 논문 표에 그대로 넣을 수 있다."""
    if not values:
        return {"count": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}

    n = len(values)
    mean = sum(values) / n
    variance = sum((v - mean) ** 2 for v in values) / n
    return {
        "count": n,
        "mean": round(mean, 3),
        "std": round(variance ** 0.5, 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def _normalize_label(value: str | None) -> str | None:
    """Unity가 보낸 라벨을 서버 표준 표기로 정리한다."""
    if not value:
        return None

    lowered = value.strip().lower()
    if lowered in {"", "none", "normal", "ok", "pass"}:
        return "good"
    if lowered in {"good", "bent", "color", "flip", "scratch"}:
        return lowered

    # colordefect, color_defect 같은 변형을 흡수한다.
    if "color" in lowered:
        return "color"
    if "scratch" in lowered:
        return "scratch"
    if "bent" in lowered or "bend" in lowered:
        return "bent"
    if "flip" in lowered:
        return "flip"
    return lowered


async def _parse_predict_request(request: Request) -> PredictRequest:
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        return PredictRequest.model_validate(await request.json())

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        return PredictRequest(
            image_id=str(form.get("image_id") or form.get("imageId") or "unity_product"),
            defect_type_hint=_optional_form_value(form.get("defect_type_hint") or form.get("defectTypeHint")),
            ground_truth=_optional_form_value(form.get("ground_truth") or form.get("groundTruth")),
            session_id=_optional_form_value(form.get("session_id") or form.get("sessionId")),
        )

    raise HTTPException(
        status_code=415,
        detail="Use application/json or multipart/form-data for /api/predict.",
    )


def _optional_form_value(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
