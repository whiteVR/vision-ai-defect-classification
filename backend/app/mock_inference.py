"""실측 기반 Mock 추론 엔진.

설계 원칙 — 관측된 '건수'를 원본으로 두고 확률은 실행 시점에 계산한다.
논문에 보고할 원본 수치와 시뮬레이션이 쓰는 확률이 같은 곳에서 나오므로
둘이 어긋날 수 없다.

평활(smoothing)이 필요한 이유:
  트랙 B에서 flip 은 23/23 을 맞혔다. 확률로 바꾸면 오분류율이 정확히 0이
  되는데, 이는 "절대 틀리지 않는다"는 주장이다. 23건 관측에서 0/23 의
  95% 신뢰구간 상한은 약 12% 이므로 그렇게 단정할 수 없다. 각 칸에
  SMOOTHING(0.5)을 더해 완화한다. 0.5 는 다항분포의 Jeffreys 사전분포로,
  무정보 사전분포 중 표준적으로 쓰이는 값이다.

  SMOOTHING = 0.0 으로 두면 실측 원본 그대로가 된다.
  논문 표에는 아래 *_COUNTS 의 원본 건수를 그대로 보고할 것.

출처:
  1단 PatchCore  train_patchcore.py, MVTec AD 공식 프로토콜, train/good 220장
  2단 분류기      train_defect_classifier.py, test 불량 93장, 5-fold 층화 CV
  지연시간        bench_latency.py, RTX 3070, batch=1
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from typing import Sequence

from backend.app.schemas import PredictResponse


# ============================================================
# 클래스 정의
# ============================================================
CLASSES: tuple[str, ...] = ("good", "bent", "color", "flip", "scratch")
DEFECT_CLASSES: tuple[str, ...] = CLASSES[1:]
CLASS_INDEX = {name: i for i, name in enumerate(CLASSES)}

DEFECT_TYPES = set(DEFECT_CLASSES)
GOOD_TYPES = {"", "good", "normal", "ok", "pass"}

# 각 칸에 더할 평활 계수. 0.0 이면 실측 원본 그대로.
SMOOTHING = 0.5


# ============================================================
# 1단 · PatchCore 실측 건수
# ============================================================
# 출처: artifacts/patchcore/results.json
#   image AUROC 99.9 / pixel AUROC 98.2 / 임계값 2.7526
#   TP 93  FP 1  TN 21  FN 0
#
# 양품 22장 중 21장 통과, 1장을 불량으로 오판(FP).
# 불량 93장은 전부 탐지(FN 0). 다만 유형은 구분하지 못한다.
STAGE1_GOOD_COUNTS = {"pass": 21, "flag": 1}
STAGE1_DEFECT_COUNTS: dict[str, dict[str, int]] = {
    "bent": {"detected": 25, "missed": 0},
    "color": {"detected": 22, "missed": 0},
    "flip": {"detected": 23, "missed": 0},
    "scratch": {"detected": 23, "missed": 0},
}


# ============================================================
# 2단 · 결함 유형 분류기 실측 건수
# ============================================================
# 출처: artifacts/classifier*/results.json
# 5-fold 층화 교차검증의 out-of-fold 예측 합산 4x4 행렬.
# 각 이미지가 정확히 한 번씩 검증에 쓰이므로 편향이 없다.
# 행 = 정답, 열 = 예측, 순서는 DEFECT_CLASSES.
STAGE2_COUNTS: dict[str, list[list[int]] | None] = {
    # EfficientNet-B0 — 정확도 84.95 (폴드 평균 84.97 ± 3.88)
    "efficientnet_b0": [
        [20, 5, 0, 0],   # bent    n=25
        [6, 16, 0, 0],   # color   n=22
        [0, 0, 23, 0],   # flip    n=23
        [2, 1, 0, 20],   # scratch n=23
    ],
    # ResNet-50 — train_defect_classifier.py --arch resnet50 실행 후 채울 것.
    # None 인 동안에는 해당 Cascade 모델이 등록되지 않는다.
    "resnet50": None,
}


# ============================================================
# 지연시간 프로파일 (평균 ms, 표준편차 ms)
# ============================================================
# 출처: artifacts/latency/latency.json
#   RTX 3070, batch=1, 워밍업 30회 후 200회 측정
#   PatchCore 256px / 분류기 224px / 메모리뱅크 2252 패치
#
# Cascade 는 가중 평균이다. 2단은 1단이 불량으로 판정한 건에만 실행되므로
# 불량률에 따라 실효 지연이 달라진다. 아래는 데이터셋 비율(80.9%) 기준.
LATENCY_PROFILES: dict[str, tuple[float, float]] = {
    "patchcore": (12.1, 0.2),
    "cascade_efficientnet_b0": (26.7, 1.3),
    "cascade_resnet50": (22.9, 0.3),
}


# ============================================================
# 혼동행렬 생성
# ============================================================


def _smooth(counts: Sequence[float]) -> list[float]:
    """건수에 평활 계수를 더해 합이 1인 확률로 변환한다."""
    adjusted = [count + SMOOTHING for count in counts]
    total = sum(adjusted)
    return [value / total for value in adjusted]


def _build_patchcore_matrix() -> list[list[float]]:
    """PatchCore 단독. 이상탐지 모델이라 결함 '유형'은 구분하지 못한다.

    불량 판정 건의 유형 예측은 균등분포로 둔다. 모델의 한계를 있는 그대로
    반영한 것이지 성능을 깎아내린 것이 아니다. PatchCore 의 강점은 이진
    판별(AUROC 99.9)이며 유형 분류는 애초에 수행하지 않는다.
    """
    uniform = 1.0 / len(DEFECT_CLASSES)

    pass_rate, flag_rate = _smooth([STAGE1_GOOD_COUNTS["pass"], STAGE1_GOOD_COUNTS["flag"]])
    matrix = [[pass_rate] + [flag_rate * uniform] * len(DEFECT_CLASSES)]

    for defect in DEFECT_CLASSES:
        stage1 = STAGE1_DEFECT_COUNTS[defect]
        detect_rate, miss_rate = _smooth([stage1["detected"], stage1["missed"]])
        matrix.append([miss_rate] + [detect_rate * uniform] * len(DEFECT_CLASSES))

    return matrix


def _build_cascade_matrix(stage2_counts: list[list[int]]) -> list[list[float]]:
    """1단(이진 판별) + 2단(유형 분류) 결합 행렬.

    양품 행: 1단을 통과하면 양품 확정. 오판(FP)된 건은 2단을 거치므로
      2단의 전체 예측 분포에 비례해 결함 4종에 배분한다. 관측된 FP 가 1건뿐이라
      실제로 어느 유형이 되는지는 확인되지 않았다 — 이 배분은 추정이며
      논문에 그렇게 명시할 것.

    결함 행: 1단이 놓친 비율은 양품 열로, 탐지한 비율은 2단 행을 따라 배분.
    """
    stage2 = [_smooth(row) for row in stage2_counts]

    # 2단이 각 유형을 예측한 전체 비율 — FP 배분 가중치.
    column_weights = [sum(row[j] for row in stage2) for j in range(len(DEFECT_CLASSES))]
    total_weight = sum(column_weights)
    column_weights = [weight / total_weight for weight in column_weights]

    pass_rate, flag_rate = _smooth([STAGE1_GOOD_COUNTS["pass"], STAGE1_GOOD_COUNTS["flag"]])
    matrix = [[pass_rate] + [flag_rate * weight for weight in column_weights]]

    for i, defect in enumerate(DEFECT_CLASSES):
        stage1 = STAGE1_DEFECT_COUNTS[defect]
        detect_rate, miss_rate = _smooth([stage1["detected"], stage1["missed"]])
        matrix.append([miss_rate] + [detect_rate * probability for probability in stage2[i]])

    return matrix


def _build_all_matrices() -> dict[str, list[list[float]]]:
    matrices = {"patchcore": _build_patchcore_matrix()}
    for arch, counts in STAGE2_COUNTS.items():
        if counts is not None:
            matrices[f"cascade_{arch}"] = _build_cascade_matrix(counts)
    # 지연시간이 없는 모델은 시뮬레이션에 쓸 수 없으므로 제외한다.
    return {name: matrix for name, matrix in matrices.items() if name in LATENCY_PROFILES}


CONFUSION_MATRICES: dict[str, list[list[float]]] = _build_all_matrices()

DEFAULT_MODEL = (
    "cascade_efficientnet_b0" if "cascade_efficientnet_b0" in CONFUSION_MATRICES else "patchcore"
)


# 대시보드 표기 → 내부 키
MODEL_ALIASES: dict[str, str] = {
    "patch-core": "patchcore",
    "cascade": "cascade_efficientnet_b0",
    "cascade-efficientnet-b0": "cascade_efficientnet_b0",
    "cascade-efficientnetb0": "cascade_efficientnet_b0",
    "cascade-resnet-50": "cascade_resnet50",
}


def normalize_model_name(raw: str | None) -> str:
    """대시보드가 보내는 표기를 내부 키로 변환한다."""
    if not raw:
        return DEFAULT_MODEL
    key = raw.strip().lower().replace(" ", "").replace("_", "-")
    key = MODEL_ALIASES.get(key, key.replace("-", "_"))
    return key if key in CONFUSION_MATRICES else DEFAULT_MODEL


@dataclass(frozen=True)
class MockInferenceInput:
    image_id: str
    defect_type_hint: str | None = None
    model: str | None = None


class MockInferenceEngine:
    """실측 혼동행렬 확률로 예측을 샘플링하는 Mock 추론 엔진.

    정답 힌트는 '정답 라벨'로만 쓰이고, 예측값은 해당 행의 확률분포에서
    샘플링한다. image_id 를 시드로 쓰는 결정론적 샘플링이므로 같은 제품 ID는
    항상 같은 결과를 낸다(실험 재현성).
    """

    threshold = 0.5

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        self._model = normalize_model_name(model)
        self._validate_matrices()

    # ---------------- 공개 API ----------------

    @property
    def model_name(self) -> str:
        return self._model

    def set_model(self, model: str) -> str:
        self._model = normalize_model_name(model)
        return self._model

    def available_models(self) -> list[str]:
        return sorted(CONFUSION_MATRICES.keys())

    def predict(self, inference_input: MockInferenceInput) -> PredictResponse:
        image_id = inference_input.image_id.strip() or "unity_product"
        model = normalize_model_name(inference_input.model) if inference_input.model else self._model

        ground_truth = self._resolve_ground_truth(image_id, inference_input.defect_type_hint)
        predicted = self._sample_prediction(image_id, model, ground_truth)

        is_correct = predicted == ground_truth
        prediction = "good" if predicted == "good" else "defect"
        defect_type = "none" if predicted == "good" else predicted

        payload = {
            "image_id": image_id,
            "prediction": prediction,
            "defect_type": defect_type,
            "confidence": round(self._sample_confidence(image_id, model, is_correct), 3),
            "anomaly_score": round(
                self._sample_anomaly_score(image_id, model, ground_truth, predicted), 3
            ),
            "threshold": self.threshold,
            "inference_ms": round(self._sample_latency(image_id, model), 2),
            "heatmap_url": None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        optional = {
            "ground_truth": "none" if ground_truth == "good" else ground_truth,
            "ground_truth_label": ground_truth,
            "is_correct": is_correct,
            "model_name": model,
        }
        for field, value in optional.items():
            if self._has_field(field):
                payload[field] = value

        return PredictResponse(**payload)

    # ---------------- 내부 구현 ----------------

    @staticmethod
    def _has_field(name: str) -> bool:
        fields = getattr(PredictResponse, "model_fields", None)
        if fields is None:  # pydantic v1
            fields = getattr(PredictResponse, "__fields__", {})
        return name in fields

    def _validate_matrices(self) -> None:
        if not CONFUSION_MATRICES:
            raise ValueError(
                "등록된 모델이 없습니다. STAGE2_COUNTS 와 LATENCY_PROFILES 를 확인하십시오."
            )
        for name, matrix in CONFUSION_MATRICES.items():
            if len(matrix) != len(CLASSES):
                raise ValueError(f"{name}: 행 개수가 {len(CLASSES)}이 아닙니다.")
            for i, row in enumerate(matrix):
                if len(row) != len(CLASSES):
                    raise ValueError(f"{name}[{CLASSES[i]}]: 열 개수 불일치.")
                if abs(sum(row) - 1.0) > 1e-6:
                    raise ValueError(f"{name}[{CLASSES[i]}]: 행 합이 {sum(row):.6f}입니다.")

    def _resolve_ground_truth(self, image_id: str, hint: str | None) -> str:
        normalized = (hint or "").strip().lower()
        if normalized in DEFECT_TYPES:
            return normalized
        if normalized in GOOD_TYPES:
            return "good"
        if "color" in normalized:
            return "color"

        lowered = image_id.lower()
        for defect in sorted(DEFECT_TYPES):
            if defect in lowered:
                return defect
        if "good" in lowered or "normal" in lowered:
            return "good"

        bucket = int(sha256(image_id.encode("utf-8")).hexdigest()[:8], 16) % 10
        if bucket < 7:
            return "good"
        return sorted(DEFECT_TYPES)[bucket % len(DEFECT_TYPES)]

    def _sample_prediction(self, image_id: str, model: str, ground_truth: str) -> str:
        row = CONFUSION_MATRICES[model][CLASS_INDEX[ground_truth]]
        draw = self._stable_unit(f"{image_id}|{model}|prediction")
        cumulative = 0.0
        for index, weight in enumerate(row):
            cumulative += weight
            if draw < cumulative:
                return CLASSES[index]
        return CLASSES[-1]

    def _sample_confidence(self, image_id: str, model: str, is_correct: bool) -> float:
        """정답일 때 높고 오분류일 때 낮은 신뢰도.

        두 분포를 일부 겹치게 두었다. 완전히 분리하면 신뢰도 임계값 하나로
        오분류가 100% 걸러지는데, 실제 모델에서는 일어나지 않는 일이다.
        """
        unit = self._stable_unit(f"{image_id}|{model}|confidence")
        if is_correct:
            return 0.72 + (unit ** 0.5) * 0.27   # 0.72 ~ 0.99
        return 0.52 + unit * 0.31                 # 0.52 ~ 0.83

    def _sample_anomaly_score(
        self, image_id: str, model: str, ground_truth: str, predicted: str
    ) -> float:
        """threshold 와 정합되는 이상 점수.

        FN 은 임계값 바로 아래, FP 는 바로 위에 놓아 임계값 조정 실험
        (ROC 곡선)이 의미를 갖도록 한다.
        """
        unit = self._stable_unit(f"{image_id}|{model}|anomaly")
        actual_defect = ground_truth != "good"
        predicted_defect = predicted != "good"

        if not actual_defect and not predicted_defect:      # TN
            return 0.05 + unit * 0.25
        if actual_defect and predicted_defect:              # TP
            return 0.66 + unit * 0.32
        if actual_defect and not predicted_defect:          # FN
            return 0.34 + unit * 0.15
        return 0.51 + unit * 0.17                           # FP

    def _sample_latency(self, image_id: str, model: str) -> float:
        mean, std = LATENCY_PROFILES.get(model, (12.0, 1.0))
        return max(self._stable_gauss(f"{image_id}|{model}|latency", mean, std), 0.5)

    # ---------------- 결정론적 난수 ----------------

    @staticmethod
    def _stable_unit(key: str) -> float:
        digest = int(sha256(key.encode("utf-8")).hexdigest()[:12], 16)
        return digest / float(0x1000000000000)

    def _stable_gauss(self, key: str, mean: float, std: float) -> float:
        u1 = max(self._stable_unit(f"{key}:u1"), 1e-12)
        u2 = self._stable_unit(f"{key}:u2")
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return mean + z * std