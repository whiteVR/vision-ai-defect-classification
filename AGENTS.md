# AGENTS.md

## 프로젝트 개요

이 저장소는 MVTec AD Metal Nut 데이터를 이용한
비전 AI 기반 불량품 자동 분류 시스템 프로젝트이다.

프로젝트의 상세 배경, 데이터 기준, 모델 구성 및 KPI는
`docs/PROJECT_CONTEXT.md`를 따른다.

작업을 시작하기 전에 다음 파일과 폴더를 우선 확인한다.

1. `docs/PROJECT_CONTEXT.md`
2. `docs/reference/`
3. `data/mvtec_ad/metal_nut/`
4. `frontend/Dashboard_Sim/package.json`
5. 기존 소스 코드와 Git 변경사항

## 주요 목표

다음 기능을 단계적으로 구현한다.

1. MVTec AD Metal Nut 데이터 검증
2. PatchCore 이상탐지 모델 학습 및 평가
3. 단일 이미지 추론 기능
4. FastAPI 기반 추론 API
5. 기존 React 대시보드와 API 연결
6. 가상 공장 시뮬레이션
7. 통합 성능 검증 및 배포

## 작업 순서

다음 순서를 원칙으로 한다.

1. 현재 파일과 실행 환경 점검
2. 구현 계획 제시
3. 최소 기능 단위로 구현
4. 실행 및 테스트
5. 오류 수정
6. 변경 파일과 검증 결과 보고
7. 다음 단계 제안

복잡하거나 여러 파일을 수정하는 작업은 코드를 작성하기 전에
먼저 계획을 제시한다.

## 프로젝트 구조

- `data/`: 원본 데이터셋
- `docs/`: 프로젝트 설명과 참고자료
- `backend/`: Python 모델 및 FastAPI
- `frontend/`: React 대시보드
- `models/`: 학습된 모델 파일
- `outputs/`: 평가 결과, 그래프, 히트맵, 로그
- `simulator/`: 가상 공장 시뮬레이션
- `tests/`: 자동 테스트

기존 폴더 구조를 확인하지 않고 중복 폴더나 새 프로젝트를 만들지 않는다.

## 데이터 사용 규칙

MVTec AD Metal Nut 공식 데이터 구조는 다음과 같다.

- 훈련: `data/mvtec_ad/metal_nut/train/good`
- 테스트 정상: `data/mvtec_ad/metal_nut/test/good`
- 테스트 불량:
  - `test/bent`
  - `test/color`
  - `test/flip`
  - `test/scratch`
- 정답 마스크: `data/mvtec_ad/metal_nut/ground_truth`

PatchCore 훈련에는 공식 원칙에 따라 `train/good`만 사용한다.

`test` 폴더의 이미지를 PatchCore 훈련에 사용하지 않는다.

데이터를 분할한 후에 Train 데이터만 증강한다.
동일 원본의 증강 이미지가 Validation 또는 Test에 유입되지 않게 한다.

공식 데이터 수와 프로젝트 문서의 작업 데이터 수를 구분한다.

- 공식 Metal Nut 데이터: 총 335장
- 프로젝트 문서의 작업 데이터: 총 351장
- 351장은 공식 원본이 아니라 합성·증강·재구성 데이터일 수 있다.

확인되지 않은 데이터 수나 모델 성능을 임의로 만들어내지 않는다.

## 모델 개발 규칙

첫 번째 기준 모델은 PatchCore로 한다.

모델 구현 순서는 다음과 같다.

1. PatchCore
2. EfficientNet-B0
3. ResNet-50
4. YOLOv8n
5. Cascade
6. Ensemble

모델별 역할은 다음과 같다.

- PatchCore: 정상 데이터 기반 이상탐지
- EfficientNet-B0: 양품·불량 이진 분류
- ResNet-50: 결함 유형 분류
- YOLOv8n: 결함 위치 탐지
- Cascade: 이진 분류 후 결함 유형 세분류
- Ensemble: CNN과 이상탐지 결과 결합

학습 결과에는 반드시 다음 정보를 기록한다.

- 데이터 분할 기준
- random seed
- 모델 체크포인트
- 학습 환경
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- AUROC
- 추론시간 평균
- P95 및 P99 추론시간

## 대시보드 규칙

기존 `frontend/Dashboard_Sim` 코드를 우선 재사용한다.

기존 대시보드를 확인하지 않고 새로운 프론트엔드 프로젝트를 만들지 않는다.

작업 전 반드시 다음을 확인한다.

1. `package.json`
2. `scripts`
3. 현재 프레임워크
4. 기존 컴포넌트
5. 기존 차트 및 스타일
6. API 연결 여부

`npm run dev`를 무조건 사용하지 않는다.
먼저 `npm run`으로 사용 가능한 스크립트를 확인한다.

기존 프로젝트가 Create React App이면 `npm start`를 사용하고,
Vite 프로젝트이면 `npm run dev`를 사용한다.

대시보드는 초기에는 Mock 데이터를 사용하고,
추론 API가 안정된 후 실제 데이터로 교체한다.

대시보드의 주요 기능은 다음과 같다.

- API 연결 상태
- 검사 이미지
- 정상·불량 판정
- 결함 유형
- Confidence
- Anomaly Score
- 추론시간
- 결함 히트맵
- 양품·불량 누적 통계
- 결함 유형별 분포
- 검사 이력
- 처리량 PPM

## API 규칙

FastAPI를 사용하여 모델과 대시보드를 연결한다.

기본 API는 다음과 같다.

- `GET /api/health`
- `POST /api/predict`
- `GET /api/statistics`
- `GET /api/history`

`POST /api/predict` 응답은 다음 구조를 기준으로 한다.

```json
{
  "image_id": "metal_nut_001",
  "prediction": "defect",
  "defect_type": "unknown",
  "confidence": 0.982,
  "anomaly_score": 0.847,
  "inference_ms": 34.2,
  "heatmap_url": "/outputs/heatmaps/metal_nut_001.png"
}
```
