# 비전 AI 기반 불량품 자동 분류 시스템

> Vision AI-based Automated Defect Classification System  
> MVTec AD Metal Nut 기반 가상 시뮬레이션 프로젝트

## 1. 프로젝트 개요

본 프로젝트는 컨베이어를 통해 이동하는 금속 너트의 외관 결함을 비전 AI로 검출하고, 양품과 불량품을 자동 분류하는 시스템을 구현하는 것을 목적으로 한다.

MVTec AD의 Metal Nut 이미지 데이터를 사용하여 AI 모델을 학습·평가하고, Python 기반 추론 시스템과 React 기반 대시보드를 연결한다.

최종적으로 다음 처리 흐름을 구현한다.

```text
제품 투입
→ 컨베이어 이송
→ 센서 감지
→ 비전 카메라 촬영
→ AI 모델 추론
→ 정상·불량 판정
→ PLC 제어
→ 분류 액추에이터 작동
→ 검사 결과 저장
→ 대시보드 시각화
```

본 프로젝트는 실제 생산설비를 직접 제어하기 전, 데이터·모델·시스템 구조와 처리시간을 검증하는 가상 시뮬레이션 프로젝트이다.

프로젝트 기본 경로는 다음과 같다.

```text
G:\Codex\vision-ai-defect-classification
```

---

## 2. 프로젝트 목표

본 프로젝트의 주요 목표는 다음과 같다.

1. MVTec AD Metal Nut 데이터셋의 구조와 이미지 수를 검증한다.
2. 정상 데이터 기반 PatchCore 이상탐지 모델을 구현한다.
3. EfficientNet-B0, ResNet-50, YOLOv8n과 성능을 비교한다.
4. CNN 분류 모델과 이상탐지 모델의 결합 가능성을 검토한다.
5. 단일 이미지에 대한 정상·불량 판정 기능을 구현한다.
6. 결함 위치를 Anomaly Map 또는 Heatmap으로 시각화한다.
7. FastAPI를 이용해 AI 모델을 API로 제공한다.
8. 기존 React 대시보드와 추론 API를 연결한다.
9. 컨베이어·카메라·AI·PLC·액추에이터를 가상 객체로 구현한다.
10. 처리 지연시간과 처리량을 시뮬레이션한다.
11. 정상 운전, 불량 급증, 속도 변경, 조명 변화 등의 시나리오를 검증한다.
12. 실제 제조라인으로 확장할 수 있는 모듈형 구조를 설계한다.

---

## 3. 연구 질문

### 3.1 RQ1

제조 결함 유형별로 가장 효과적인 딥러닝 아키텍처는 무엇인가?

비교 대상은 다음과 같다.

- EfficientNet-B0
- ResNet-50
- YOLOv8n
- PatchCore
- Cascade
- Ensemble

### 3.2 RQ2

불량 샘플이 적은 제조 환경에서 이상탐지 기반 접근은 지도학습 분류 모델보다 어떤 장점을 갖는가?

PatchCore는 정상 이미지만으로 학습할 수 있으므로 다음 상황에 적합한지 확인한다.

- 불량 이미지가 적은 경우
- 새로운 결함이 발생할 수 있는 경우
- 결함 유형 라벨이 충분하지 않은 경우
- 결함 위치의 시각화가 필요한 경우

### 3.3 RQ3

가상 시뮬레이션 기반 검증은 실제 제조라인 적용 가능성을 어느 수준까지 예측할 수 있는가?

가상 시뮬레이션에서는 다음 항목을 검증한다.

- 센서와 카메라의 동작 순서
- AI 모델 추론시간
- PLC 명령 전달시간
- 액추에이터 응답시간
- 컨베이어 속도
- 제품 간격
- 분당 처리량
- 시나리오별 시스템 안정성

가상 시뮬레이션 결과는 실제 제조라인의 실측값과 구분한다.

---

## 4. 데이터셋

### 4.1 공식 데이터셋

본 프로젝트는 MVTec AD의 Metal Nut 데이터를 사용한다.

공식 데이터 구성은 다음과 같다.

| 구분        | 이미지 수 |
| ----------- | --------: |
| Train Good  |       220 |
| Test Good   |        22 |
| Test Defect |        93 |
| 전체        |       335 |

결함 유형은 다음과 같다.

- Bent: 너트의 휘어짐 또는 형상 변형
- Color: 표면 색상 이상 또는 변색
- Flip: 너트가 뒤집힌 상태
- Scratch: 표면 스크래치 또는 긁힘

공식 데이터 폴더 구조는 다음과 같다.

```text
data/
└─ mvtec_ad/
   └─ metal_nut/
      ├─ train/
      │  └─ good/
      ├─ test/
      │  ├─ good/
      │  ├─ bent/
      │  ├─ color/
      │  ├─ flip/
      │  └─ scratch/
      └─ ground_truth/
         ├─ bent/
         ├─ color/
         ├─ flip/
         └─ scratch/
```

각 폴더의 용도는 다음과 같다.

| 폴더           | 용도                              |
| -------------- | --------------------------------- |
| `train/good`   | PatchCore 훈련용 정상 이미지      |
| `test/good`    | 정상 테스트 이미지                |
| `test/bent`    | 휘어짐 불량 테스트 이미지         |
| `test/color`   | 색상 불량 테스트 이미지           |
| `test/flip`    | 뒤집힘 불량 테스트 이미지         |
| `test/scratch` | 스크래치 불량 테스트 이미지       |
| `ground_truth` | 불량 영역의 픽셀 단위 정답 마스크 |

### 4.2 기존 프로젝트 문서의 작업 데이터

기존 프로젝트 보고서에는 다음과 같은 데이터 수가 기록되어 있다.

| 클래스  | 기존 보고서 이미지 수 |
| ------- | --------------------: |
| Good    |                   242 |
| Bent    |                    33 |
| Color   |                    22 |
| Flip    |                    17 |
| Scratch |                    37 |
| 합계    |                   351 |

기존 보고서의 351장은 공식 Metal Nut 데이터 335장과 일치하지 않는다.

따라서 기존 보고서의 데이터는 다음 중 하나일 수 있다.

- 공식 데이터 재구성
- 합성 데이터 추가
- 증강 데이터 포함
- 가상 프로젝트 설정값
- 보고서 작성 과정에서 생성된 데이터

실제 구현에서는 공식 원본 335장을 기준으로 데이터 구조와 이미지 수를 먼저 검증한다.

### 4.3 데이터 사용 원칙

PatchCore는 다음 원칙을 적용한다.

```text
훈련:
data/mvtec_ad/metal_nut/train/good

테스트:
data/mvtec_ad/metal_nut/test

정답 마스크:
data/mvtec_ad/metal_nut/ground_truth
```

PatchCore 훈련에는 `train/good`만 사용한다.

`test` 폴더의 이미지는 PatchCore 훈련에 사용하지 않는다.

EfficientNet-B0과 ResNet-50처럼 불량 유형을 직접 학습하는 지도학습 모델은 별도의 불량 훈련 데이터가 필요하다.

공식 테스트 이미지를 지도학습 훈련에 사용할 경우 공식 MVTec AD 벤치마크 결과로 간주하지 않는다.

데이터 증강이 필요한 경우 다음 원칙을 적용한다.

1. 원본 이미지 기준으로 Train, Validation, Test를 먼저 분리한다.
2. Train 데이터에만 증강을 적용한다.
3. Validation과 Test에는 증강을 적용하지 않는다.
4. 동일 원본의 증강 이미지가 서로 다른 데이터 분할에 포함되지 않게 한다.
5. 데이터 분할에 사용한 random seed를 기록한다.

---

## 5. 모델 구성

### 5.1 PatchCore

PatchCore는 본 프로젝트의 첫 번째 기준 모델이다.

주요 목적은 다음과 같다.

- 정상 이미지만으로 학습
- 비정상 이미지 탐지
- 새로운 불량 유형 대응
- Anomaly Score 산출
- Anomaly Map 생성
- 결함 위치 시각화

PatchCore의 기본 출력은 다음과 같다.

```text
이미지 수준 결과:
- 정상 또는 불량
- Anomaly Score
- 판정 임계값
- 추론시간

픽셀 수준 결과:
- Anomaly Map
- 결함 Heatmap
- Ground Truth 비교
```

PatchCore의 평가 지표는 다음과 같다.

- Image-level AUROC
- Pixel-level AUROC
- AUPRO
- Precision
- Recall
- F1-Score
- 추론시간 평균
- P95 추론시간
- P99 추론시간

### 5.2 EfficientNet-B0

EfficientNet-B0은 양품과 불량품을 빠르게 구분하는 이진 분류 모델로 사용한다.

예상 역할은 다음과 같다.

```text
입력 이미지
→ EfficientNet-B0
→ Good 또는 Defect
```

장점:

- 모델 크기가 비교적 작음
- 빠른 추론
- 1차 필터에 적합

주의사항:

- 불량 훈련 데이터가 필요함
- 공식 MVTec AD의 불량 이미지는 테스트용임
- 별도 불량 데이터 또는 합성 데이터 확보가 필요함

### 5.3 ResNet-50

ResNet-50은 결함 유형을 분류하는 다중 분류 모델로 사용한다.

출력 클래스는 다음과 같다.

```text
Good
Bent
Color
Flip
Scratch
```

장점:

- 결함 유형 세분류 가능
- 구조가 안정적이고 비교 실험에 적합

주의사항:

- 각 결함 유형의 학습 데이터 필요
- 클래스 불균형 처리 필요
- 클래스별 Recall과 혼동행렬 확인 필요

### 5.4 YOLOv8n

YOLOv8n은 결함 위치를 바운딩박스로 탐지하는 모델로 사용한다.

MVTec AD는 픽셀 단위 Ground Truth 마스크를 제공하므로 YOLO 학습을 위해 다음 변환이 필요하다.

```text
Ground Truth Mask
→ 결함 영역 추출
→ Bounding Box 계산
→ YOLO 라벨 형식 변환
```

YOLOv8n 평가 지표는 다음과 같다.

- Precision
- Recall
- mAP50
- mAP50-95
- 결함 유형별 AP
- 추론시간

### 5.5 Cascade

Cascade 구조는 다음과 같다.

```text
1단계: EfficientNet-B0
→ Good / Defect 판정

2단계: ResNet-50
→ Bent / Color / Flip / Scratch 분류
```

Cascade의 목적은 다음과 같다.

- 정상 제품의 빠른 통과
- 불량 의심 제품의 세부 분류
- 전체 연산량 감소
- 결함 유형 설명력 향상

### 5.6 Ensemble

Ensemble 구조는 CNN 분류와 이상탐지 결과를 결합한다.

```text
EfficientNet-B0 판정
+
PatchCore Anomaly Score
→ 최종 판정
```

Ensemble의 목적은 다음과 같다.

- 불량 미검출 감소
- 미지 결함 대응
- Recall 향상
- CNN과 이상탐지의 상호 보완

모델의 최종 결합 방식은 검증 결과에 따라 결정한다.

---

## 6. 성능 목표

### 6.1 AI 성능 목표

| 지표        |       목표 |
| ----------- | ---------: |
| Recall      | 99.5% 이상 |
| Precision   | 97.0% 이상 |
| F1-Score    | 98.0% 이상 |
| Accuracy    | 98.0% 이상 |
| AI 추론시간 | 100ms 이하 |

Recall을 최우선 지표로 사용한다.

제조라인에서는 불량품이 양품으로 판정되는 False Negative가 양품이 불량으로 판정되는 False Positive보다 치명적이기 때문이다.

### 6.2 시스템 성능 목표

| 지표           |        목표 |
| -------------- | ----------: |
| 전체 처리 지연 |  200ms 이하 |
| 처리량         | 40 PPM 이상 |
| 가동률         |  99.5% 이상 |
| 오분류율       |   0.5% 이하 |

위 수치는 프로젝트 목표값이다.

실제 모델 학습 및 시뮬레이션 결과가 나오기 전에는 달성값으로 표현하지 않는다.

### 6.3 결과 구분

모든 결과는 다음과 같이 구분한다.

- 목표값
- 모델 학습 실측값
- 단일 이미지 추론 실측값
- 시스템 시뮬레이션값
- 실제 장비 실증값

시뮬레이션 성능을 실제 제조라인 성능으로 표현하지 않는다.

---

## 7. 시스템 구성

### 7.1 전체 처리 흐름

```text
ProductGenerator
→ ConveyorBelt
→ PhotoelectricSensor
→ VisionCamera
→ AIEngine
→ PLCController
→ RobotActuator
→ DataLogger
→ Dashboard
```

### 7.2 컨베이어

기존 프로젝트의 기준 사양은 다음과 같다.

| 항목      | 값              |
| --------- | --------------- |
| 길이      | 3,000mm         |
| 폭        | 400mm           |
| 기준 속도 | 200mm/s         |
| 가변 속도 | 0~500mm/s       |
| 제품 간격 | 300mm           |
| 촬영 위치 | 1,500mm         |
| 엔코더    | 1,024 pulse/rev |

### 7.3 비전 카메라

| 항목     | 값              |
| -------- | --------------- |
| 카메라   | 5MP GigE        |
| 해상도   | 2448×2048       |
| 프레임   | 30fps           |
| 트리거   | 하드웨어 트리거 |
| 렌즈     | 25mm            |
| 조명     | White LED Ring  |
| 스트로브 | 500μs           |

실제 프로젝트에서는 MVTec 이미지를 가상 카메라 입력으로 사용한다.

### 7.4 PLC

PLC의 주요 역할은 다음과 같다.

- 센서 입력 처리
- 카메라 촬영 명령
- AI 판정 결과 수신
- 제품 위치 추적
- 액추에이터 작동 명령
- 타이밍 동기화
- 인터록 및 알람

기존 설정은 다음과 같다.

```text
프로토콜: Modbus TCP
스캔 주기: 10ms
```

### 7.5 액추에이터

가상 분류 장치는 공압 다이버터 방식으로 설정한다.

```text
양품: 직진
불량: 좌측 배출
응답시간: 50ms
스트로크: 100mm
```

### 7.6 처리시간

기획 단계의 기준 처리시간은 다음과 같다.

| 구간             |    기준시간 |
| ---------------- | ----------: |
| 센서 감지→카메라 |        50ms |
| 이미지 촬영      |        10ms |
| AI 추론          | 모델별 측정 |
| 판정→액추에이터  |        20ms |

모델별 AI 추론시간은 실제 실행환경에서 다시 측정한다.

---

## 8. 대시보드

### 8.1 기존 대시보드

기존 React 대시보드가 다음 위치에 존재한다.

```text
frontend/Dashboard_Sim
```

기존 대시보드는 삭제하거나 새 프로젝트로 덮어쓰지 않는다.

작업 전에 다음 파일을 확인한다.

```text
frontend/Dashboard_Sim/package.json
frontend/Dashboard_Sim/src/
frontend/Dashboard_Sim/public/
frontend/Dashboard_Sim/vite.config.*
```

현재 `npm run dev` 실행 시 다음 오류가 발생한 상태이다.

```text
npm error Missing script: "dev"
```

따라서 다음 명령으로 실제 실행 스크립트를 먼저 확인해야 한다.

```powershell
cd G:\Codex\vision-ai-defect-classification\frontend\Dashboard_Sim
npm run
Get-Content .\package.json
```

`package.json`에 다음과 같이 `start`가 있으면 Create React App일 수 있다.

```json
{
  "scripts": {
    "start": "react-scripts start"
  }
}
```

이 경우 실행 명령은 다음과 같다.

```powershell
npm install
npm start
```

Vite 프로젝트라면 다음과 같은 스크립트가 있어야 한다.

```json
{
  "scripts": {
    "dev": "vite",
    "build": "vite build",
    "preview": "vite preview"
  }
}
```

이 경우 실행 명령은 다음과 같다.

```powershell
npm install
npm run dev
```

실제 `package.json`을 확인하기 전에는 실행 명령을 임의로 변경하지 않는다.

### 8.2 대시보드 개발 시점

대시보드는 다음 순서로 개발한다.

```text
기존 대시보드 실행 확인
→ Mock 데이터 화면 유지
→ PatchCore 구현
→ FastAPI 구현
→ 대시보드 API 연결
→ 실시간 통계 연결
→ 시뮬레이션 연결
→ 배포
```

기존 화면 골격은 초기에 보존하고, 실제 AI 데이터 연결은 모델과 API가 정상적으로 동작한 후 수행한다.

### 8.3 주요 화면

대시보드는 다음 정보를 표시한다.

- 백엔드 API 연결 상태
- 현재 검사 이미지
- 정상·불량 판정
- 결함 유형
- Confidence
- Anomaly Score
- AI 추론시간
- 결함 Heatmap
- 총 검사 수
- 양품 수
- 불량 수
- 불량률
- Accuracy
- Precision
- Recall
- F1-Score
- 처리량 PPM
- 결함 유형별 분포
- 불량률 추이
- 검사 이력
- 시스템 알람

### 8.4 Mock 데이터와 실제 데이터

초기 대시보드는 Mock 데이터를 사용한다.

FastAPI 구현 후 Mock 데이터와 동일한 JSON 구조로 실제 추론 결과를 반환한다.

대시보드 컴포넌트를 크게 수정하지 않고 데이터 소스만 교체할 수 있게 설계한다.

---

## 9. 백엔드 API

### 9.1 기술 구성

백엔드는 다음 기술을 사용한다.

- Python
- PyTorch
- FastAPI
- Uvicorn
- OpenCV
- Pillow
- NumPy
- Pydantic

### 9.2 기본 API

다음 API를 기본으로 구현한다.

```text
GET  /api/health
POST /api/predict
GET  /api/statistics
GET  /api/history
```

### 9.3 Health API

```text
GET /api/health
```

예상 응답:

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "patchcore",
  "device": "cuda"
}
```

### 9.4 Predict API

```text
POST /api/predict
```

예상 응답:

```json
{
  "image_id": "metal_nut_001",
  "prediction": "defect",
  "defect_type": "unknown",
  "confidence": 0.982,
  "anomaly_score": 0.847,
  "threshold": 0.5,
  "inference_ms": 34.2,
  "heatmap_url": "/outputs/heatmaps/metal_nut_001.png",
  "timestamp": "2026-07-27T10:00:00+09:00"
}
```

### 9.5 Statistics API

```text
GET /api/statistics
```

예상 응답:

```json
{
  "total_count": 1000,
  "good_count": 970,
  "defect_count": 30,
  "defect_rate": 3.0,
  "average_inference_ms": 34.2,
  "throughput_ppm": 40
}
```

### 9.6 API 변경 원칙

API 응답 구조를 변경할 경우 다음을 함께 수정한다.

1. FastAPI 응답 모델
2. 프론트엔드 TypeScript 또는 JavaScript 타입
3. API 호출 함수
4. Mock 데이터
5. 대시보드 컴포넌트
6. API 테스트
7. 관련 문서

---

## 10. 개발 순서

### 10.1 1단계: 프로젝트 점검

수행 내용:

- 폴더 구조 확인
- 참고문서 확인
- 데이터셋 확인
- 이미지 수 확인
- Python 버전 확인
- Node.js 버전 확인
- 기존 대시보드 구조 확인
- Git 상태 확인

완료 기준:

- 데이터 누락 없음
- 프로젝트 경로 확인
- 기존 대시보드 실행 명령 확인

### 10.2 2단계: 기존 대시보드 실행

수행 내용:

- `package.json` 확인
- `npm run` 확인
- 패키지 설치
- 개발 서버 실행
- 화면 오류 확인
- 기존 화면 캡처
- 기준 버전 Git 저장

완료 기준:

- 기존 대시보드가 브라우저에서 정상 표시됨
- 콘솔 오류 없음
- 기준 버전 보존 완료

### 10.3 3단계: PatchCore 구현

수행 내용:

- 데이터 로더
- 이미지 전처리
- 특징 추출
- Memory Bank
- Coreset Sampling
- Anomaly Score
- Anomaly Map
- 모델 저장
- 평가 코드
- 단일 이미지 추론

완료 기준:

- `train/good` 학습 성공
- `test` 평가 성공
- 모델 체크포인트 저장
- 단일 이미지 정상·불량 판정
- Heatmap 생성

### 10.4 4단계: FastAPI 구현

수행 내용:

- 모델 로딩
- Health API
- Predict API
- Statistics API
- History API
- 이미지 업로드
- 오류 처리
- API 테스트

완료 기준:

- `/api/health` 응답 성공
- `/api/predict` 추론 성공
- `/docs` API 문서 정상 표시
- 테스트 통과

### 10.5 5단계: 대시보드 연결

수행 내용:

- API 클라이언트 작성
- 이미지 업로드
- 판정 결과 표시
- Anomaly Score 표시
- Heatmap 표시
- 처리시간 표시
- 검사 이력 표시
- 오류 상태 표시

완료 기준:

- 브라우저에서 이미지 선택
- API 전송
- AI 추론
- 대시보드 결과 표시
- 오류 처리 정상

### 10.6 6단계: 시뮬레이션 구현

수행 내용:

- ProductGenerator
- ConveyorBelt
- VisionCamera
- VirtualAIEngine
- PLCController
- RobotActuator
- DataLogger

검증 시나리오:

1. 정상 운전
2. 불량률 급증
3. 컨베이어 속도 변경
4. 조명 변화
5. 모델 비교

### 10.7 7단계: 통합 검증

수행 내용:

- 모델 성능 평가
- API 응답시간
- 전체 처리 지연
- 처리량 PPM
- 반복 실행
- 오류 상황
- 장시간 운전
- 로그 검토

### 10.8 8단계: 배포

수행 내용:

- 프론트엔드 프로덕션 빌드
- 백엔드 배포 구조
- 환경변수 설정
- CORS 설정
- HTTPS
- 모델 경로
- 로그 저장
- 배포 후 동작 확인

---

## 11. 현재 상태

현재 프로젝트 상태는 다음과 같다.

### 완료된 항목

- 6단계 프로젝트 기획자료 확보
- 통합 최종보고서 작성
- MVTec AD Metal Nut 다운로드
- 프로젝트 기본 폴더 생성
- 기존 React 대시보드 보유
- Codex를 이용한 단계별 개발 계획 수립
- AGENTS.md 작성 계획 수립
- PROJECT_CONTEXT.md 작성

### 진행 중인 항목

- Metal Nut 데이터의 프로젝트 폴더 배치
- 공식 데이터 이미지 수 확인
- 기존 대시보드 실행 방법 확인
- 기존 `package.json`의 scripts 확인

### 확인된 문제

기존 대시보드 위치:

```text
G:\Codex\vision-ai-defect-classification\frontend\Dashboard_Sim
```

발생한 오류:

```text
npm error Missing script: "dev"
```

확인할 명령:

```powershell
npm run
Get-Content .\package.json
```

### 아직 시작하지 않은 항목

- PatchCore 학습
- 모델 평가
- 단일 이미지 추론
- FastAPI 구현
- 대시보드 API 연결
- 가상 공장 시뮬레이션
- 통합 검증
- 최종 배포

### 다음 작업

다음 작업은 기존 대시보드의 `package.json`과 폴더 구조를 확인하여 정확한 실행 명령을 찾는 것이다.

대시보드가 정상 실행되면 기준 버전을 Git에 저장하고 PatchCore 구현 단계로 이동한다.

---

## 12. 주요 주의사항

### 12.1 데이터 관련

1. 공식 데이터 335장과 기존 보고서의 351장을 구분한다.
2. 확인되지 않은 데이터를 임의로 생성했다고 표현하지 않는다.
3. PatchCore 훈련에는 `train/good`만 사용한다.
4. PatchCore 테스트 이미지를 훈련에 사용하지 않는다.
5. 데이터 증강은 Train 데이터에만 적용한다.
6. 원본 이미지와 증강 이미지의 데이터 누수를 방지한다.
7. 데이터 분할과 random seed를 기록한다.

### 12.2 모델 관련

1. 첫 번째 기준 모델은 PatchCore로 한다.
2. 모델 성능을 임의로 만들어내지 않는다.
3. 실제 학습 결과와 시뮬레이션 결과를 구분한다.
4. 모델 저장 경로와 모델 버전을 기록한다.
5. 평가에 사용한 데이터와 실행환경을 기록한다.
6. Accuracy만 사용하지 않고 Recall과 F1을 함께 평가한다.
7. PatchCore는 AUROC와 이상영역 지표를 함께 평가한다.

### 12.3 대시보드 관련

1. 기존 대시보드를 먼저 확인한다.
2. 기존 화면을 삭제하거나 무조건 다시 만들지 않는다.
3. `package.json`을 확인하기 전 실행 명령을 추측하지 않는다.
4. 기존 대시보드를 기준 버전으로 보존한다.
5. 초기에는 Mock 데이터를 사용한다.
6. API 구조를 확정한 후 실제 AI 결과를 연결한다.
7. 로딩·빈 데이터·통신 오류 화면을 구현한다.
8. 프론트엔드 수정 후 개발 서버와 프로덕션 빌드를 모두 확인한다.

### 12.4 API 관련

1. API 응답 구조를 명확하게 정의한다.
2. 백엔드와 프론트엔드가 동일한 필드명을 사용한다.
3. 오류 응답 형식을 통일한다.
4. 이미지 파일의 크기와 확장자를 검증한다.
5. 모델이 로딩되지 않은 상태를 처리한다.
6. 추론 실패 시 대시보드에 명확한 오류를 표시한다.

### 12.5 시스템 관련

1. AI 추론시간과 전체 시스템 지연을 구분한다.
2. 평균뿐 아니라 P95와 P99 지연시간을 확인한다.
3. 처리량과 단일 제품 처리시간을 구분한다.
4. 통신 장애와 모델 장애에 대한 Fail-safe를 고려한다.
5. 실제 PLC 연결 전에는 가상 PLC를 사용한다.

### 12.6 Git 및 보안

다음 항목은 Git에 커밋하지 않는다.

```text
data/
models/
outputs/
.env
.venv/
node_modules/
dist/
__pycache__/
*.pyc
*.log
```

API 키, 비밀번호, 사용자 개인정보는 코드나 문서에 직접 작성하지 않는다.

### 12.7 Codex 작업 원칙

Codex는 작업을 시작하기 전에 다음을 수행해야 한다.

1. `AGENTS.md` 읽기
2. `docs/PROJECT_CONTEXT.md` 읽기
3. 현재 폴더 구조 확인
4. 기존 코드 확인
5. Git 변경사항 확인
6. 구현 계획 제시
7. 사용자의 요청 범위 안에서 수정
8. 테스트 실행
9. 변경 파일과 결과 보고

실행하지 않은 테스트를 실행했다고 보고하지 않는다.

문서와 실제 파일이 다르면 실제 파일을 우선 확인하고 차이를 보고한다.
