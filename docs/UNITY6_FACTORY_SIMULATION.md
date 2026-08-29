# Unity 6 가상공장 연동 진행 방법

## 목표 구조

Unity 6은 가상 공장 설비와 공정 타이밍을 시뮬레이션하고, Python FastAPI는 AI 분류 결과를 제공한다.

```text
Unity ProductGenerator
-> ConveyorBelt
-> PhotoelectricSensor
-> InferenceClient
-> FastAPI /api/predict
-> PLCController
-> DiverterActuator
-> Good 또는 Defect 배출
```

## 1단계: API MVP 실행

현재 API는 실제 PatchCore 모델 연결 전 단계의 Mock 추론 엔진이다.
Unity 연동과 PLC/액추에이터 흐름을 먼저 검증하기 위한 용도다.

```powershell
cd H:\UnityProject2026\vision-ai-defect-classification
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

확인 URL:

```text
http://127.0.0.1:8000/api/health
http://127.0.0.1:8000/docs
```

## 2단계: Unity 6 프로젝트 생성

Unity Hub에서 다음 경로에 3D Core 프로젝트를 만든다.

```text
H:\UnityProject2026\vision-ai-defect-classification\simulator\UnityFactorySim
```

이미 추가된 스크립트 위치:

```text
simulator/UnityFactorySim/Assets/Scripts
```

## 3단계: Unity 씬 구성

필수 오브젝트:

```text
FactoryRoot
Conveyor
ProductSpawnPoint
SensorPoint
InferenceClient
PLCController
DiverterActuator
GoodOutputLane
DefectOutputLane
```

구성 방법:

1. `ProductUnit`이 붙은 금속 너트 Prefab을 만든다.
2. `ProductGenerator.productPrefab`에 Prefab을 연결한다.
3. `SensorPoint`에 Trigger Collider를 추가하고 `PhotoelectricSensor`를 붙인다.
4. `PhotoelectricSensor.plcController`에 `PLCController`를 연결한다.
5. `PLCController.inferenceClient`와 `PLCController.diverterActuator`를 연결한다.
6. `InferenceClient.apiBaseUrl`은 `http://127.0.0.1:8000`으로 둔다.

## 4단계: 판정 흐름

현재 MVP에서는 Unity 제품마다 `defectTypeHint`를 가진다.

```text
good -> good 판정
bent -> defect / bent
color -> defect / color
flip -> defect / flip
scratch -> defect / scratch
```

센서 감지 후 API 응답이 `defect`이면 `DiverterActuator`가 제품을 왼쪽으로 밀어낸다.
`good`이면 제품은 직진한다.

## 5단계: 실제 모델로 교체

Mock 연동이 끝나면 다음 순서로 실제 추론을 붙인다.

1. PatchCore 학습 코드 구현
2. 모델 체크포인트 저장
3. 단일 이미지 추론 함수 구현
4. `MockInferenceEngine`을 실제 `PatchCoreInferenceEngine`으로 교체
5. `/api/predict`에서 이미지 업로드 또는 Unity RenderTexture 캡처 PNG를 처리
6. Heatmap 저장 후 `heatmap_url` 반환

## 6단계: RenderTexture 카메라 캡처 확장

초기에는 이미지 ID 기반 연동을 사용하고, 이후 Unity 카메라를 실제 가상 비전 카메라처럼 사용한다.

확장 방향:

```text
VisionCamera
-> Camera.targetTexture
-> Texture2D.ReadPixels
-> PNG Encode
-> multipart/form-data로 /api/predict 전송
```

이 단계부터 조명 변화, 카메라 각도, 제품 회전이 AI 입력에 영향을 주게 된다.

## 7단계: 검증 기준

Unity 시뮬레이션에서는 다음 값을 기록한다.

- 센서 감지부터 카메라 촬영까지 시간
- API 왕복 시간
- AI 추론 시간
- 판정부터 액추에이터 작동까지 시간
- 전체 처리 지연
- 처리량 PPM
- 양품 수
- 불량 수
- 결함 유형별 수량

시뮬레이션값은 실제 제조라인 실측값으로 표현하지 않는다.
