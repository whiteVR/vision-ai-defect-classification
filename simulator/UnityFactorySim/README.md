# Unity 6 Factory Simulation MVP

이 폴더는 Unity 6 프로젝트에 붙여 넣을 수 있는 가상 공장 시뮬레이션 스크립트 초안이다.

권장 Unity 프로젝트 위치:

```text
H:\UnityProject2026\vision-ai-defect-classification\simulator\UnityFactorySim
```

Unity Hub에서 위 경로에 `3D Core` 템플릿 프로젝트를 만든 뒤, `Assets/Scripts`의 C# 파일을 유지한다.

## 실행 순서

1. 백엔드 API 실행

```powershell
cd H:\UnityProject2026\vision-ai-defect-classification
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

2. Unity 씬 구성

- `ProductGenerator`, `PhotoelectricSensor`, `ConveyorBelt`, `InferenceClient`, `PLCController`, `DiverterActuator`를 빈 GameObject에 추가한다.
- 제품 Prefab에는 `ProductUnit`을 추가한다.
- `ProductGenerator.productPrefab`에 제품 Prefab을 연결한다.
- `PhotoelectricSensor`는 촬영 위치에 배치한다.
- `PLCController`에는 `InferenceClient`와 `DiverterActuator`를 연결한다.

3. 동작 확인

- 제품이 컨베이어를 따라 이동한다.
- 센서 위치에 도착하면 `/api/predict`를 호출한다.
- `defect` 판정이면 다이버터가 불량 배출 방향으로 밀어낸다.
- `good` 판정이면 직진시킨다.

## 현재 범위

- 실제 PatchCore 추론 전 단계의 API 연동 MVP이다.
- Unity 카메라 RenderTexture 캡처는 다음 단계에서 추가한다.
- 현재는 제품의 `defectTypeHint` 값을 API에 보내 Mock 판정을 받는다.
