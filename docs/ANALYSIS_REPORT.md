# Vision AI Defect Inspector 고도화 분석 보고서

작성일: 2026-12-08

## 1. 보고서 목적

현재 배포된 대시보드, FastAPI 추론 서버, Unity WebGL 시뮬레이터의 동작 상태를 기준으로 운영 안정성, 데이터 신뢰성, 모델 검증성, 확장성을 분석하고 다음 개발 우선순위를 제안한다.

## 2. 현재 상태 요약

첨부 화면 기준으로 현재 시스템은 다음 흐름을 정상적으로 수행한다.

```text
Unity WebGL 제품 생성
  -> 스폰 수 기록
  -> 포토센서 감지
  -> FastAPI /api/predict 호출
  -> 검사 결과 저장
  -> React 대시보드 통계/차트 갱신
```

관찰된 현재 지표는 다음과 같다.

| 항목 | 화면 값 | 해석 |
|---|---:|---|
| 전체 스폰 | 31 | 생성된 제품 수 |
| 검사 완료 | 31 | `/api/predict` 성공 수 |
| 양품 | 7 | 서버 판정 기준 |
| 불량 | 24 | 서버 판정 기준 |
| 평균 추론시간 | 12.1 ms | 현재 추론 엔진의 평균 응답시간 |
| 처리량 | 9.6 PPM | 서버가 계산한 분당 검사 완료 수 |
| 미검출(FN) | 0 | 현재 표시 기준의 FN 수 |

현재는 Unity와 대시보드가 한 화면에 통합되어 있고, 검사 이력이 실시간으로 누적되는 시연 단계까지 도달했다.

## 3. 현재 아키텍처 평가

### 3.1 장점

1. Unity WebGL과 React 대시보드를 한 브라우저 화면에 통합했다.
2. `/api/predict`, `/api/history`, `/api/statistics`, `/api/reset`으로 기본적인 추론·조회·초기화 계약이 분리되어 있다.
3. 스폰 수와 검사 완료 수를 분리해 생산라인 상태를 표현하기 시작했다.
4. 모델 선택, 평균 추론시간, 처리량, 결함 유형 분포, 검사 이력, 히트맵을 한 화면에서 확인할 수 있다.
5. 초기 실행 시 검사 이력을 초기화해 이전 세션 데이터가 섞이는 문제를 줄였다.
6. WebGL을 정적 파일로 Vercel에 배포하고, 추론 API는 별도 서버로 분리해 배포 책임이 나뉘어 있다.

### 3.2 현재 단계의 한계

현재 시스템은 운영 시스템이라기보다 **시뮬레이션 기반 통합 검증 시스템**에 가깝다.

- 백엔드 이력은 메모리에만 저장된다.
- 서버가 재시작되면 이력과 스폰 카운터가 사라진다.
- 여러 서버 인스턴스가 실행되면 통계가 인스턴스별로 분리될 수 있다.
- Unity WebGL과 API 사이에 검사 세션, 제품 수명주기, 실패 원인에 대한 공통 ID 계약이 부족하다.
- 현재 모델 선택 결과가 실제 모델 추론인지 Mock 추론인지 명확히 구분되어야 한다.
- 브라우저 1초 폴링 방식은 시연에는 충분하지만 실시간 생산라인 이벤트 처리 방식으로는 한계가 있다.

## 4. 우선 확인해야 할 데이터 신뢰성 문제

### 4.1 성능 지표와 검사 이력의 불일치 가능성

첨부 화면에는 성능 게이지가 100.0%로 표시되지만, 검사 이력에는 판정과 실제 값이 다른 행이 존재하고, 정확도 추세 차트는 100%보다 낮은 값으로 보인다. 이 상태는 지표 계산 기준이 화면 영역마다 다를 가능성을 보여준다.

현재 프론트엔드 정규화 로직은 `ground_truth`가 없으면 실제 정답을 예측값으로 대체한다. 이 경우 정답이 없는 실시간 라인 데이터가 자동으로 모두 정답 처리되어 Accuracy, Precision, Recall, F1이 과대 표시될 수 있다.

따라서 다음 원칙으로 수정해야 한다.

- 실제 정답이 없는 운영 데이터는 Accuracy, Precision, Recall, F1을 `N/A`로 표시한다.
- 정답 라벨이 있는 평가 데이터만 성능 지표에 포함한다.
- 정답 라벨이 없는 데이터에는 `평가 불가` 또는 `라벨 없음`을 표시한다.
- 차트, 게이지, 검사 이력의 `actual`, `predicted`, `is_correct` 계산 기준을 하나로 통일한다.
- 서버 계산 지표와 프론트엔드 재계산 지표 중 하나를 기준으로 정하고, 양쪽 결과를 자동 검증한다.

### 4.2 스폰 수와 검사 완료 수

현재의 정의는 다음과 같이 유지하는 것이 맞다.

```text
전체 스폰       = 생성된 제품 수
검사 완료       = 추론 API가 성공한 제품 수
미검사/미완료   = 전체 스폰 - 검사 완료
```

단, 구버전 Unity WebGL은 스폰 보고 API를 호출하지 않기 때문에 검사 제품 ID의 순번을 이용한 보정값이 사용될 수 있다. 이 보정은 하한선 추정일 뿐 정확한 생산 수량 기록이 아니다.

정확한 운영 데이터로 사용하려면 모든 제품 생성 시 다음 이벤트를 반드시 서버에 전송해야 한다.

```json
{
  "event": "spawned",
  "product_id": "Product_Nut_0031",
  "session_id": "session-20261208-001",
  "timestamp": "2026-12-08T12:00:00Z"
}
```

## 5. 고도화 우선순위

### P0. 지표 신뢰성 확보

가장 먼저 처리해야 하는 단계다.

1. 검사 결과에 `has_ground_truth`를 명시한다.
2. 정답이 없는 데이터의 성능 게이지를 `N/A`로 표시한다.
3. 서버와 대시보드가 같은 데이터 집합으로 지표를 계산하도록 한다.
4. 검사 이력에 다음 열을 명확히 구분한다.
   - 실제값
   - 예측값
   - 일치 여부
   - 정답 라벨 유무
5. 동일한 샘플 데이터에 대해 서버 지표와 프론트엔드 지표가 일치하는 자동 테스트를 추가한다.

### P1. 검사 세션 및 데이터 영속화

현재 메모리 리스트 대신 PostgreSQL 또는 SQLite에서 시작해 운영 DB로 확장한다.

권장 테이블은 다음과 같다.

- `inspection_sessions`
- `products`
- `inspection_results`
- `line_events`
- `model_versions`

최소 검사 결과 필드:

```text
id
session_id
product_id
spawned_at
inspected_at
status
actual_label
predicted_label
confidence
anomaly_score
inference_ms
model_name
model_version
error_code
```

이렇게 하면 서버 재시작 후에도 이력이 유지되고, 날짜·세션·모델별 검색과 재현이 가능해진다.

### P2. 이벤트 기반 실시간 통신

1초 폴링은 다음 단계에서 WebSocket 또는 SSE로 교체한다.

권장 이벤트:

- `session.started`
- `product.spawned`
- `inspection.started`
- `inspection.completed`
- `inspection.failed`
- `product.sorted`
- `session.reset`

대시보드는 이벤트를 받아 화면을 갱신하고, 통계용 조회 API는 초기 로딩과 재접속 복구용으로 유지한다.

### P3. 실제 모델 연결 및 평가 체계

Mock 추론과 실제 PatchCore 추론을 명확히 분리한다.

```text
MockInferenceEngine
  - UI/통합 테스트용

PatchCoreEngine
  - 정상 train/good 데이터 기반 이상탐지

ClassificationEngine
  - 양품/불량 및 결함 유형 분류
```

모델별로 다음 정보를 저장해야 한다.

- 데이터 버전
- 학습·검증·테스트 분할 기준
- random seed
- 체크포인트 경로
- Accuracy, Precision, Recall, F1
- AUROC
- 평균, P95, P99 추론시간
- 모델 버전과 배포 시각

### P4. 생산라인 시뮬레이션 고도화

Unity 시뮬레이터에 다음 상태를 추가한다.

- 제품 상태: `spawned`, `detected`, `inspecting`, `accepted`, `rejected`, `failed`
- 센서 감지 실패 카운터
- API timeout 및 재시도 횟수
- 제품별 lifecycle ID
- 컨베이어 정체 및 처리량 저하 감지
- 스폰 수, 검사 수, 분류 완료 수의 독립 카운터

현재 `현재 제품 수`는 장면 내 오브젝트 수에 가깝기 때문에 검사 대기, 검사 완료, 배출 완료를 구분하는 상태 모델이 필요하다.

### P5. 배포·보안·관측성

1. API 주소와 허용 Origin을 환경변수로 관리한다.
2. 운영 API에 인증 토큰 또는 프로젝트 키를 추가한다.
3. CORS를 전체 허용에서 실제 Vercel 도메인 허용으로 좁힌다.
4. API 요청 ID를 모든 검사 요청에 부여한다.
5. Render 서버의 로그와 Vercel 배포 로그를 연결한다.
6. `/api/health`에 모델 버전, DB 연결 상태, 마지막 검사 시각을 포함한다.
7. 요청 timeout, 재시도, 중복 요청 방지 정책을 명시한다.

## 6. 권장 API 계약

### 검사 시작

```http
POST /api/inspections/start
```

### 검사 완료

```http
POST /api/inspections/complete
```

```json
{
  "session_id": "session-001",
  "product_id": "Product_Nut_0031",
  "prediction": "defect",
  "defect_type": "scratch",
  "actual_label": "color",
  "confidence": 0.699,
  "anomaly_score": 0.812,
  "inference_ms": 12.1,
  "model_name": "PatchCore",
  "model_version": "patchcore-2026-12-08"
}
```

### 세션 통계

```http
GET /api/sessions/{session_id}/statistics
```

응답에는 최소한 다음 값이 포함되어야 한다.

```json
{
  "spawned_count": 31,
  "inspection_completed_count": 31,
  "inspection_failed_count": 0,
  "in_flight_count": 0,
  "labeled_count": 31,
  "accuracy": 0.0,
  "throughput_ppm": 9.6,
  "latency_ms": {
    "mean": 12.1,
    "p95": 15.4,
    "p99": 18.2
  }
}
```

## 7. 성능 및 UX 개선

### 대시보드

- 현재 6개 이상의 상단 카드가 넓은 화면에서 가로로 확장되므로 모바일·노트북 해상도에서 카드 줄바꿈 기준을 점검한다.
- 실시간 결과 카드에 처리 상태와 마지막 갱신 시각을 표시한다.
- 서버 연결 실패, WebGL 로딩 실패, API timeout을 별도 상태로 표시한다.
- RESET은 세션 초기화와 브라우저 새로고침을 구분한다.
- 검사 이력에 페이지네이션 또는 기간 필터를 추가한다.

### WebGL

- 현재 빌드 산출물은 gzip 압축 후 JavaScript가 500KB를 초과한다. 동적 로딩, Unity WebGL 빌드 최적화, 사용하지 않는 에셋 제거를 검토한다.
- iframe 로딩 상태와 오류 메시지를 부모 대시보드에 전달한다.
- WebGL 화면 내부 로그는 운영 화면에서는 접거나 별도 디버그 패널로 분리한다.
- 화면 비율과 고해상도 캔버스에서 UI가 잘리지 않는지 1280x720, 1920x1080, 모바일 세로 화면을 모두 검증한다.

## 8. 검증 계획

### 기능 검증

- 스폰 10개 → 검사 완료 10개인지 확인
- API 실패 1개 → 검사 실패 1개로 표시되는지 확인
- 센서 미감지 1개 → 미검사 수에 남는지 확인
- RESET → 세션별 모든 카운터가 0으로 초기화되는지 확인
- 새로고침 및 서버 재시작 후 이전 세션과 현재 세션이 섞이지 않는지 확인

### 지표 검증

- 정답 라벨이 있는 10개 샘플로 혼동행렬 검증
- 정답 라벨이 없는 샘플에서 성능 지표가 `N/A`인지 확인
- 서버 통계와 대시보드 표시값을 동일 JSON으로 비교
- 평균, P95, P99 추론시간을 기록

### 배포 검증

- Render `/api/health` 확인
- Vercel 대시보드 경로와 `/unity/index.html` 확인
- WebGL 압축 파일의 Content-Encoding 확인
- Chrome DevTools Network/Console에서 CORS, 404, Brotli 오류 확인

## 9. 결론

현재 시스템은 Unity WebGL, 대시보드, 추론 API를 통합한 시연 가능한 수준에 도달했다. 다음 고도화의 핵심은 새 화면을 추가하는 것이 아니라 **데이터 의미를 고정하고 지표를 신뢰할 수 있게 만드는 것**이다.

권장 개발 순서는 다음과 같다.

```text
1. 정답 라벨 및 성능 지표 기준 통일
2. 검사 세션과 DB 영속화
3. 실패·재시도·중복 요청 처리
4. 실제 PatchCore 모델 연결 및 버전 관리
5. WebSocket/SSE 기반 실시간 이벤트
6. 운영 보안·로그·모니터링
```

이 순서를 지키면 현재 시뮬레이션 데모를 논문 검증용 시스템과 실제 생산라인 PoC로 단계적으로 확장할 수 있다.
