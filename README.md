# Vision AI Defect Inspector

**Unity 6 가상 생산라인에서 금속 너트의 생성, 검사, 분기와 결과 집계를 한 화면에서 확인하는 비전 검사 PoC입니다.** React 대시보드 왼쪽에서는 검사 지표와 이력을, 오른쪽에서는 Unity WebGL 생산라인을 확인합니다.

> 기본 서버는 모의 검사입니다. 로컬 Real AI는 Unity 제품 유형에 맞는 MVTec 평가 사진을 순환 선택해 실제 추론합니다. Unity 카메라 촬영 및 실물 설비 제어는 포함하지 않습니다.

## 로컬 Real AI 실행

저장소 루트에서 학습 의존성과 backend/requirements.txt, tzdata를 같은 Python 환경에 설치하고 활성화합니다. 최초 실행 시 사전학습 가중치가 필요합니다.

```powershell
python train_patchcore.py --data data/mvtec_ad/metal_nut --out artifacts/live --seed 42
python -m backend.app.live
python -m unittest discover -s tests
$env:VISION_REAL_AI = "1"
$env:VISION_DB_PATH = "artifacts/live/demo.db"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

학습 후 재시작은 환경 변수와 uvicorn만 필요합니다. 별도 터미널에서 아래 대시보드 실행 절차를 따르고 모델 메뉴에서 Real AI를 선택합니다. 로컬 Vite의 기본 API 주소에서만 Unity의 Render 검사 요청을 로컬로 전환합니다.

- PatchCore: 정상 198장 학습, 나머지 정상 22장의 점수 95백분위로 임계값 결정. 공식 테스트 115장 평가.
- 지도학습 실험: 공식 테스트 115장을 별도로 층화 분할(80/35, seed 42). 고정 WideResNet 특징에 로지스틱 회귀를 학습합니다. PatchCore 학습에는 사용하지 않습니다.
- Cascade는 PatchCore로 양불을 결정한 뒤 불량 유형을 선택합니다. Linear는 5종 중 최고 확률을 선택합니다. 신뢰도는 선택한 유형의 선형 분류 확률이며 이상 점수는 두 모드 모두 PatchCore 기준입니다.
- artifacts/live/results.json과 comparison.json은 서로 다른 평가 집합입니다. 반복 재생한 세션의 통계는 독립 평가가 아닙니다. 이미지별 히트맵은 실제 패치 거리, 기존 5×5 집계는 모의 분포입니다.

[빠른 시작](#빠른-시작) · [시스템 구성도](#시스템-구성도) · [배포](#배포) · [프로젝트 기준](docs/PROJECT_CONTEXT.md) · [배포 가이드](DEPLOY.md)

## 목적과 목표

실제 설비를 연결하기 전에 제품별 검사 흐름과 통계가 일치하는지 검증하고, MVTec AD Metal Nut 데이터로 학습한 모델을 비교할 수 있는 기반을 마련합니다.

| 목표 | 확인 방법 |
|---|---|
| 제품 추적 | 동일한 제품 ID로 스폰, 판정, 분기 로그와 검사 이력 대조 |
| 불량 선별 | 양품과 휘어짐·색상이상·뒤집힘·스크래치의 판정 및 실제 라벨 비교 |
| 운영 모니터링 | 검사 완료, 미완료, 미검출, 분당 처리량과 추이 확인 |
| 결과 공유 | 현재 세션의 검사 내역을 CSV로, 차트와 Unity 화면을 A4 PDF로 내보내기 |
| 실제 AI 적용 준비 | 오프라인 학습과 평가를 시뮬레이션에서 분리하고 실측 지표로 검증 |

## 시스템 구성도

```mermaid
flowchart LR
  subgraph Browser["브라우저 · Vercel"]
    UI["React 대시보드"]
    U["Unity WebGL"]
    UI -->|iframe| U
    U -->|현재 화면| UI
  end
  subgraph Server["FastAPI · Render"]
    API["검사 및 통계 API"]
    M["모의 추론 엔진"]
    DB[("SQLite")]
    R["CSV / PDF 생성"]
    API <--> M
    API <--> DB
    API --> R
  end
  U -->|spawn / predict| API
  API -->|판정 결과| U
  UI <-->|통계 · 이력 · 모델 설정| API
  R -->|다운로드| UI
  D["MVTec AD Metal Nut"] --> T["오프라인 학습 및 평가"]
  T -. 향후 연결 .-> API
```

## 빠른 시작

저장소 루트에서 PowerShell 터미널 두 개를 사용합니다. Python 3.12와 Node.js 22.12 이상을 권장합니다. 모의 API 실행에는 GPU나 학습 데이터가 필요하지 않습니다.

```powershell
git clone https://github.com/whiteVR/vision-ai-defect-classification.git
cd vision-ai-defect-classification
```

### 1. 백엔드 실행

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt tzdata
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

[상태 확인](http://127.0.0.1:8000/api/health)에서 JSON 응답을 확인합니다. [Swagger UI](http://127.0.0.1:8000/docs)에서는 요청 형식을 확인하고 API를 직접 호출할 수 있습니다. Windows에서 PDF의 서울 시간대 처리를 위해 tzdata를 함께 설치합니다.

### 2. 대시보드 실행

두 번째 터미널에서 저장소 루트를 기준으로 실행합니다.

```powershell
cd dashboard
npm run
npm ci
$env:VITE_API_BASE = "http://127.0.0.1:8000"
npm run dev
```

[대시보드](http://localhost:5173/)를 엽니다. 포트가 사용 중이면 Vite가 출력한 주소를 사용하세요. WebGL만 열려면 같은 주소 뒤에 `/unity/index.html`을 붙입니다.

> **세션 주의:** 대시보드 초기 진입, RESET, 모델 변경 시 새 검사 세션이 시작됩니다. 서버의 활성 세션을 공유하므로 다른 탭에서 새로고침하기 전에 필요한 결과를 내보내세요.

### 3. Unity 없이 연동 확인

대시보드가 열린 뒤 별도 PowerShell에서 아래 모의 제품 한 건을 전송합니다. WebGL도 같은 API에 연결되어 있으면 다른 제품이 함께 집계됩니다.

```powershell
$api = "http://127.0.0.1:8000/api"
$product = @{ image_id = "demo-001" }
Invoke-RestMethod "$api/spawn" -Method Post -ContentType "application/json" -Body ($product | ConvertTo-Json)
$product.ground_truth = "scratch"
Invoke-RestMethod "$api/predict" -Method Post -ContentType "application/json" -Body ($product | ConvertTo-Json)
Invoke-RestMethod "$api/statistics"
Invoke-RestMethod "$api/history"
```

검사 이력에 `demo-001`이 나타나는지 확인합니다. 정답은 스크래치지만 모의 판정은 다를 수 있습니다.

## 구현 방법

1. [ProductGenerator](simulator/UnityFactorySim/Assets/Scripts/ProductGenerator.cs)가 제품을 생성하고 제품 ID를 `/api/spawn`에 등록합니다.
2. 검사 위치에서 [InferenceClient](simulator/UnityFactorySim/Assets/Scripts/InferenceClient.cs)가 `/api/predict`로 검사 요청을 보냅니다. 시뮬레이션에서는 실제 유형을 평가용 정답으로 제공할 수 있습니다.
3. [FastAPI](backend/app/main.py)가 판정, 신뢰도, 이상 점수와 추론시간을 반환하고 [SQLite 저장소](backend/app/store.py)에 세션별 검사 및 이벤트를 기록합니다.
4. Unity의 PLCController와 DiverterActuator가 가상 분기를 담당합니다. 실제 PLC 제어나 카메라 연결과는 별개입니다.
5. [React 데이터 훅](dashboard/src/useInspectionData.js)이 API를 조회하고 [대시보드](dashboard/src/vision_ai_dashboard.jsx)가 Recharts로 결과를 표시합니다.
6. PDF 다운로드 시 WebGL 프레임을 요청하여 [보고서 생성기](backend/app/report.py)에 전달합니다. 캡처가 없으면 현재 화면이 생략될 수 있습니다.

### 지표 읽는 법

- **전체 스폰과 검사 완료:** 생성 직후 이동 중인 제품이 있어 일시적으로 다를 수 있습니다. 라인이 비워진 후에도 차이가 남으면 제품 ID별 이벤트를 확인하세요.
- **불량률:** 완료된 검사 중 불량으로 판정한 비율입니다. 모델의 오답률과 다릅니다.
- **미검출(FN):** 실제 불량을 양품으로 판정한 건수입니다. 불량 유형만 잘못 맞힌 경우에는 이진 검출 성공과 유형 분류 실패가 동시에 가능합니다.
- **처리량과 추론시간:** PPM은 분당 처리 수, ms는 건당 추론시간입니다. 이동과 통신을 포함하는 전체 처리시간과 구분합니다.
- **결함 위치 히트맵:** 현재 보고서의 5×5 분포는 모의 시각화입니다. 실제 픽셀 단위 결함 위치를 나타내지 않습니다.

## 설정 방법

| 설정 | 위치 | 용도 |
|---|---|---|
| `VITE_API_BASE` | dashboard/.env.local 또는 Vercel | API 기본 주소. 끝에 /api를 붙이지 않습니다. 변경 후 Vite 재시작 또는 재빌드 |
| `ALLOWED_ORIGINS` | FastAPI 환경 변수 | 허용할 대시보드 출처. 운영에서는 실제 HTTPS 출처로 제한 |
| `ACTIVE_MODEL` | FastAPI 환경 변수 | 초기 모델 키. 저장된 .active_model 설정이 우선 |
| `VISION_DB_PATH` | FastAPI 환경 변수 | 기본값 backend/app/.data/vision.db. 쓰기 가능한 경로 사용 |
| `INSPECTOR_REPORT_FONT`, `INSPECTOR_REPORT_FONT_BOLD` | FastAPI 환경 변수 | 한글 일반체와 굵은 글꼴 파일 경로. 미지정 시 시스템 또는 번들 글꼴 사용 |
| `apiBaseUrl` | Unity Inspector | ProductGenerator와 InferenceClient 모두 동일 API 주소 지정 |

### Unity WebGL 설정

저장소의 [Unity 스크립트](simulator/UnityFactorySim/Assets/Scripts/)와 [웹 배포본](dashboard/public/unity/)은 별개입니다. React 환경 변수를 바꿔도 이미 빌드된 Unity의 API 주소는 바뀌지 않습니다.

1. Unity 6 원본 프로젝트에서 두 컴포넌트의 API 주소를 확인합니다. 배포용은 HTTPS 주소를 사용합니다.
2. Web 빌드의 기준 해상도를 1920×1080으로 설정하고 UI는 16:9 화면에서 상단 버튼까지 보이는지 확인합니다.
3. 새 빌드를 별도 폴더에 생성하고 Build와 TemplateData를 반영합니다. 기존 index.html의 반응형 크기 조정과 화면 캡처 코드를 보존하고 로더 파일명을 새 빌드와 맞춥니다.
4. 브라우저 개발자 도구에서 spawn과 predict 요청이 대시보드와 같은 서버로 전송되는지 확인합니다.

PDF 서식이나 서버 코드만 수정할 때는 Unity를 재빌드하지 않습니다.

## API 목록

| 메서드 | 경로 | 기능 |
|---|---|---|
| GET | `/api/health` | 서버 상태와 모델 정보 |
| POST | `/api/spawn`, `/api/predict` | 제품 등록, 모의 검사 |
| GET | `/api/statistics`, `/api/statistics/detailed` | 요약 및 상세 통계 |
| GET | `/api/session`, `/api/events`, `/api/history` | 현재 세션, 이벤트, 검사 이력 |
| GET | `/api/models` | 선택 가능한 모델 조회 |
| POST | `/api/model`, `/api/reset` | 모델 변경, 세션 초기화 |
| GET | `/api/export.csv` | 검사 내역 다운로드 |
| GET / POST | `/api/export.pdf` | A4 보고서 생성. POST에서 Unity 화면 전달 가능 |

CSV는 검사 데이터 내보내기이며 SQLite 전체 백업이 아닙니다. PDF 파일명은 서울 시간 기준 `Inspector Report-YYYY-MM-DD-HHh-MMm-SSs.pdf`입니다.

## 데이터와 모델 학습

원본 데이터는 별도로 준비합니다. 공식 Metal Nut 기준 335장과 프로젝트 문서의 작업 데이터 351장은 구분합니다. 실제 사용 수량은 학습 전에 원본과 증강본을 분리해 확인하세요.

```text
data/mvtec_ad/metal_nut/
├── train/good/
├── test/{good,bent,color,flip,scratch}/
└── ground_truth/{bent,color,flip,scratch}/
```

학습용 의존성은 서버용과 분리합니다. 아래는 저장소 루트에서 실행하는 PatchCore 기준 실험입니다.

```powershell
python -m venv .venv-train
.\.venv-train\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-train\Scripts\python.exe train_patchcore.py --data data/mvtec_ad/metal_nut --out artifacts/patchcore --seed 42
.\.venv-train\Scripts\python.exe train_defect_classifier.py --help
```

- [PatchCore](train_patchcore.py)는 train/good만 학습에 사용합니다. test 이미지는 PatchCore 학습에 넣지 않습니다.
- [지도 분류 실험](train_defect_classifier.py)은 별도 평가 프로토콜로 관리합니다. 원본 단위로 분할한 뒤 훈련 세트만 증강합니다.
- 실험마다 분할 기준, seed, 체크포인트, 실행 환경, Accuracy, Precision, Recall, F1, 혼동행렬, AUROC, 평균·P95·P99 지연시간을 기록합니다.
- 학습 산출물은 API에 자동 연결되지 않습니다. 실라인 적용 전 이미지 입력, 전처리, 가중치 로딩, 임계값 검증과 설비 연동 시험이 필요합니다.

## 배포

| 항목 | Render 백엔드 | Vercel 대시보드 |
|---|---|---|
| 프로젝트 루트 | 저장소 루트 | dashboard |
| 설치 및 빌드 | `pip install -r backend/requirements.txt` | `npm run build` |
| 실행 또는 출력 | `uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT --workers 1` | dist |
| 설정 파일 | [render.yaml](render.yaml) | [vercel.json](dashboard/vercel.json) |

1. Render에 API를 배포하고 `/api/health` 응답을 확인합니다. 메모리 상태를 공유하지 않으므로 단일 워커와 단일 인스턴스를 사용합니다.
2. Vercel에 VITE_API_BASE를 지정하고 배포합니다. Render의 ALLOWED_ORIGINS에 대시보드 출처를 등록합니다.
3. 자동 배포를 사용한다면 두 서비스의 연결 브랜치와 배포 커밋을 각각 확인합니다. PDF 변경은 백엔드 배포가 완료돼야 반영됩니다.
4. 운영 데이터가 필요하면 영속 스토리지와 백업을 구성합니다. 임시 파일시스템에서는 재배포 시 SQLite 파일이 사라질 수 있습니다. 외부 공개 전 초기화·모델 변경·내보내기 API에 인증과 권한 관리를 적용하세요.

## 검증 및 문제 해결

```powershell
# 저장소 루트
python -m compileall -q backend/app
cd dashboard
npm run lint
npm run build
```

| 증상 | 확인할 내용 |
|---|---|
| WebGL 대신 대시보드 표시 | 최신 배포의 /unity/index.html과 정적 파일 경로, SPA 재작성 규칙 확인 |
| Brotli 오류 또는 Unexpected token | .br 응답의 Content-Encoding: br 및 JS·WASM MIME 확인. 로컬 서버도 같은 헤더 필요 |
| 화면 잘림 또는 PDF 캡처 누락 | Unity index.html 덮어쓰기 여부와 캔버스 크기, 캡처 메시지 처리 확인 |
| 검사 완료만 증가 | ProductGenerator의 /api/spawn 요청과 API 주소 확인 |
| 통계가 갑자기 초기화됨 | 다른 탭의 초기 진입, RESET 또는 모델 변경 확인 |
| 한글이 가늘거나 깨짐 | 백엔드 배포 버전, 일반체·볼드체 파일 및 PDF 임베딩 확인 |
