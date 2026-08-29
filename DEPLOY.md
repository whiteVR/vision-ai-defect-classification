# 배포 가이드 — 백엔드(Render) + 대시보드(Vercel) + Unity 클라이언트

로컬 `127.0.0.1` 통신을 인터넷으로 바꿔, Vercel의 React 대시보드와
로컬에서 실행하는 Unity Windows 빌드가 같은 클라우드 API에 접속하게 한다.

```
[Unity exe (로컬 PC)] ──POST /api/predict──┐
                                           ├──▶ [Render: FastAPI Mock API]
[Vercel: React 대시보드] ─1초 폴링 GET──────┘
```

- 배포되는 API는 **Mock 추론 엔진**뿐이다(`backend/app/mock_inference.py`).
  torch·numpy·opencv를 쓰지 않으므로 의존성은 `fastapi` + `uvicorn`뿐,
  `data/`·`artifacts/`·`Models/` 는 배포에 불필요하다.
- `history` 는 인메모리(모듈 전역). **워커 1개 고정**, 수평 확장 금지.

---

## 0. 배포용으로 추가된 파일

| 파일 | 역할 |
| --- | --- |
| `render.yaml` | Render Blueprint(서비스 정의). 워커 1개, 헬스체크 `/api/health` |
| `backend/requirements.txt` | 배포 전용 의존성(`fastapi[standard]`, `uvicorn[standard]`) |
| `backend/app/main.py` (수정) | CORS를 `ALLOWED_ORIGINS` 환경변수로 제어, `GET /` 추가 |
| `dashboard/vercel.json` | Vite 프리셋 + SPA rewrite |
| `dashboard/.env.example` | `VITE_API_BASE` 설명 |

루트 `requirements.txt`(torch 포함, 학습용)는 그대로 두었다.

---

## 1. GitHub 저장소 생성 및 푸시

Render·Vercel 모두 GitHub 연동으로 자동 배포한다. 저장소 루트는
`vision-ai-defect-classification/` 다. (Unity 프로젝트 `VisionAIDefect/` 는 포함하지 않는다.)

```powershell
cd H:\UnityProject2026\vision-ai-defect-classification

git init
git branch -M main
git add .
git commit -m "클라우드 배포 설정 추가 (Render + Vercel)"

# GitHub에서 빈 저장소 생성 후 (예: vision-ai-defect-classification)
git remote add origin https://github.com/<계정>/<저장소>.git
git push -u origin main
```

`.gitignore` 는 이미 `.venv/`, `data/`, `*.pt`, `node_modules/`, `dist/`, `.env`,
`.env.*`(단 `.env.example` 제외)를 무시하므로 대용량·비밀값은 올라가지 않는다.
`git status` 로 `data/` 나 `.venv/` 가 스테이징되지 않았는지 확인한다.

---

## 2. Render — 백엔드 배포

1. https://dashboard.render.com → **New → Blueprint**
2. 1번에서 만든 GitHub 저장소 선택 → Render가 `render.yaml` 을 자동 인식
3. **Apply** → 서비스 이름 `vision-ai-defect-api` 로 생성, 빌드·배포 진행
   (프리티어라 첫 빌드에 수 분 소요)
4. 배포 완료 후 발급된 URL 확인:
   `https://vision-ai-defect-api.onrender.com` (이름이 겹치면 접미사가 붙는다)

### 확인

```powershell
curl https://<서비스>.onrender.com/api/health
# → {"status":"ok","model_loaded":true,"model_name":"...","device":"mock"}

curl -X POST https://<서비스>.onrender.com/api/predict `
  -H "content-type: application/json" `
  -d '{\"image_id\":\"t\",\"defect_type_hint\":\"scratch\"}'
# → 판정 JSON (prediction, defect_type, confidence, inference_ms ...)
```

> **프리티어 콜드스타트:** 15분간 요청이 없으면 서비스가 슬립한다.
> 다음 요청은 ~50초 걸리고, 그 시점에 `history` 와 활성 모델이 초기화된다.
> 대시보드를 열어두면 1초 폴링이 슬립을 막는다.
> 상시 가동이 필요하면 Render에서 플랜을 **Starter($7/월)** 로 올리면 된다.

---

## 3. Vercel — 대시보드 배포

1. https://vercel.com/new → 같은 GitHub 저장소 **Import**
2. **Root Directory** 를 `dashboard` 로 지정 (중요)
3. Framework Preset 은 **Vite** 자동 감지 (`vercel.json` 에도 명시됨)
4. **Environment Variables** 추가:
   | Name | Value |
   | --- | --- |
   | `VITE_API_BASE` | `https://<Render 서비스>.onrender.com` |
5. **Deploy**

### 확인

- 발급된 `https://<앱>.vercel.app` 접속
- 브라우저 DevTools → Network 에 `/api/history?limit=...` 와 `/api/statistics` 요청이
  1초 간격으로 뜨고 200 응답
- 대시보드의 연결 상태 표시가 정상(연결됨)
- (Render가 슬립 상태였다면 첫 로드에 ~50초 후 데이터가 뜬다)

---

## 4. CORS 좁히기 (선택, 권장)

기본값은 모든 출처 허용(`*`)이다. 대시보드 도메인이 확정되면 좁힌다.

1. Render → `vision-ai-defect-api` → **Environment** →
   `ALLOWED_ORIGINS` = `https://<앱>.vercel.app`
   (여러 개면 콤마로: `https://a.vercel.app,https://b.vercel.app`)
2. Save → 자동 재배포
3. 대시보드에서 폴링이 계속 200인지 재확인

Unity 클라이언트는 브라우저가 아니므로 CORS 영향을 받지 않는다.

---

## 5. Unity Windows 빌드 연결

현재 빌드(`H:\UnityProject2026\VisionAIDefect\WindowsBuild\VisionAIDefect.exe`)는
`InferenceClient.apiBaseUrl` 기본값 `http://127.0.0.1:8000` 이 씬에 구워져 있어
클라우드에 붙지 못한다. Unity 에디터에서:

1. 검사 씬 열기 → Hierarchy 에서 `InferenceClient` 컴포넌트 선택
2. Inspector 값 변경:
   - `Api Base Url` → `https://<Render 서비스>.onrender.com`
   - `Timeout Seconds` → `5` 에서 **`60`** (프리티어 콜드스타트 대비)
3. **File → Build Settings → Build** 로 Windows 재빌드
   (기존 `WindowsBuild\` 폴더에 덮어써도 된다)

> 주소를 재빌드 없이 바꾸고 싶으면, `ServerConfig.cs`(신규)를 만들어 exe 옆
> `server.json` 이나 실행 인자 `--server=`를 읽게 하는 방법이 있다. 별도 요청 시 진행.

---

## 6. 엔드투엔드 검증

1. 로컬(서버 불필요): `python backend/scripts/smoke_test_api.py`
   → health / predict / statistics / history 전부 200
2. `VisionAIDefect.exe` 실행 → Unity 콘솔에
   `추론 서버 연결 확인: https://<서비스>.onrender.com`
3. 라인에서 제품이 검사될 때마다 **1~2초 내** Vercel 대시보드 수치가 갱신
4. exe 종료 후 `%USERPROFILE%\AppData\LocalLow\<회사명>\VisionAIDefect\inspection_result.csv`
   에서 `source=server`, `round_trip_ms` 값이 기록되었는지 확인

---

## 한계 (논문에 정직하게 기술)

- **프리티어 슬립:** 인메모리 `history` 와 활성 모델이 콜드스타트 시 초기화된다.
  연속 측정 구간에서는 대시보드를 계속 열어두거나 Starter 플랜을 쓴다.
- **인터넷 왕복 지연:** 제품당 약 50–300ms 가 로컬 대비 추가된다.
  CSV `round_trip_ms` 로 실측 보고한다.
- **`queue_wait_ms` 단조 증가:** 라인 속도가 (인터넷 포함) 추론 처리량을 초과했다는
  뜻이다. 버그가 아니라 시스템 최대 PPM의 실측 근거다(기존 검증 기준 3).
- **워커 1개 고정:** `history` 가 전역이므로 인스턴스/워커를 늘리면 통계가 깨진다.
