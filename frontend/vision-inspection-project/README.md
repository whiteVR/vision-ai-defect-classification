# 비전 AI 기반 불량품 자동 분류 시스템
## Vision AI-based Defect Classification System

### 프로젝트 개요
제조 라인의 컨베이어벨트 위를 지나는 금속 너트(Metal Nut) 제품을 비전 카메라로 촬영하고,
딥러닝 AI 모델이 양품/불량품을 실시간 판정하여 로봇 액추에이터가 자동 분류하는 가상 시뮬레이션 시스템.

### 시스템 구성
```
[제품 투입] → [컨베이어 이송] → [비전 촬영] → [AI 판정] → [로봇 분류] → [양품/불량 분리]
```

### 프로젝트 구조
```
vision-inspection-project/
├── README.md
├── requirements.txt
├── configs/
│   └── system_config.yaml       # 전체 시스템 설정
├── docs/
│   ├── 01_project_plan.md       # 1단계: 기획 및 요구분석
│   ├── 02_data_pipeline.md      # 2단계: 데이터 파이프라인
│   ├── 03_model_development.md  # 3단계: AI 모델 개발
│   ├── 04_system_integration.md # 4단계: 시스템 통합
│   └── 05_evaluation.md         # 5단계: 검증 및 최적화
├── src/
│   ├── data/
│   │   ├── dataset_loader.py    # 데이터셋 로딩 및 전처리
│   │   ├── augmentation.py      # 데이터 증강
│   │   └── synthetic_gen.py     # 합성 불량 이미지 생성
│   ├── models/
│   │   ├── classifier.py        # CNN 이진 분류 모델
│   │   ├── detector.py          # YOLO 기반 결함 탐지
│   │   ├── anomaly.py           # 이상탐지 모델
│   │   ├── train.py             # 학습 파이프라인
│   │   └── evaluate.py          # 평가 및 시각화
│   ├── simulation/
│   │   ├── conveyor.py          # 가상 컨베이어 시뮬레이션
│   │   ├── camera.py            # 가상 비전 카메라
│   │   ├── robot.py             # 가상 로봇 액추에이터
│   │   ├── plc_controller.py    # 가상 PLC 제어기
│   │   └── factory_sim.py       # 통합 공장 시뮬레이션
│   ├── dashboard/
│   │   └── app.py               # 웹 대시보드 (React)
│   └── utils/
│       ├── logger.py            # 로깅 유틸리티
│       ├── metrics.py           # 성능 지표 계산
│       └── visualization.py     # 시각화 유틸리티
├── outputs/                     # 실험 결과, 모델 체크포인트
└── notebooks/                   # 분석용 노트북
```

### 기술 스택
- **AI/ML**: Python 3.10+, PyTorch, torchvision, Ultralytics YOLOv8
- **이상탐지**: Anomalib (PatchCore, FastFlow)
- **비전**: OpenCV, Pillow, albumentations
- **시뮬레이션**: Python 가상 환경 (OOP 기반 디지털 트윈)
- **대시보드**: React + Recharts (웹 기반 모니터링)
- **MLOps**: MLflow, YAML 기반 설정 관리
- **데이터셋**: MVTec AD - Metal Nut 카테고리

### 검사 대상 제품
**MVTec AD - Metal Nut**
- 양품(Good): 정상 금속 너트
- 불량 유형:
  - Bent (휘어짐)
  - Color (색상 이상)
  - Flip (뒤집힘)
  - Scratch (스크래치)

### 실행 방법
```bash
# 1. 환경 설정
pip install -r requirements.txt

# 2. 데이터셋 준비
python src/data/dataset_loader.py --download

# 3. 모델 학습
python src/models/train.py --config configs/system_config.yaml

# 4. 시뮬레이션 실행
python src/simulation/factory_sim.py

# 5. 대시보드 실행
# React 앱 실행 (별도 안내)
```
