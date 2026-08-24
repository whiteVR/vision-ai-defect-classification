from pathlib import Path


# 프로젝트 루트를 기준으로 모든 경로를 계산해 실행 위치에 따른 오류를 줄인다.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "data" / "mvtec_ad" / "metal_nut"
