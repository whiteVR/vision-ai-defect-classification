import sys
from pathlib import Path


# 스크립트를 어느 위치에서 실행해도 backend 패키지를 import할 수 있게 한다.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import DATASET_ROOT
from backend.app.patchcore_dataset import (
    build_patchcore_dataset_index,
    format_patchcore_index_report,
)


def main() -> int:
    # PatchCore 학습/평가에 사용할 파일 목록과 마스크 연결 상태를 점검한다.
    index = build_patchcore_dataset_index(DATASET_ROOT)
    print(format_patchcore_index_report(index))
    return 0 if index.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
