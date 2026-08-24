import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import DATASET_ROOT
from backend.app.dataset import format_validation_report, validate_dataset


def main() -> int:
    result = validate_dataset(DATASET_ROOT)
    print(format_validation_report(result))
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
