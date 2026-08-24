import sys
from pathlib import Path

from fastapi.testclient import TestClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.main import app


def main() -> int:
    client = TestClient(app)

    health = client.get("/api/health")
    health.raise_for_status()

    prediction = client.post(
        "/api/predict",
        json={
            "image_id": "unity_metal_nut_0001_scratch",
            "defect_type_hint": "scratch",
        },
    )
    prediction.raise_for_status()

    statistics = client.get("/api/statistics")
    statistics.raise_for_status()

    history = client.get("/api/history")
    history.raise_for_status()

    print("health:", health.json())
    print("prediction:", prediction.json())
    print("statistics:", statistics.json())
    print("history_count:", len(history.json()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

