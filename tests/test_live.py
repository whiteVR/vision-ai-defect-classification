"""Run with python -m unittest discover -s tests after training."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class LiveTest(unittest.TestCase):
    @unittest.skipUnless(Path("artifacts/live/comparison.json").exists(), "train local models first")
    def test_local_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-m", "tests.test_live"], check=True,
                           env=dict(os.environ, VISION_REAL_AI="1", VISION_DB_PATH=str(Path(tmp)/"test.db")))


if __name__ == "__main__":
    from fastapi.testclient import TestClient
    from backend.app import main

    main._save_active_model = lambda model: None
    client = TestClient(main.app)
    default = client.get("/api/models").json()["active"]
    for mode in (*main.live_modes, default):
        assert client.post("/api/model", json={"model": mode}).json()["model"] == mode
        assert client.get("/api/history").json() == []
        payload = {"image_id": "Product_Nut_0001", "ground_truth": "scratch"}
        client.post("/api/spawn", json=payload).raise_for_status()
        row = client.post("/api/predict", json=payload).raise_for_status().json()
        assert client.get("/api/statistics").json()["total_count"] == 1
        if mode in main.live_modes:
            assert row["ground_truth"] == "scratch"
            for view in range(3):
                assert client.get(row["heatmap_url"], params={"view":view}).content.startswith(b"\x89PNG")
        assert mode in client.get("/api/export.csv").text
        assert client.get("/api/export.pdf").content.startswith(b"%PDF")
        print(mode, "OK", flush=True)
