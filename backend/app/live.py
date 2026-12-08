"""Local MVTec inference. Run python -m backend.app.live after PatchCore training."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split

from train_patchcore import MVTecDataset, PatchFeatureExtractor
from .schemas import PredictResponse

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/live"
DATA = ROOT / "data/mvtec_ad/metal_nut/test"
MODES = ("Real AI · PatchCore Cascade", "Real AI · WideResNet Linear")


class Inspector:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        state = torch.load(OUT / "memory_bank.pt", map_location=self.device, weights_only=True)
        self.bank = state["memory_bank"]
        self.threshold = state["threshold"]
        self.transform = MVTecDataset([], state["input_size"]).transform
        self.net = PatchFeatureExtractor(pretrained=True).to(self.device).eval()
        self.paths = sorted(DATA.glob("*/*.png"))
        self.labels = np.array([p.parent.name for p in self.paths])
        self.train, self.test = train_test_split(
            np.arange(len(self.paths)), test_size=0.3, stratify=self.labels, random_state=42)
        self.head = LogisticRegression(max_iter=2000, class_weight="balanced")
        self.cursor = {}

    @torch.inference_mode()
    def features(self, i):
        image = Image.open(self.paths[i]).convert("RGB")
        patches = self.net(self.transform(image)[None].to(self.device))[0]
        vector = torch.cat([patches.mean(0), patches.amax(0)]).cpu().numpy()
        return vector, patches, image

    def fit(self):
        self.head.fit([self.features(i)[0] for i in self.train], self.labels[self.train])
        np.savez(OUT / "linear.npz", weights=self.head.coef_, bias=self.head.intercept_,
                 classes=self.head.classes_, paths=[str(p.relative_to(DATA)) for p in self.paths])

    def load(self):
        with np.load(OUT / "linear.npz") as f:
            if f["paths"].tolist() != [str(p.relative_to(DATA)) for p in self.paths]:
                raise ValueError("Dataset changed; retrain linear head")
            self.head.coef_, self.head.intercept_, self.head.classes_ = f["weights"], f["bias"], f["classes"]
        return self

    @torch.inference_mode()
    def infer(self, i, mode):
        start = time.perf_counter()
        vector, patches, image = self.features(i)
        distances = torch.cdist(patches, self.bank).amin(1).cpu().numpy()
        score = float(distances.max())
        probs = self.head.predict_proba(vector[None])[0]
        classes = self.head.classes_
        good = list(classes).index("good")
        if mode == MODES[0]:
            selected = good if score < self.threshold else np.argmax(np.where(classes == "good", -1, probs))
            ranking = score
        else:
            selected = probs.argmax()
            ranking = 1 - probs[good]
        ms = (time.perf_counter() - start) * 1000
        return str(classes[selected]), float(probs[selected]), ranking, ms, score, distances, image

    def predict(self, payload, label, mode):
        candidates = [i for i in self.test if self.labels[i] == label] or list(self.test)
        n = self.cursor.get(label, 0)
        i = int(candidates[n % len(candidates)])
        self.cursor[label] = n + 1
        name, prob, _, ms, score, _, _ = self.infer(i, mode)
        return PredictResponse(image_id=payload.image_id, ground_truth=str(self.labels[i]),
            prediction="good" if name == "good" else "defect", defect_type=name,
            confidence=prob, anomaly_score=score, threshold=self.threshold, inference_ms=ms,
            heatmap_url=f"/api/live/image/{i}", timestamp=datetime.now(timezone.utc).isoformat())

    def images(self, i):
        _, _, _, _, _, distances, image = self.infer(i, MODES[0])
        side = int(len(distances)**0.5)
        intensity = np.clip(distances.reshape(side, side) / self.threshold, 0, 1)
        heat = Image.fromarray(np.uint8(np.stack([intensity, intensity**3, 1-intensity], -1)*255))
        heat = heat.resize((256, 256), Image.Resampling.BILINEAR)
        original = image.resize(heat.size)
        return original, heat, Image.blend(original, heat, .45)

    def evaluate(self):
        report = {}
        for mode in MODES:
            self.infer(self.test[0], mode)
            rows = [self.infer(i, mode)[:4] for i in self.test]
            predicted, _, ranking, ms = zip(*rows)
            truth = self.labels[self.test]
            y, pred = truth != "good", np.array(predicted) != "good"
            precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
            report[mode] = dict(accuracy=accuracy_score(y, pred), precision=precision, recall=recall,
                f1=f1, auroc=roc_auc_score(y, ranking), type_accuracy=accuracy_score(truth, predicted),
                confusion=confusion_matrix(y, pred).tolist(), mean_ms=np.mean(ms),
                p95_ms=np.percentile(ms,95), p99_ms=np.percentile(ms,99))
        return dict(metrics=report, seed=42, device=self.device, torch=str(torch.__version__),
                    checkpoint="linear.npz + memory_bank.pt", train=self.train.tolist(), test=self.test.tolist())


if __name__ == "__main__":
    inspector = Inspector()
    inspector.fit()
    (OUT / "comparison.json").write_text(json.dumps(inspector.load().evaluate(), indent=2), encoding="utf8")
