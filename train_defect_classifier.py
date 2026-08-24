"""트랙 B — 결함 유형 4종 분류기 학습 및 평가.

MVTec AD 는 train/ 에 불량 이미지가 없다. 따라서 유형 분류기는
test/ 의 불량 93장만으로 학습·평가해야 하며, 이는 원 벤치마크
프로토콜을 벗어나는 재분할이다. 논문에 반드시 명시할 것.

표본이 작아 단일 분할은 신뢰구간이 무의미하므로 5-fold 층화 교차검증을
쓰고, 폴드별 평균과 표준편차를 함께 보고한다. 혼동행렬은 모든 폴드의
검증 예측(out-of-fold)을 합산해 만든다 — 각 이미지가 정확히 한 번씩
검증에 쓰이므로 전체 93건에 대한 편향 없는 행렬이 된다.

증강은 학습 폴드 안에서만 적용한다. 폴드를 나누기 전에 증강하면 같은
원본에서 파생된 이미지가 학습셋과 검증셋에 동시에 들어가 누수가 된다.

산출물 (--out 폴더):
  results.json          폴드별 지표, 통합 4x4 혼동행렬, 지연시간
  confusion_matrix.json mock_inference.py 에 넣을 정규화 행렬
  cascade_matrix.json   PatchCore 결과와 결합한 5x5 행렬 (--patchcore 지정 시)

사용법:
  python train_defect_classifier.py --data data/mvtec_ad/metal_nut \
      --out artifacts/classifier --arch efficientnet_b0 \
      --patchcore artifacts/patchcore/results.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from backend.app.patchcore_dataset import DEFECT_LABELS, build_patchcore_dataset_index


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASS_INDEX = {name: i for i, name in enumerate(DEFECT_LABELS)}


# ============================================================
# 데이터
# ============================================================


def build_transforms(size: int, train: bool) -> transforms.Compose:
    """학습용에만 증강을 넣는다.

    회전과 상하좌우 뒤집기는 안전하다. 너트는 회전 대칭이 강하고,
    'flip'(뒤집힘) 결함은 거울상으로 바꿔도 여전히 뒤집힌 상태다.

    색조·채도 변형은 넣지 않는다. 'color'(색상이상) 클래스의 판별 근거를
    직접 훼손하기 때문이다. 밝기·대비만 약하게(0.1) 준다.
    """
    if not train:
        return transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20, fill=0),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class DefectDataset(Dataset):
    def __init__(self, paths: list[Path], labels: list[int], size: int, train: bool) -> None:
        self.paths = paths
        self.labels = labels
        self.transform = build_transforms(size, train)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        image = self.transform(Image.open(self.paths[index]).convert("RGB"))
        return image, self.labels[index]


# ============================================================
# 모델
# ============================================================


def build_model(arch: str, num_classes: int, pretrained: bool) -> nn.Module:
    """마지막 분류층만 4클래스로 교체한다. 나머지는 전부 파인튜닝한다.

    93장으로 전체를 파인튜닝하면 과적합 위험이 크지만, 특징 추출기를
    얼리면 MVTec 도메인에 맞는 표현을 배우지 못한다. 낮은 학습률과
    증강, 교차검증으로 균형을 잡는다.
    """
    from torchvision import models

    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise SystemExit(f"지원하지 않는 아키텍처입니다: {arch}")

    return model


def train_one_fold(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    # 표본이 작아 라벨 스무딩으로 과신을 억제한다.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    model.train()
    for _ in range(epochs):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        scheduler.step()


@torch.no_grad()
def evaluate_fold(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[list[int], list[int], list[float], list[float]]:
    model.eval()
    predictions, targets, confidences, latencies = [], [], [], []

    for images, labels in loader:
        images = images.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()

        probabilities = torch.softmax(model(images), dim=1)

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000 / len(images)

        confidence, predicted = probabilities.max(dim=1)
        predictions.extend(predicted.cpu().tolist())
        targets.extend(labels.tolist())
        confidences.extend(confidence.cpu().tolist())
        latencies.extend([elapsed] * len(images))

    return predictions, targets, confidences, latencies


# ============================================================
# 지표
# ============================================================


def per_class_metrics(matrix: list[list[int]], classes: tuple[str, ...]) -> dict:
    result, macro_p, macro_r, macro_f = {}, 0.0, 0.0, 0.0
    size = len(classes)

    for i, name in enumerate(classes):
        tp = matrix[i][i]
        fp = sum(matrix[j][i] for j in range(size) if j != i)
        fn = sum(matrix[i][j] for j in range(size) if j != i)
        support = tp + fn

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        macro_p += precision
        macro_r += recall
        macro_f += f1
        result[name] = {
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "support": support,
        }

    return {
        "per_class": result,
        "macro_precision": round(macro_p / size * 100, 2),
        "macro_recall": round(macro_r / size * 100, 2),
        "macro_f1": round(macro_f / size * 100, 2),
    }


def normalize_rows(matrix: list[list[int]]) -> list[list[float]]:
    """행 합이 1이 되도록 정규화한다. mock_inference.py 가 요구하는 형식."""
    normalized = []
    for row in matrix:
        total = sum(row)
        if total == 0:
            normalized.append([1.0 / len(row)] * len(row))
            continue
        values = [round(v / total, 4) for v in row]
        # 반올림 잔차를 최대 항목에 흡수시켜 합을 정확히 1.0으로 맞춘다.
        largest = values.index(max(values))
        values[largest] = round(values[largest] + (1.0 - sum(values)), 4)
        normalized.append(values)
    return normalized


def build_cascade_matrix(defect_matrix: list[list[float]], patchcore: dict) -> dict:
    """PatchCore(1단) + 유형 분류기(2단)를 결합한 5x5 행렬을 만든다.

    구성 규칙:
      - 양품 행: PatchCore 의 TN/FP 비율. FP 로 넘어간 건은 2단을 거치므로
        2단의 예측 분포에 비례해 결함 4종에 배분한다.
      - 결함 행: PatchCore 가 놓친 비율(1 - 재현율)이 양품 열로 가고,
        나머지는 2단 혼동행렬 행을 따라 배분된다.

    양품 FP 가 어느 유형으로 분류되는지는 관측되지 않으므로 배분은 추정이다.
    논문에 결합 방식과 이 가정을 명시할 것.
    """
    classes = ("good",) + tuple(DEFECT_LABELS)
    confusion = patchcore["confusion_matrix"]
    good_total = confusion["tn"] + confusion["fp"]

    # 2단이 각 유형을 예측한 총 비율 — FP 배분 가중치로 쓴다.
    column_weights = [sum(row[j] for row in defect_matrix) for j in range(len(DEFECT_LABELS))]
    weight_total = sum(column_weights) or 1.0
    column_weights = [w / weight_total for w in column_weights]

    matrix = []

    true_negative_rate = confusion["tn"] / good_total if good_total else 1.0
    false_positive_rate = 1.0 - true_negative_rate
    matrix.append([true_negative_rate] + [false_positive_rate * w for w in column_weights])

    per_class_recall = patchcore.get("per_class_recall", {})
    for i, defect in enumerate(DEFECT_LABELS):
        detection_rate = per_class_recall.get(defect, {}).get("recall", 100.0) / 100.0
        miss_rate = 1.0 - detection_rate
        matrix.append([miss_rate] + [detection_rate * p for p in defect_matrix[i]])

    rounded = []
    for row in matrix:
        values = [round(v, 4) for v in row]
        largest = values.index(max(values))
        values[largest] = round(values[largest] + (1.0 - sum(values)), 4)
        rounded.append(values)

    return {"classes": list(classes), "matrix": rounded}


# ============================================================
# 메인
# ============================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="결함 유형 분류기 교차검증")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("artifacts/classifier"))
    parser.add_argument("--arch", default="efficientnet_b0",
                        choices=["efficientnet_b0", "resnet50", "resnet18"])
    parser.add_argument("--patchcore", type=Path, default=None,
                        help="PatchCore results.json 경로. 지정하면 Cascade 행렬을 만든다")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true", help="검증용. 실제 학습에는 쓰지 말 것")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    index = build_patchcore_dataset_index(args.data)
    records = index.test_defect_records
    if not records:
        raise SystemExit(f"불량 이미지를 찾지 못했습니다: {args.data}")

    paths = [record.image_path for record in records]
    labels = [CLASS_INDEX[record.label] for record in records]
    distribution = Counter(record.label for record in records)

    print(f"장치: {device} / 아키텍처: {args.arch}")
    print(f"불량 이미지 {len(paths)}장 — " + ", ".join(f"{k} {v}" for k, v in sorted(distribution.items())))
    print(f"{args.folds}-fold 층화 교차검증, 에폭 {args.epochs}, 학습률 {args.lr}")
    print()

    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    size = len(DEFECT_LABELS)
    matrix = [[0] * size for _ in range(size)]
    fold_accuracies, all_confidences, all_latencies = [], [], []
    correct_confidences, wrong_confidences = [], []

    for fold, (train_index, validation_index) in enumerate(splitter.split(paths, labels), 1):
        train_loader = DataLoader(
            DefectDataset([paths[i] for i in train_index], [labels[i] for i in train_index],
                          args.size, train=True),
            batch_size=args.batch, shuffle=True, drop_last=False,
        )
        validation_loader = DataLoader(
            DefectDataset([paths[i] for i in validation_index], [labels[i] for i in validation_index],
                          args.size, train=False),
            batch_size=args.batch,
        )

        model = build_model(args.arch, size, pretrained=not args.no_pretrained).to(device)
        train_one_fold(model, train_loader, device, args.epochs, args.lr)
        predictions, targets, confidences, latencies = evaluate_fold(model, validation_loader, device)

        for target, prediction, confidence in zip(targets, predictions, confidences):
            matrix[target][prediction] += 1
            (correct_confidences if target == prediction else wrong_confidences).append(confidence)

        accuracy = sum(1 for t, p in zip(targets, predictions) if t == p) / len(targets) * 100
        fold_accuracies.append(accuracy)
        all_confidences.extend(confidences)
        all_latencies.extend(latencies)

        print(f"  fold {fold}/{args.folds}  검증 {len(targets)}건  정확도 {accuracy:.2f}")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(size))
    metrics = per_class_metrics(matrix, DEFECT_LABELS)
    normalized = normalize_rows(matrix)

    def describe(values: list[float]) -> dict:
        if not values:
            return {"count": 0, "mean": 0.0, "std": 0.0}
        mean = float(np.mean(values))
        return {"count": len(values), "mean": round(mean, 3), "std": round(float(np.std(values)), 3),
                "min": round(float(np.min(values)), 3), "max": round(float(np.max(values)), 3)}

    results = {
        "model": args.arch,
        "protocol": "5-fold stratified CV on MVTec test defects (non-standard split)",
        "pretrained": not args.no_pretrained,
        "classes": list(DEFECT_LABELS),
        "sample_count": total,
        "class_distribution": dict(sorted(distribution.items())),
        "accuracy": round(correct / total * 100, 2),
        "fold_accuracy": {
            "values": [round(a, 2) for a in fold_accuracies],
            "mean": round(float(np.mean(fold_accuracies)), 2),
            "std": round(float(np.std(fold_accuracies)), 2),
        },
        "confusion_matrix": matrix,
        "confusion_matrix_normalized": normalized,
        **metrics,
        "confidence": {
            "correct": describe(correct_confidences),
            "incorrect": describe(wrong_confidences),
        },
        "latency_ms": describe(all_latencies),
        "device": str(device),
    }

    (args.out / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "confusion_matrix.json").write_text(
        json.dumps({"classes": list(DEFECT_LABELS), "matrix": normalized}, indent=2), encoding="utf-8")

    print()
    print("%-9s" % "GT\\예측" + "".join("%9s" % c for c in DEFECT_LABELS))
    for name, row in zip(DEFECT_LABELS, matrix):
        print("%-9s" % name + "".join("%9d" % v for v in row))
    print()
    print(f"정확도 {results['accuracy']}  (폴드 평균 {results['fold_accuracy']['mean']} ± {results['fold_accuracy']['std']})")
    print(f"macro  P {metrics['macro_precision']}  R {metrics['macro_recall']}  F1 {metrics['macro_f1']}")
    for name, stat in metrics["per_class"].items():
        print(f"  {name:8s} P {stat['precision']:6.2f}  R {stat['recall']:6.2f}  F1 {stat['f1_score']:6.2f}  n={stat['support']}")
    print(f"지연 {results['latency_ms']['mean']} ± {results['latency_ms']['std']} ms")

    if args.patchcore:
        if not args.patchcore.is_file():
            print(f"\n경고: PatchCore 결과를 찾지 못해 Cascade 행렬을 건너뜁니다 — {args.patchcore}")
        else:
            patchcore = json.loads(args.patchcore.read_text(encoding="utf-8"))
            cascade = build_cascade_matrix(normalized, patchcore)
            (args.out / "cascade_matrix.json").write_text(
                json.dumps(cascade, indent=2), encoding="utf-8")

            print()
            print("Cascade 5x5 (행 합 1.0, mock_inference.py 형식)")
            print("%-9s" % "GT\\예측" + "".join("%9s" % c for c in cascade["classes"]))
            for name, row in zip(cascade["classes"], cascade["matrix"]):
                print("%-9s" % name + "".join("%9.3f" % v for v in row))

    print()
    print(f"저장 완료: {args.out}")


if __name__ == "__main__":
    main()
