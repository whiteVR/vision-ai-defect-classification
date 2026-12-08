"""트랙 A — PatchCore 이상탐지 학습 및 평가.

MVTec AD 공식 프로토콜을 따른다.
  학습: train/good 220장 (정상만)
  평가: test/ 전체 115장 (양품 22 + 불량 93)

산출물 (--out 폴더):
  memory_bank.pt      추론 서버에서 재사용할 코어셋 메모리 뱅크
  results.json        image/pixel AUROC, 임계값, 혼동행렬, 클래스별 재현율
  defect_grid.json    5x5 결함 위치 분포 (대시보드 히트맵용)

데이터 인덱싱과 마스크 검증은 backend.app.patchcore_dataset 에 위임한다.
따라서 프로젝트 루트에서 실행해야 임포트가 해결된다.

사용법:
  python train_patchcore.py --data data/mvtec_ad/metal_nut --out artifacts/patchcore
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.random_projection import SparseRandomProjection
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

from backend.app.patchcore_dataset import (
    DEFECT_LABELS,
    build_patchcore_dataset_index,
    format_patchcore_index_report,
)


DEFECT_TYPES = DEFECT_LABELS
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================
# 데이터
# ============================================================


class MVTecDataset(Dataset):
    """이미지와 (있으면) 픽셀 마스크를 함께 반환한다.

    마스크 파일명은 MVTec 규약상 '<원본stem>_mask.png' 이지만
    배포판에 따라 '<원본stem>.png' 인 경우도 있어 둘 다 시도한다.
    """

    def __init__(self, items: list[tuple[Path, str, Path | None]], size: int) -> None:
        self.items = items
        self.transform = transforms.Compose(
            [
                transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        self.mask_transform = transforms.Compose(
            [
                transforms.Resize((size, size), interpolation=transforms.InterpolationMode.NEAREST),
                transforms.ToTensor(),
            ]
        )
        self.size = size

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        path, label, mask_path = self.items[index]
        image = self.transform(Image.open(path).convert("RGB"))

        if mask_path is not None and mask_path.exists():
            mask = (self.mask_transform(Image.open(mask_path).convert("L")) > 0.5).float()
        else:
            mask = torch.zeros(1, self.size, self.size)

        return image, label, mask, str(path)


# ============================================================
# 특징 추출
# ============================================================


class PatchFeatureExtractor(torch.nn.Module):
    """WideResNet-50-2의 layer2/layer3 특징을 뽑아 패치 단위로 합친다.

    layer3는 해상도가 layer2의 절반이므로 업샘플 후 채널 방향으로 이어붙인다.
    이후 3x3 평균 풀링으로 이웃 정보를 섞어 국소 문맥을 확보한다.
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = wide_resnet50_2(weights=weights)
        backbone.eval()
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)

        self.stem = torch.nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool, backbone.layer1
        )
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """반환 shape: (B, H*W, C) — 이미지당 패치 벡터 묶음."""
        feat2 = self.layer2(self.stem(images))
        feat3 = self.layer3(feat2)
        feat3 = F.interpolate(feat3, size=feat2.shape[-2:], mode="bilinear", align_corners=False)

        merged = torch.cat([feat2, feat3], dim=1)
        merged = F.avg_pool2d(merged, kernel_size=3, stride=1, padding=1)

        batch, channels, height, width = merged.shape
        return merged.permute(0, 2, 3, 1).reshape(batch, height * width, channels)


# ============================================================
# 코어셋 서브샘플링
# ============================================================


def greedy_coreset(features: torch.Tensor, ratio: float, device: torch.device, seed: int = 0) -> torch.Tensor:
    """greedy k-center 로 대표 패치 인덱스를 고른다.

    원 논문대로 희소 랜덤 사영으로 차원을 줄인 뒤 거리를 계산한다.
    사영은 거리 선택에만 쓰고, 메모리 뱅크에는 원본 차원을 저장한다.
    """
    target = max(1, int(len(features) * ratio))
    if target >= len(features):
        return torch.arange(len(features))

    projector = SparseRandomProjection(n_components="auto", eps=0.9, random_state=seed)
    projected = torch.from_numpy(
        projector.fit_transform(features.numpy()).astype(np.float32)
    ).to(device)

    selected = [int(torch.randint(len(projected), (1,), generator=torch.Generator().manual_seed(seed)))]
    distances = torch.cdist(projected, projected[selected[0]].unsqueeze(0)).squeeze(1)

    for _ in range(target - 1):
        farthest = int(torch.argmax(distances))
        selected.append(farthest)
        new_distance = torch.cdist(projected, projected[farthest].unsqueeze(0)).squeeze(1)
        distances = torch.minimum(distances, new_distance)

    return torch.tensor(selected)


# ============================================================
# 지표
# ============================================================


def optimal_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """F1을 최대화하는 임계값을 찾는다. 불량이 Positive."""
    best_threshold, best_f1 = float(scores.mean()), -1.0
    for candidate in np.unique(scores):
        predicted = scores >= candidate
        tp = int((predicted & (labels == 1)).sum())
        fp = int((predicted & (labels == 0)).sum())
        fn = int((~predicted & (labels == 1)).sum())
        if tp == 0:
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = 2 * precision * recall / (precision + recall)
        if f1 > best_f1:
            best_threshold, best_f1 = float(candidate), f1
    return best_threshold


def defect_grid(anomaly_maps: np.ndarray, labels: list[str], grid: int = 5) -> list[list[int]]:
    """불량 건의 이상 점수 최대 위치를 5x5 격자로 집계한다.

    대시보드의 '결함 위치 히트맵' 패널을 실제 데이터로 채우기 위한 것.
    """
    counts = [[0] * grid for _ in range(grid)]
    for amap, label in zip(anomaly_maps, labels):
        if label == "good":
            continue
        flat = int(np.argmax(amap))
        row, column = divmod(flat, amap.shape[1])
        counts[min(row * grid // amap.shape[0], grid - 1)][
            min(column * grid // amap.shape[1], grid - 1)
        ] += 1
    return counts


# ============================================================
# 메인
# ============================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="PatchCore 학습 및 평가")
    parser.add_argument("--data", type=Path, required=True, help="metal_nut 폴더 경로")
    parser.add_argument("--out", type=Path, default=Path("artifacts/patchcore"))
    parser.add_argument("--size", type=int, default=256, help="입력 해상도")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--coreset-ratio", type=float, default=0.01)
    parser.add_argument("--neighbors", type=int, default=9, help="kNN 이웃 수")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true", help="검증용. 실제 학습에는 쓰지 말 것")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"장치: {device}")

    args.out.mkdir(parents=True, exist_ok=True)

    index = build_patchcore_dataset_index(args.data)
    print(format_patchcore_index_report(index))
    if not index.passed:
        raise SystemExit("데이터셋 인덱스 검증에 실패했습니다. 위 리포트를 확인하세요.")

    # MVTecDataset 이 받는 (경로, 라벨, 마스크) 형태로 변환한다.
    train_items = [(record.image_path, record.label, None) for record in index.train_records]
    test_items = [
        (record.image_path, record.label, record.mask_path if record.has_mask else None)
        for record in index.test_records
    ]

    np.random.default_rng(args.seed).shuffle(train_items)
    validation, train_items = train_items[:22], train_items[22:]
    extractor = PatchFeatureExtractor(pretrained=not args.no_pretrained).to(device).eval()

    # ---- 1. 정상 패치 특징 수집 ----
    train_loader = DataLoader(MVTecDataset(train_items, args.size), batch_size=args.batch)
    banks = []
    started = time.perf_counter()
    for images, _, _, _ in train_loader:
        banks.append(extractor(images.to(device)).flatten(0, 1).cpu())
    features = torch.cat(banks)
    print(f"패치 특징 {tuple(features.shape)} — {time.perf_counter() - started:.1f}초")

    # ---- 2. 코어셋 서브샘플링 ----
    started = time.perf_counter()
    indices = greedy_coreset(features, args.coreset_ratio, device, args.seed)
    memory_bank = features[indices].to(device)
    calibration = [
        torch.cdist(extractor(image.to(device))[0], memory_bank).amin(1).max().item()
        for image, *_ in DataLoader(MVTecDataset(validation, args.size))
    ]
    threshold = float(np.quantile(calibration, 0.95))
    print(f"메모리 뱅크 {tuple(memory_bank.shape)} — {time.perf_counter() - started:.1f}초")

    # ---- 3. 평가 ----
    test_loader = DataLoader(MVTecDataset(test_items, args.size), batch_size=1)
    image_scores, labels, anomaly_maps, mask_stack, latencies = [], [], [], [], []

    for images, label, mask, _ in test_loader:
        images = images.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()

        patches = extractor(images)[0]
        distances = torch.cdist(patches, memory_bank)
        patch_scores, _ = distances.min(dim=1)

        side = int(patch_scores.numel() ** 0.5)
        score_map = patch_scores.reshape(1, 1, side, side)
        score_map = F.interpolate(score_map, size=(args.size, args.size), mode="bilinear", align_corners=False)

        # 이미지 점수는 최근접 거리가 가장 큰 패치값을 쓴다.
        image_score = float(patch_scores.max())

        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - started) * 1000)

        image_scores.append(image_score)
        labels.append(label[0])
        anomaly_maps.append(score_map[0, 0].cpu().numpy())
        mask_stack.append(mask[0, 0].numpy())

    scores = np.array(image_scores)
    binary = np.array([0 if label == "good" else 1 for label in labels])

    image_auroc = float(roc_auc_score(binary, scores))
    maps = np.stack(anomaly_maps)
    masks = np.stack(mask_stack)
    pixel_auroc = (
        float(roc_auc_score(masks.ravel().astype(int), maps.ravel())) if masks.sum() > 0 else None
    )

    predicted = (scores >= threshold).astype(int)
    tp = int(((predicted == 1) & (binary == 1)).sum())
    tn = int(((predicted == 0) & (binary == 0)).sum())
    fp = int(((predicted == 1) & (binary == 0)).sum())
    fn = int(((predicted == 0) & (binary == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    per_class = {}
    for defect in DEFECT_TYPES:
        mask_index = [i for i, label in enumerate(labels) if label == defect]
        if mask_index:
            detected = int(predicted[mask_index].sum())
            per_class[defect] = {
                "support": len(mask_index),
                "detected": detected,
                "recall": round(detected / len(mask_index) * 100, 2),
            }

    # 지연시간은 첫 배치에 초기화 비용이 섞이므로 제외한다.
    warm = latencies[5:] if len(latencies) > 10 else latencies

    results = {
        "model": "patchcore",
        "backbone": "wide_resnet50_2",
        "pretrained": not args.no_pretrained,
        "input_size": args.size,
        "coreset_ratio": args.coreset_ratio,
        "memory_bank_size": int(memory_bank.shape[0]),
        "train_count": len(train_items),
        "seed": args.seed,
        "calibration_good_p95": [str(v[0]) for v in validation],
        "torch": str(torch.__version__),
        "checkpoint": str(args.out / "memory_bank.pt"),
        "test_count": len(test_items),
        "image_auroc": round(image_auroc * 100, 2),
        "pixel_auroc": round(pixel_auroc * 100, 2) if pixel_auroc is not None else None,
        "threshold": round(threshold, 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "accuracy": round((tp + tn) / len(labels) * 100, 2),
        "precision": round(precision * 100, 2),
        "recall": round(recall * 100, 2),
        "f1_score": round(f1 * 100, 2),
        "per_class_recall": per_class,
        "latency_ms": {
            "mean": round(float(np.mean(warm)), 2),
            "p95": float(np.percentile(warm, 95)),
            "p99": float(np.percentile(warm, 99)),
            "std": round(float(np.std(warm)), 2),
            "min": round(float(np.min(warm)), 2),
            "max": round(float(np.max(warm)), 2),
        },
        "device": str(device),
    }

    torch.save(
        {"memory_bank": memory_bank.cpu(), "threshold": threshold, "input_size": args.size},
        args.out / "memory_bank.pt",
    )
    (args.out / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.out / "defect_grid.json").write_text(
        json.dumps(defect_grid(maps, labels), indent=2), encoding="utf-8"
    )

    print()
    print(f"image AUROC   {results['image_auroc']}")
    print(f"pixel AUROC   {results['pixel_auroc']}")
    print(f"임계값        {results['threshold']}")
    print(f"TP {tp}  FP {fp}  TN {tn}  FN {fn}")
    print(f"정확도 {results['accuracy']}  정밀도 {results['precision']}  재현율 {results['recall']}  F1 {results['f1_score']}")
    print(f"지연 {results['latency_ms']['mean']} ± {results['latency_ms']['std']} ms")
    for defect, stat in per_class.items():
        print(f"  {defect:8s} {stat['detected']}/{stat['support']}  재현율 {stat['recall']}")
    print()
    print(f"저장 완료: {args.out}")


if __name__ == "__main__":
    main()
