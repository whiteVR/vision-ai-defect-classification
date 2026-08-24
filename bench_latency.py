"""추론 지연시간 정밀 측정.

학습 스크립트에서 곁다리로 잰 지연시간은 CUDA 초기화, 폴드마다의 모델
재적재, cuDNN 알고리즘 탐색 비용이 섞여 표준편차가 평균을 넘기도 한다.
이 스크립트는 그 오염원을 모두 제거하고 순수 순전파 시간만 잰다.

지연시간은 학습된 가중치 '값' 과 무관하고 아키텍처, 입력 크기, 배치 크기,
장치에만 의존한다. 따라서 재학습 없이 측정해도 논문에 보고할 수 있다.

측정 절차:
  1. 이미지를 미리 GPU 텐서로 올려둔다 (디스크 I/O·전처리 제외)
  2. 워밍업 N회 — cuDNN 알고리즘 탐색과 커널 컴파일을 끝낸다
  3. 매 반복마다 torch.cuda.synchronize() 로 비동기 실행을 차단하고 측정
  4. 평균·표준편차와 함께 중앙값·p95·p99 를 보고한다

실시간 검사 라인에서는 평균보다 p95/p99 가 중요하다. 컨베이어 속도는
최악에 가까운 지연을 견딜 수 있어야 하기 때문이다.

산출물:
  latency.json  단계별·모델별 통계와 LATENCY_PROFILES 붙여넣기용 블록

사용법:
  python bench_latency.py --data data/mvtec_ad/metal_nut \
      --memory-bank artifacts/patchcore/memory_bank.pt --out artifacts/latency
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
from torchvision import transforms

from backend.app.patchcore_dataset import DEFECT_LABELS, build_patchcore_dataset_index
from train_defect_classifier import build_model
from train_patchcore import IMAGENET_MEAN, IMAGENET_STD, PatchFeatureExtractor


def load_tensors(paths: list[Path], size: int, device: torch.device) -> torch.Tensor:
    """이미지를 미리 GPU 텐서로 올린다. 측정 구간에서 I/O를 배제하기 위함."""
    transform = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    stack = [transform(Image.open(path).convert("RGB")) for path in paths]
    return torch.stack(stack).to(device)


def describe(values: list[float]) -> dict:
    """논문 표에 그대로 넣을 수 있는 통계. 백분위수를 포함한다."""
    array = np.array(values)
    return {
        "count": len(values),
        "mean": round(float(array.mean()), 3),
        "std": round(float(array.std()), 3),
        "median": round(float(np.median(array)), 3),
        "p95": round(float(np.percentile(array, 95)), 3),
        "p99": round(float(np.percentile(array, 99)), 3),
        "min": round(float(array.min()), 3),
        "max": round(float(array.max()), 3),
    }


def measure(run, tensors: torch.Tensor, device: torch.device, warmup: int, repeats: int) -> list[float]:
    """단일 샘플 순전파를 repeats 회 측정한다. 앞 warmup 회는 버린다."""
    count = len(tensors)

    with torch.no_grad():
        for i in range(warmup):
            run(tensors[i % count].unsqueeze(0))
        if device.type == "cuda":
            torch.cuda.synchronize()

        latencies = []
        for i in range(repeats):
            sample = tensors[i % count].unsqueeze(0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            run(sample)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - started) * 1000)

    return latencies


def main() -> None:
    parser = argparse.ArgumentParser(description="추론 지연시간 벤치마크")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--memory-bank", type=Path, default=Path("artifacts/patchcore/memory_bank.pt"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/latency"))
    parser.add_argument("--samples", type=int, default=32, help="순환 사용할 이미지 수")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--patchcore-size", type=int, default=256)
    parser.add_argument("--classifier-size", type=int, default=224)
    parser.add_argument("--archs", nargs="+", default=["efficientnet_b0", "resnet50"])
    parser.add_argument("--defect-rate", type=float, default=None,
                        help="Cascade 가중 평균에 쓸 불량률. 미지정 시 데이터셋 실제 비율")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="사전학습 가중치 없이 측정. 지연시간은 가중치 값과 무관하므로 "
                             "결과는 같다. 오프라인 환경용")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    index = build_patchcore_dataset_index(args.data)
    paths = [record.image_path for record in index.test_records][: args.samples]
    if not paths:
        raise SystemExit(f"이미지를 찾지 못했습니다: {args.data}")

    defect_rate = args.defect_rate
    if defect_rate is None:
        defect_rate = len(index.test_defect_records) / len(index.test_records)

    print(f"장치: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"샘플 {len(paths)}장, 워밍업 {args.warmup}회, 측정 {args.repeats}회, 배치 1")
    print(f"불량률 {defect_rate * 100:.1f}% (Cascade 가중 평균에 사용)")
    print()

    results: dict[str, dict] = {}

    # ---- 1단계 · PatchCore ----
    pretrained = not args.no_pretrained
    extractor = PatchFeatureExtractor(pretrained=pretrained).to(device).eval()
    tensors_256 = load_tensors(paths, args.patchcore_size, device)

    if not args.memory_bank.is_file():
        raise SystemExit(f"메모리 뱅크를 찾지 못했습니다: {args.memory_bank}")
    checkpoint = torch.load(args.memory_bank, map_location=device)
    memory_bank = checkpoint["memory_bank"].to(device)
    print(f"메모리 뱅크 {tuple(memory_bank.shape)}")

    def run_patchcore(sample: torch.Tensor) -> None:
        patches = extractor(sample)[0]
        scores = torch.cdist(patches, memory_bank).min(dim=1).values
        side = int(scores.numel() ** 0.5)
        F.interpolate(
            scores.reshape(1, 1, side, side),
            size=(args.patchcore_size, args.patchcore_size),
            mode="bilinear",
            align_corners=False,
        )

    results["patchcore"] = describe(
        measure(run_patchcore, tensors_256, device, args.warmup, args.repeats)
    )
    print(f"  patchcore        {results['patchcore']['mean']:6.2f} ± {results['patchcore']['std']:5.2f} ms"
          f"   중앙값 {results['patchcore']['median']:6.2f}   p95 {results['patchcore']['p95']:6.2f}")

    # ---- 2단계 · 유형 분류기 ----
    tensors_224 = load_tensors(paths, args.classifier_size, device)

    for arch in args.archs:
        model = build_model(arch, len(DEFECT_LABELS), pretrained=pretrained).to(device).eval()

        def run_classifier(sample: torch.Tensor, model=model) -> None:
            torch.softmax(model(sample), dim=1)

        results[arch] = describe(
            measure(run_classifier, tensors_224, device, args.warmup, args.repeats)
        )
        print(f"  {arch:16s} {results[arch]['mean']:6.2f} ± {results[arch]['std']:5.2f} ms"
              f"   중앙값 {results[arch]['median']:6.2f}   p95 {results[arch]['p95']:6.2f}")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- Cascade 합성 ----
    # 2단은 1단이 불량으로 판정한 건에만 실행되므로, 경로별로 나누어 보고한다.
    stage1 = results["patchcore"]
    cascade: dict[str, dict] = {}

    for arch in args.archs:
        stage2 = results[arch]
        good_path = stage1["mean"]
        defect_path = stage1["mean"] + stage2["mean"]
        weighted = good_path * (1 - defect_rate) + defect_path * defect_rate
        # 두 단계가 독립이라고 보고 분산을 합산한다.
        weighted_std = (stage1["std"] ** 2 + (defect_rate * stage2["std"]) ** 2) ** 0.5

        cascade[f"cascade_{arch}"] = {
            "stage1": "patchcore",
            "stage2": arch,
            "good_path_ms": round(good_path, 3),
            "defect_path_ms": round(defect_path, 3),
            "weighted_mean": round(weighted, 3),
            "weighted_std": round(weighted_std, 3),
            "p95": round(stage1["p95"] + stage2["p95"], 3),
            "defect_rate": round(defect_rate, 4),
        }
        entry = cascade[f"cascade_{arch}"]
        print(f"  cascade({arch})  가중평균 {entry['weighted_mean']:6.2f} ± {entry['weighted_std']:5.2f} ms"
              f"   양품경로 {entry['good_path_ms']:6.2f}   불량경로 {entry['defect_path_ms']:6.2f}")

    payload = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "batch_size": 1,
        "pretrained": pretrained,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "patchcore_input_size": args.patchcore_size,
        "classifier_input_size": args.classifier_size,
        "memory_bank_size": int(memory_bank.shape[0]),
        "stages": results,
        "cascade": cascade,
    }
    (args.out / "latency.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ---- 붙여넣기용 블록 ----
    print()
    print("mock_inference.py 의 LATENCY_PROFILES 에 붙여넣으세요.")
    print()
    lines = []
    for name, stat in results.items():
        lines.append(f'    "{name}": ({stat["mean"]:.1f}, {stat["std"]:.1f}),')
    for name, entry in cascade.items():
        key = "cascade" if len(cascade) == 1 else name
        lines.append(f'    "{key}": ({entry["weighted_mean"]:.1f}, {entry["weighted_std"]:.1f}),')
    block = "\n".join(lines)
    print(block)
    (args.out / "latency_profiles.txt").write_text(block + "\n", encoding="utf-8")

    print()
    print(f"저장 완료: {args.out}")


if __name__ == "__main__":
    main()
