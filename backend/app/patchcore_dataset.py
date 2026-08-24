from dataclasses import dataclass
from pathlib import Path
from backend.app.dataset import IMAGE_EXTENSIONS

GOOD_LABEL = "good"
DEFECT_LABELS = ("bent", "color", "flip", "scratch")

@dataclass(frozen=True)
class PatchCoreImageRecord:
    image_path: Path
    split: str
    label: str
    target: int
    mask_path: Path | None = None

    @property
    def image_id(self) -> str:
        return self.image_path.stem

    @property
    def is_defect(self) -> bool:
        return self.target == 1

    @property
    def has_mask(self) -> bool:
        return self.mask_path is not None and self.mask_path.is_file()

@dataclass(frozen=True)
class PatchCoreDatasetIndex:
    dataset_root: Path
    train_records: tuple[PatchCoreImageRecord, ...]
    test_records: tuple[PatchCoreImageRecord, ...]

    @property
    def test_good_records(self) -> tuple[PatchCoreImageRecord, ...]:
        return tuple(record for record in self.test_records if not record.is_defect)

    @property
    def test_defect_records(self) -> tuple[PatchCoreImageRecord, ...]:
        return tuple(record for record in self.test_records if record.is_defect)

    @property
    def missing_mask_records(self) -> tuple[PatchCoreImageRecord, ...]:
        return tuple(
            record
            for record in self.test_defect_records
            if not record.has_mask
        )

    @property
    def passed(self) -> bool:
        return len(self.train_records) > 0 and len(self.missing_mask_records) == 0


def build_patchcore_dataset_index(dataset_root: Path) -> PatchCoreDatasetIndex:
    # PatchCore 학습에는 정상 train 이미지만 포함한다.
    train_records = tuple(
        PatchCoreImageRecord(
            image_path=image_path,
            split="train",
            label=GOOD_LABEL,
            target=0,
        )
        for image_path in _iter_image_files(dataset_root / "train" / GOOD_LABEL)
    )

    # 평가에는 정상 test 이미지와 모든 불량 test 이미지를 포함한다.
    test_records = list(
        PatchCoreImageRecord(
            image_path=image_path,
            split="test",
            label=GOOD_LABEL,
            target=0,
        )
        for image_path in _iter_image_files(dataset_root / "test" / GOOD_LABEL)
    )

    for label in DEFECT_LABELS:
        for image_path in _iter_image_files(dataset_root / "test" / label):
            test_records.append(
                PatchCoreImageRecord(
                    image_path=image_path,
                    split="test",
                    label=label,
                    target=1,
                    mask_path=dataset_root / "ground_truth" / label / f"{image_path.stem}_mask.png",
                )
            )

    return PatchCoreDatasetIndex(
        dataset_root=dataset_root,
        train_records=train_records,
        test_records=tuple(test_records),
    )


def format_patchcore_index_report(index: PatchCoreDatasetIndex) -> str:
    # 데이터 누수 여부를 빠르게 확인할 수 있도록 PatchCore 관점의 요약을 출력한다.
    lines = [
        f"Dataset root: {index.dataset_root}",
        "",
        f"PatchCore train records: {len(index.train_records)}",
        f"PatchCore test records: {len(index.test_records)}",
        f"  test/good: {len(index.test_good_records)}",
        f"  test/defect: {len(index.test_defect_records)}",
        f"Ground truth masks linked: {sum(1 for record in index.test_defect_records if record.has_mask)}",
        f"Missing ground truth masks: {len(index.missing_mask_records)}",
        "",
    ]

    if index.missing_mask_records:
        lines.append("Missing mask records:")
        for record in index.missing_mask_records:
            lines.append(f"- {record.image_path}")
        lines.append("")

    lines.append(
        "PatchCore dataset index passed."
        if index.passed
        else "PatchCore dataset index failed."
    )
    return "\n".join(lines)


def _iter_image_files(folder: Path) -> tuple[Path, ...]:
    # 파일명 순서를 고정해 학습과 평가 입력 순서가 매번 같게 만든다.
    if not folder.is_dir():
        return tuple()
    return tuple(
        sorted(
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    )
