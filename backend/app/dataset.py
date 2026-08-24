from dataclasses import dataclass
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# MVTec AD Metal Nut 공식 데이터 수량을 기준으로 검증한다.
EXPECTED_IMAGE_COUNTS = {
    "train/good": 220,
    "test/good": 22,
    "test/bent": 25,
    "test/color": 22,
    "test/flip": 23,
    "test/scratch": 23,
}

EXPECTED_MASK_COUNTS = {
    "ground_truth/bent": 25,
    "ground_truth/color": 22,
    "ground_truth/flip": 23,
    "ground_truth/scratch": 23,
}


@dataclass(frozen=True)
class FolderValidation:
    relative_path: str
    expected_count: int
    actual_count: int
    exists: bool

    @property
    def passed(self) -> bool:
        return self.exists and self.actual_count == self.expected_count


@dataclass(frozen=True)
class DatasetValidationResult:
    dataset_root: Path
    image_folders: list[FolderValidation]
    mask_folders: list[FolderValidation]

    @property
    def total_expected_images(self) -> int:
        return sum(folder.expected_count for folder in self.image_folders)

    @property
    def total_actual_images(self) -> int:
        return sum(folder.actual_count for folder in self.image_folders)

    @property
    def total_expected_masks(self) -> int:
        return sum(folder.expected_count for folder in self.mask_folders)

    @property
    def total_actual_masks(self) -> int:
        return sum(folder.actual_count for folder in self.mask_folders)

    @property
    def passed(self) -> bool:
        return (
            all(folder.passed for folder in self.image_folders)
            and all(folder.passed for folder in self.mask_folders)
        )


def count_images(folder: Path) -> int:
    # 폴더 안의 이미지 파일만 세고, 하위 폴더는 검증 대상에서 제외한다.
    if not folder.exists() or not folder.is_dir():
        return 0
    return sum(
        1
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def validate_dataset(dataset_root: Path) -> DatasetValidationResult:
    # 각 공식 폴더의 존재 여부와 이미지 수를 함께 확인한다.
    image_folders = [
        FolderValidation(
            relative_path=relative_path,
            expected_count=expected_count,
            actual_count=count_images(dataset_root / relative_path),
            exists=(dataset_root / relative_path).is_dir(),
        )
        for relative_path, expected_count in EXPECTED_IMAGE_COUNTS.items()
    ]

    mask_folders = [
        FolderValidation(
            relative_path=relative_path,
            expected_count=expected_count,
            actual_count=count_images(dataset_root / relative_path),
            exists=(dataset_root / relative_path).is_dir(),
        )
        for relative_path, expected_count in EXPECTED_MASK_COUNTS.items()
    ]

    return DatasetValidationResult(
        dataset_root=dataset_root,
        image_folders=image_folders,
        mask_folders=mask_folders,
    )


def format_validation_report(result: DatasetValidationResult) -> str:
    # 사람이 바로 확인할 수 있도록 CLI 출력용 보고서를 만든다.
    lines = [f"Dataset root: {result.dataset_root}", ""]

    for folder in result.image_folders:
        lines.append(_format_folder_line(folder))

    lines.extend(
        [
            "",
            (
                f"all images total: {result.total_actual_images} "
                f"{_status(result.total_actual_images == result.total_expected_images)}"
            ),
            "",
            "ground_truth masks:",
        ]
    )

    for folder in result.mask_folders:
        lines.append(_format_folder_line(folder))

    lines.extend(
        [
            "",
            (
                f"ground_truth masks total: {result.total_actual_masks} "
                f"{_status(result.total_actual_masks == result.total_expected_masks)}"
            ),
            "",
            "Dataset validation passed." if result.passed else "Dataset validation failed.",
        ]
    )

    return "\n".join(lines)


def _format_folder_line(folder: FolderValidation) -> str:
    if not folder.exists:
        return f"{folder.relative_path}: missing FAIL"
    return (
        f"{folder.relative_path}: {folder.actual_count} "
        f"{_status(folder.passed)}"
    )


def _status(passed: bool) -> str:
    return "OK" if passed else "FAIL"
