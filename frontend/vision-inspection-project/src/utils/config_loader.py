"""
시스템 설정 로더
configs/system_config.yaml을 로드하여 전역 설정 객체로 제공
"""
import yaml
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional


def load_config(config_path: str = None) -> dict:
    """YAML 설정 파일 로드"""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "configs" / "system_config.yaml"
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


@dataclass
class DatasetConfig:
    """데이터셋 설정"""
    name: str = "MVTec-AD-MetalNut"
    category: str = "metal_nut"
    image_size: tuple = (256, 256)
    classes: Dict[str, str] = field(default_factory=lambda: {
        "good": "양품", "bent": "휘어짐", "color": "색상이상",
        "flip": "뒤집힘", "scratch": "스크래치"
    })
    split_ratio: Dict[str, float] = field(default_factory=lambda: {
        "train": 0.7, "val": 0.15, "test": 0.15
    })


@dataclass
class ModelConfig:
    """AI 모델 설정"""
    architecture: str = "efficientnet_b0"
    pretrained: bool = True
    num_classes: int = 2
    input_size: tuple = (256, 256)
    dropout: float = 0.3


@dataclass
class TrainingConfig:
    """학습 설정"""
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    scheduler: str = "cosine"
    early_stopping_patience: int = 10
    optimizer: str = "adamw"
    seed: int = 42


@dataclass
class ConveyorConfig:
    """컨베이어 시스템 설정"""
    belt_length_mm: float = 3000
    belt_width_mm: float = 400
    speed_mm_per_sec: float = 200
    product_spacing_mm: float = 300
    sensor_position_mm: float = 1500
    classification_position_mm: float = 2500


@dataclass
class TimingConfig:
    """시스템 타이밍 설정"""
    sensor_to_camera_delay_ms: float = 50
    image_capture_ms: float = 10
    ai_inference_ms: float = 30
    decision_to_actuator_ms: float = 20
    total_max_latency_ms: float = 200


@dataclass
class PerformanceTargets:
    """성능 목표"""
    accuracy: float = 0.98
    precision: float = 0.97
    recall: float = 0.995
    f1_score: float = 0.98
    false_negative_rate: float = 0.005
    throughput_ppm: int = 40


class SystemConfig:
    """전체 시스템 설정 관리자"""
    
    def __init__(self, config_path: str = None):
        raw = load_config(config_path)
        
        self.project = raw.get("project", {})
        self.dataset = DatasetConfig(**self._extract(raw, "dataset", DatasetConfig))
        self.training = TrainingConfig(**self._extract(raw, "training", TrainingConfig))
        self.conveyor = ConveyorConfig(**self._extract(raw, "conveyor", ConveyorConfig))
        self.timing = TimingConfig(**self._extract(raw, "timing", TimingConfig))
        self.performance = PerformanceTargets(**self._extract(raw, "performance_targets", PerformanceTargets))
        self.raw = raw
    
    def _extract(self, raw: dict, section: str, dataclass_type) -> dict:
        """설정 파일에서 데이터클래스에 해당하는 필드만 추출"""
        section_data = raw.get(section, {})
        valid_fields = {f.name for f in dataclass_type.__dataclass_fields__.values()}
        return {k: v for k, v in section_data.items() if k in valid_fields}
    
    def get_model_config(self, model_type: str = "classifier") -> dict:
        """모델 타입별 설정 반환"""
        return self.raw.get("model", {}).get(model_type, {})
    
    def summary(self) -> str:
        """설정 요약 출력"""
        return (
            f"=== System Configuration ===\n"
            f"Project: {self.project.get('name', 'N/A')}\n"
            f"Dataset: {self.dataset.name} ({self.dataset.category})\n"
            f"Image Size: {self.dataset.image_size}\n"
            f"Training: {self.training.epochs} epochs, "
            f"LR={self.training.learning_rate}, BS={self.training.batch_size}\n"
            f"Conveyor Speed: {self.conveyor.speed_mm_per_sec} mm/s\n"
            f"Target Recall: {self.performance.recall}\n"
            f"Target Throughput: {self.performance.throughput_ppm} PPM\n"
        )


if __name__ == "__main__":
    config = SystemConfig()
    print(config.summary())
