"""
로깅 유틸리티
시뮬레이션 및 학습 과정의 로그를 통합 관리
"""
import logging
import os
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional


class InspectionLogger:
    """검사 시스템 전용 로거"""
    
    def __init__(self, log_dir: str = "outputs/logs", name: str = "vision_inspection"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 파이썬 로거 설정
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)
        
        # 콘솔 핸들러
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_fmt = logging.Formatter(
            '%(asctime)s [%(levelname)s] %(message)s',
            datefmt='%H:%M:%S'
        )
        console_handler.setFormatter(console_fmt)
        
        # 파일 핸들러
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_handler = logging.FileHandler(
            self.log_dir / f"inspection_{timestamp}.log",
            encoding='utf-8'
        )
        file_handler.setLevel(logging.DEBUG)
        file_fmt = logging.Formatter(
            '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
        )
        file_handler.setFormatter(file_fmt)
        
        if not self.logger.handlers:
            self.logger.addHandler(console_handler)
            self.logger.addHandler(file_handler)
        
        # 검사 이력 저장
        self.inspection_history = []
        self.stats = {
            "total": 0, "good": 0, "defect": 0,
            "true_positive": 0, "true_negative": 0,
            "false_positive": 0, "false_negative": 0
        }
    
    def log_inspection(self, product_id: str, ground_truth: str,
                       prediction: str, confidence: float,
                       inference_time_ms: float,
                       defect_type: Optional[str] = None):
        """개별 검사 결과 기록"""
        record = {
            "timestamp": datetime.now().isoformat(),
            "product_id": product_id,
            "ground_truth": ground_truth,
            "prediction": prediction,
            "confidence": confidence,
            "inference_time_ms": round(inference_time_ms, 2),
            "defect_type": defect_type,
            "correct": ground_truth == prediction
        }
        
        self.inspection_history.append(record)
        self.stats["total"] += 1
        
        # 혼동행렬 업데이트
        is_defect_gt = ground_truth != "good"
        is_defect_pred = prediction != "good"
        
        if is_defect_gt and is_defect_pred:
            self.stats["true_positive"] += 1
            self.stats["defect"] += 1
        elif not is_defect_gt and not is_defect_pred:
            self.stats["true_negative"] += 1
            self.stats["good"] += 1
        elif not is_defect_gt and is_defect_pred:
            self.stats["false_positive"] += 1
            self.stats["good"] += 1
        else:  # is_defect_gt and not is_defect_pred
            self.stats["false_negative"] += 1
            self.stats["defect"] += 1
        
        # 로그 출력
        status = "✓" if record["correct"] else "✗"
        level = logging.INFO if record["correct"] else logging.WARNING
        self.logger.log(
            level,
            f"[{status}] #{product_id} | GT:{ground_truth} → Pred:{prediction} "
            f"| Conf:{confidence:.3f} | {inference_time_ms:.1f}ms"
        )
    
    def get_metrics(self) -> Dict[str, float]:
        """현재까지의 성능 지표 계산"""
        tp = self.stats["true_positive"]
        tn = self.stats["true_negative"]
        fp = self.stats["false_positive"]
        fn = self.stats["false_negative"]
        total = self.stats["total"]
        
        if total == 0:
            return {"accuracy": 0, "precision": 0, "recall": 0, "f1": 0}
        
        accuracy = (tp + tn) / total if total > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "total_inspected": total,
            "defect_count": self.stats["defect"],
            "defect_rate": round(self.stats["defect"] / total, 4) if total > 0 else 0,
            "false_negative_rate": round(fn / (tp + fn), 4) if (tp + fn) > 0 else 0,
            "false_positive_rate": round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0,
            "avg_inference_ms": round(
                sum(r["inference_time_ms"] for r in self.inspection_history) / total, 2
            ) if total > 0 else 0
        }
    
    def save_history(self, filepath: str = None):
        """검사 이력을 JSON으로 저장"""
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = self.log_dir / f"history_{timestamp}.json"
        
        data = {
            "summary": self.get_metrics(),
            "stats": self.stats,
            "records": self.inspection_history
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"Inspection history saved to {filepath}")
    
    def print_summary(self):
        """성능 요약 출력"""
        metrics = self.get_metrics()
        self.logger.info("=" * 50)
        self.logger.info("         INSPECTION SUMMARY")
        self.logger.info("=" * 50)
        self.logger.info(f"  Total Inspected : {metrics['total_inspected']}")
        self.logger.info(f"  Defect Count    : {metrics['defect_count']}")
        self.logger.info(f"  Defect Rate     : {metrics['defect_rate']:.2%}")
        self.logger.info(f"  Accuracy        : {metrics['accuracy']:.2%}")
        self.logger.info(f"  Precision       : {metrics['precision']:.2%}")
        self.logger.info(f"  Recall          : {metrics['recall']:.2%}")
        self.logger.info(f"  F1 Score        : {metrics['f1_score']:.2%}")
        self.logger.info(f"  FN Rate         : {metrics['false_negative_rate']:.2%}")
        self.logger.info(f"  Avg Inference   : {metrics['avg_inference_ms']:.1f}ms")
        self.logger.info("=" * 50)


if __name__ == "__main__":
    # 테스트
    logger = InspectionLogger()
    logger.log_inspection("P001", "good", "good", 0.98, 12.5)
    logger.log_inspection("P002", "scratch", "scratch", 0.95, 15.3, "scratch")
    logger.log_inspection("P003", "bent", "good", 0.52, 14.1, "bent")  # FN
    logger.log_inspection("P004", "good", "scratch", 0.61, 13.8)  # FP
    logger.print_summary()
