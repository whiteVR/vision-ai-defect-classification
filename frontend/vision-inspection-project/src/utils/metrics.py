"""
성능 지표 계산 유틸리티
AI 모델 평가 및 시스템 성능 측정을 위한 종합 메트릭스
"""
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


class MetricsCalculator:
    """AI 모델 및 시스템 성능 지표 계산"""
    
    def __init__(self, class_names: List[str] = None):
        self.class_names = class_names or ["good", "bent", "color", "flip", "scratch"]
        self.reset()
    
    def reset(self):
        """지표 초기화"""
        self.y_true = []
        self.y_pred = []
        self.y_scores = []
        self.inference_times = []
    
    def update(self, y_true: int, y_pred: int,
               score: float = None, inference_time_ms: float = None):
        """단일 예측 결과 추가"""
        self.y_true.append(y_true)
        self.y_pred.append(y_pred)
        if score is not None:
            self.y_scores.append(score)
        if inference_time_ms is not None:
            self.inference_times.append(inference_time_ms)
    
    def update_batch(self, y_true: List[int], y_pred: List[int],
                     scores: List[float] = None,
                     inference_times: List[float] = None):
        """배치 예측 결과 추가"""
        self.y_true.extend(y_true)
        self.y_pred.extend(y_pred)
        if scores:
            self.y_scores.extend(scores)
        if inference_times:
            self.inference_times.extend(inference_times)
    
    def confusion_matrix(self) -> np.ndarray:
        """혼동 행렬 계산"""
        n_classes = len(self.class_names)
        cm = np.zeros((n_classes, n_classes), dtype=int)
        for t, p in zip(self.y_true, self.y_pred):
            if 0 <= t < n_classes and 0 <= p < n_classes:
                cm[t][p] += 1
        return cm
    
    def accuracy(self) -> float:
        """정확도"""
        if len(self.y_true) == 0:
            return 0.0
        correct = sum(1 for t, p in zip(self.y_true, self.y_pred) if t == p)
        return correct / len(self.y_true)
    
    def precision_recall_f1(self, average: str = "macro") -> Dict[str, float]:
        """Precision, Recall, F1-Score 계산"""
        n_classes = len(self.class_names)
        cm = self.confusion_matrix()
        
        precisions = []
        recalls = []
        f1s = []
        supports = []
        
        for i in range(n_classes):
            tp = cm[i][i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            support = cm[i, :].sum()
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)
            supports.append(support)
        
        if average == "macro":
            return {
                "precision": np.mean(precisions),
                "recall": np.mean(recalls),
                "f1_score": np.mean(f1s)
            }
        elif average == "weighted":
            total = sum(supports)
            if total == 0:
                return {"precision": 0, "recall": 0, "f1_score": 0}
            weights = [s / total for s in supports]
            return {
                "precision": sum(p * w for p, w in zip(precisions, weights)),
                "recall": sum(r * w for r, w in zip(recalls, weights)),
                "f1_score": sum(f * w for f, w in zip(f1s, weights))
            }
        else:  # per-class
            return {
                "per_class": {
                    self.class_names[i]: {
                        "precision": precisions[i],
                        "recall": recalls[i],
                        "f1_score": f1s[i],
                        "support": supports[i]
                    }
                    for i in range(n_classes)
                }
            }
    
    def binary_metrics(self, positive_classes: List[int] = None) -> Dict[str, float]:
        """이진 분류 지표 (양품 vs 불량)
        
        Args:
            positive_classes: 불량으로 간주할 클래스 인덱스 리스트 (기본: good=0 외 전부)
        """
        if positive_classes is None:
            positive_classes = list(range(1, len(self.class_names)))
        
        tp = fn = fp = tn = 0
        for t, p in zip(self.y_true, self.y_pred):
            is_pos_true = t in positive_classes
            is_pos_pred = p in positive_classes
            
            if is_pos_true and is_pos_pred:
                tp += 1
            elif is_pos_true and not is_pos_pred:
                fn += 1
            elif not is_pos_true and is_pos_pred:
                fp += 1
            else:
                tn += 1
        
        total = tp + tn + fp + fn
        accuracy = (tp + tn) / total if total > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "specificity": specificity,
            "false_negative_rate": 1 - recall,
            "false_positive_rate": 1 - specificity,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn
        }
    
    def inference_stats(self) -> Dict[str, float]:
        """추론 시간 통계"""
        if not self.inference_times:
            return {}
        
        times = np.array(self.inference_times)
        return {
            "mean_ms": float(np.mean(times)),
            "std_ms": float(np.std(times)),
            "min_ms": float(np.min(times)),
            "max_ms": float(np.max(times)),
            "p50_ms": float(np.percentile(times, 50)),
            "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)),
            "throughput_fps": 1000.0 / np.mean(times) if np.mean(times) > 0 else 0
        }
    
    def full_report(self) -> Dict[str, any]:
        """전체 성능 보고서"""
        return {
            "total_samples": len(self.y_true),
            "accuracy": self.accuracy(),
            "macro_metrics": self.precision_recall_f1("macro"),
            "weighted_metrics": self.precision_recall_f1("weighted"),
            "per_class_metrics": self.precision_recall_f1("per_class"),
            "binary_metrics": self.binary_metrics(),
            "confusion_matrix": self.confusion_matrix().tolist(),
            "class_names": self.class_names,
            "inference_stats": self.inference_stats()
        }
    
    def print_report(self):
        """성능 보고서 출력"""
        report = self.full_report()
        
        print("\n" + "=" * 70)
        print("                    MODEL PERFORMANCE REPORT")
        print("=" * 70)
        
        print(f"\nTotal Samples: {report['total_samples']}")
        print(f"Overall Accuracy: {report['accuracy']:.4f}")
        
        # 이진 분류 지표
        bm = report['binary_metrics']
        print(f"\n--- Binary Classification (Good vs Defect) ---")
        print(f"  Precision  : {bm['precision']:.4f}")
        print(f"  Recall     : {bm['recall']:.4f}  (FN Rate: {bm['false_negative_rate']:.4f})")
        print(f"  F1 Score   : {bm['f1_score']:.4f}")
        print(f"  Specificity: {bm['specificity']:.4f}  (FP Rate: {bm['false_positive_rate']:.4f})")
        print(f"  TP={bm['tp']}  TN={bm['tn']}  FP={bm['fp']}  FN={bm['fn']}")
        
        # 클래스별 지표
        pc = report['per_class_metrics']['per_class']
        print(f"\n--- Per-Class Metrics ---")
        print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
        print(f"  {'-'*52}")
        for cls_name, metrics in pc.items():
            print(f"  {cls_name:<12} {metrics['precision']:>10.4f} "
                  f"{metrics['recall']:>10.4f} {metrics['f1_score']:>10.4f} "
                  f"{metrics['support']:>10}")
        
        # 혼동 행렬
        cm = report['confusion_matrix']
        print(f"\n--- Confusion Matrix ---")
        header = "  " + " " * 12 + "  ".join(f"{n[:6]:>6}" for n in self.class_names)
        print(header)
        for i, row in enumerate(cm):
            print(f"  {self.class_names[i]:<12} " +
                  "  ".join(f"{v:>6}" for v in row))
        
        # 추론 시간
        if report['inference_stats']:
            ist = report['inference_stats']
            print(f"\n--- Inference Time ---")
            print(f"  Mean: {ist['mean_ms']:.2f}ms | P95: {ist['p95_ms']:.2f}ms | "
                  f"P99: {ist['p99_ms']:.2f}ms")
            print(f"  Throughput: {ist['throughput_fps']:.1f} FPS")
        
        print("\n" + "=" * 70)


if __name__ == "__main__":
    # 테스트
    calc = MetricsCalculator()
    
    # 시뮬레이션 데이터
    np.random.seed(42)
    n_samples = 200
    
    for _ in range(n_samples):
        true_class = np.random.choice(5, p=[0.7, 0.08, 0.07, 0.08, 0.07])
        # 90% 확률로 정답
        if np.random.random() < 0.90:
            pred_class = true_class
        else:
            pred_class = np.random.randint(0, 5)
        
        calc.update(
            y_true=true_class,
            y_pred=pred_class,
            inference_time_ms=np.random.normal(25, 5)
        )
    
    calc.print_report()
