from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class BinaryMetrics:
    accuracy: float
    balanced_accuracy: float
    roc_auc: Optional[float]

    def to_dict(self) -> Dict[str, float]:
        d: Dict[str, float] = {
            "accuracy": float(self.accuracy),
            "balanced_accuracy": float(self.balanced_accuracy),
        }
        if self.roc_auc is not None:
            d["roc_auc"] = float(self.roc_auc)
        return d


def compute_binary_metrics(y_true, y_pred, y_score=None) -> BinaryMetrics:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    auc = None
    if y_score is not None:
        try:
            auc = roc_auc_score(y_true, y_score)
        except Exception:
            auc = None
    return BinaryMetrics(accuracy=acc, balanced_accuracy=bacc, roc_auc=auc)

