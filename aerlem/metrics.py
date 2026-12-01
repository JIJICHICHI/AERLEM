from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve


def compute_metrics(labels, probabilities):
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    predictions = probabilities.argmax(1)
    result = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "macro_auroc": float(roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")),
    }
    tprs = []
    for class_id, name in enumerate(("HH", "HA", "AH", "AA")):
        binary = (labels == class_id).astype(int)
        fpr, tpr, _ = roc_curve(binary, probabilities[:, class_id])
        value = float(tpr[fpr <= 0.01].max()) if np.any(fpr <= 0.01) else 0.0
        result[f"{name}_tpr_at_1pct_fpr"] = value
        tprs.append(value)
    result["avg_tpr_at_1pct_fpr"] = float(np.mean(tprs))
    result["selection_metric"] = 0.5 * (tprs[1] + tprs[2])
    return result
