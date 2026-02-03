"""
MediNet Core - Metrics Computation

Metrics calculation for classification, regression, and segmentation tasks.
"""

from typing import Dict, List, Any, Callable
import numpy as np

try:
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


# --- Custom segmentation metrics ---

def iou(preds: np.ndarray, targets: np.ndarray) -> float:
    """
    Intersection over Union (IoU) for segmentation.

    Args:
        preds: Binary predictions (numpy array)
        targets: Binary ground truth (numpy array)

    Returns:
        float: IoU score
    """
    preds = np.array(preds)
    targets = np.array(targets)

    # Ensure binary
    preds = (preds > 0.5).astype(np.float32)
    targets = (targets > 0.5).astype(np.float32)

    # Calculate intersection and union
    intersection = np.sum(preds * targets)
    union = np.sum(preds) + np.sum(targets) - intersection

    if union == 0:
        return 1.0 if intersection == 0 else 0.0

    return float(intersection / union)


def dice_score(preds: np.ndarray, targets: np.ndarray) -> float:
    """
    Dice Score (F1-score for segmentation).

    Args:
        preds: Binary predictions (numpy array)
        targets: Binary ground truth (numpy array)

    Returns:
        float: Dice score
    """
    preds = np.array(preds)
    targets = np.array(targets)

    preds = (preds > 0.5).astype(np.float32)
    targets = (targets > 0.5).astype(np.float32)

    intersection = np.sum(preds * targets)
    total = np.sum(preds) + np.sum(targets)

    if total == 0:
        return 1.0 if intersection == 0 else 0.0

    return float((2.0 * intersection) / total)


def pixel_accuracy(preds: np.ndarray, targets: np.ndarray) -> float:
    """
    Pixel Accuracy for segmentation.

    Args:
        preds: Binary predictions (numpy array)
        targets: Binary ground truth (numpy array)

    Returns:
        float: Pixel accuracy
    """
    preds = np.array(preds)
    targets = np.array(targets)

    preds = (preds > 0.5).astype(np.float32)
    targets = (targets > 0.5).astype(np.float32)

    correct_pixels = np.sum(preds == targets)
    total_pixels = preds.size

    return float(correct_pixels / total_pixels) if total_pixels > 0 else 0.0


def sensitivity(preds: np.ndarray, targets: np.ndarray) -> float:
    """
    Sensitivity (Recall) for segmentation.

    Args:
        preds: Binary predictions (numpy array)
        targets: Binary ground truth (numpy array)

    Returns:
        float: Sensitivity score
    """
    preds = np.array(preds)
    targets = np.array(targets)

    preds = (preds > 0.5).astype(np.float32)
    targets = (targets > 0.5).astype(np.float32)

    true_positives = np.sum(preds * targets)
    false_negatives = np.sum(targets) - true_positives

    if (true_positives + false_negatives) == 0:
        return 1.0 if true_positives == 0 else 0.0

    return float(true_positives / (true_positives + false_negatives))


def specificity(preds: np.ndarray, targets: np.ndarray) -> float:
    """
    Specificity for segmentation.

    Args:
        preds: Binary predictions (numpy array)
        targets: Binary ground truth (numpy array)

    Returns:
        float: Specificity score
    """
    preds = np.array(preds)
    targets = np.array(targets)

    preds = (preds > 0.5).astype(np.float32)
    targets = (targets > 0.5).astype(np.float32)

    true_negatives = np.sum((1 - preds) * (1 - targets))
    false_positives = np.sum(preds) - np.sum(preds * targets)

    if (true_negatives + false_positives) == 0:
        return 1.0 if true_negatives == 0 else 0.0

    return float(true_negatives / (true_negatives + false_positives))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error"""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# Metrics registry
METRICS: Dict[str, Dict[str, Callable]] = {
    "binary_classification": {},
    "regression": {},
    "segmentation": {
        "iou": iou,
        "dice_score": dice_score,
        "pixel_accuracy": pixel_accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
    },
}

# Add sklearn metrics if available
if SKLEARN_AVAILABLE:
    METRICS["binary_classification"] = {
        "accuracy": accuracy_score,
        "f1": f1_score,
        "precision": precision_score,
        "recall": recall_score,
    }
    METRICS["regression"] = {
        "mae": mean_absolute_error,
        "rmse": _rmse,
        "r2": r2_score,
    }


def compute_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    metrics_list: List[str],
    problem_type: str,
) -> Dict[str, Any]:
    """
    Compute multiple metrics for a specific problem type.

    Args:
        preds: Model predictions
        targets: Ground truth values
        metrics_list: List of metric names to compute
        problem_type: Type of problem ('binary_classification', 'regression', 'segmentation')

    Returns:
        dict: Dictionary with metric results
    """
    results = {}
    available_metrics = METRICS.get(problem_type, {})

    for metric in metrics_list:
        func = available_metrics.get(metric)
        if func:
            try:
                # For sklearn metrics, order is (y_true, y_pred)
                # For custom segmentation metrics, order is (preds, targets)
                if problem_type in ["binary_classification", "regression"]:
                    results[metric] = func(targets, preds)
                else:
                    results[metric] = func(preds, targets)
            except Exception as e:
                results[metric] = f"error: {str(e)}"
        else:
            results[metric] = "not_applicable"

    return results


def get_available_metrics(problem_type: str) -> List[str]:
    """Get list of available metrics for a problem type"""
    return list(METRICS.get(problem_type, {}).keys())
