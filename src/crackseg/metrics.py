"""Binary segmentation metrics used in the paper's evaluation."""

from __future__ import annotations

import torch
from torch import Tensor


def _probabilities(predictions: Tensor, from_logits: bool) -> Tensor:
    if from_logits:
        return torch.sigmoid(predictions)
    return predictions


def _flatten_binary(
    predictions: Tensor,
    targets: Tensor,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
) -> tuple[Tensor, Tensor]:
    if predictions.shape != targets.shape:
        raise ValueError(
            "predictions and targets must have the same shape, "
            f"got {predictions.shape} and {targets.shape}"
        )
    scores = _probabilities(predictions, from_logits)
    return (scores >= threshold).reshape(-1), targets.reshape(-1) >= 0.5


def dice(
    predictions: Tensor,
    targets: Tensor,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
    eps: float = 1e-7,
) -> Tensor:
    """Return the global binary Dice coefficient."""
    predicted, expected = _flatten_binary(
        predictions,
        targets,
        threshold=threshold,
        from_logits=from_logits,
    )
    intersection = torch.sum(predicted & expected)
    denominator = torch.sum(predicted) + torch.sum(expected)
    return (2 * intersection + eps) / (denominator + eps)


def iou(
    predictions: Tensor,
    targets: Tensor,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
    eps: float = 1e-7,
) -> Tensor:
    """Return the global binary intersection-over-union score."""
    predicted, expected = _flatten_binary(
        predictions,
        targets,
        threshold=threshold,
        from_logits=from_logits,
    )
    intersection = torch.sum(predicted & expected)
    union = torch.sum(predicted | expected)
    return (intersection + eps) / (union + eps)


def class_iou(
    predictions: Tensor,
    targets: Tensor,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
    eps: float = 1e-7,
) -> Tensor:
    """Return IoU for non-crack and crack classes as a two-element tensor."""
    predicted, expected = _flatten_binary(
        predictions,
        targets,
        threshold=threshold,
        from_logits=from_logits,
    )
    scores = []
    for value in (False, True):
        predicted_class = predicted == value
        expected_class = expected == value
        intersection = torch.sum(predicted_class & expected_class)
        union = torch.sum(predicted_class | expected_class)
        scores.append((intersection + eps) / (union + eps))
    return torch.stack(scores)


def f1_iou(
    predictions: Tensor,
    targets: Tensor,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
    eps: float = 1e-7,
) -> Tensor:
    """Harmonic mean of crack and non-crack IoU."""
    scores = class_iou(
        predictions,
        targets,
        threshold=threshold,
        from_logits=from_logits,
        eps=eps,
    )
    denominator = scores.sum()
    return (2 * scores.prod() + eps) / (denominator + eps)


def average_iou(
    predictions: Tensor,
    targets: Tensor,
    *,
    thresholds: Tensor | None = None,
    from_logits: bool = False,
) -> Tensor:
    """Mean IoU over evenly spaced thresholds in [0.05, 0.95]."""
    if thresholds is None:
        thresholds = torch.linspace(0.05, 0.95, steps=19)
    scores = [
        iou(
            predictions,
            targets,
            threshold=float(threshold),
            from_logits=from_logits,
        )
        for threshold in thresholds
    ]
    return torch.stack(scores).mean()


def optimal_dataset_scale(
    predictions: Tensor,
    targets: Tensor,
    *,
    thresholds: Tensor | None = None,
    from_logits: bool = False,
) -> tuple[Tensor, Tensor]:
    """Return the best global F1 score and the threshold that produced it."""
    if thresholds is None:
        thresholds = torch.linspace(0.05, 0.95, steps=19)

    f1_scores = []
    for threshold in thresholds:
        predicted, expected = _flatten_binary(
            predictions,
            targets,
            threshold=float(threshold),
            from_logits=from_logits,
        )
        true_positive = torch.sum(predicted & expected)
        false_positive = torch.sum(predicted & ~expected)
        false_negative = torch.sum(~predicted & expected)
        denominator = 2 * true_positive + false_positive + false_negative
        f1_scores.append(2 * true_positive / denominator.clamp_min(1))

    stacked = torch.stack(f1_scores)
    best_index = int(torch.argmax(stacked))
    return stacked[best_index], thresholds[best_index]
