"""Final EGCA-SAM3 ranking on native-resolution binary masks."""

import numpy as np


def mask_box_agreement(boxes, masks):
    """IoU of the image-clipped detector box and the tight mask box."""
    height, width = masks.shape[1:]
    columns = masks.any(axis=1)
    rows = masks.any(axis=2)
    tight = np.column_stack((columns.argmax(axis=1), rows.argmax(axis=1),
                             width - columns[:, ::-1].argmax(axis=1),
                             height - rows[:, ::-1].argmax(axis=1))).astype(np.float32)
    boxes = np.clip(boxes, np.zeros(4, np.float32), np.array([width, height, width, height], np.float32))
    overlap = np.maximum(np.minimum(boxes[:, 2:], tight[:, 2:]) -
                         np.maximum(boxes[:, :2], tight[:, :2]), 0).prod(axis=1)
    union = (np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1) +
             (tight[:, 2:] - tight[:, :2]).prod(axis=1) - overlap)
    return np.divide(overlap, union, out=np.zeros_like(overlap),
                     where=(union > 0) & rows.any(axis=1))


def final_scores(confidence, quality, boxes, masks):
    quality = np.maximum(np.clip(quality, 0, 1), 1e-6)
    return confidence * quality ** 2.5 * mask_box_agreement(boxes, masks)


def anchor_candidates(confidence, quality):
    anchor = confidence * np.maximum(np.clip(quality, 0, 1), 1e-6) ** .75
    eligible = np.flatnonzero(anchor > .001)
    return eligible[np.argsort(-anchor[eligible], kind="stable")][:300]


def predicted_count(ids, scores, quality_rejected, masks, threshold):
    nonempty = masks[ids].any(axis=(1, 2))
    return int(np.count_nonzero(~quality_rejected & nonempty & (scores[ids] >= threshold)))


def count_metrics(truth, predicted):
    truth = np.asarray(truth, np.float64)
    errors = np.asarray(predicted, np.float64) - truth
    squared_error = float(np.dot(errors, errors))
    deviations = truth - truth.mean()
    total_variation = float(np.dot(deviations, deviations))
    return dict(MAE=float(np.abs(errors).mean()),
                RMSE=float(np.sqrt(squared_error / len(truth))),
                R2=(1.0 - squared_error / total_variation if total_variation else None))
