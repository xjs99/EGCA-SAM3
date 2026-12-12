"""Final D: real-error sampling and existing decoder quality supervision."""
import numpy as np
import torch
from torch.nn import functional as F
from .adapter import segmentation_loss


def quality_target(logits, targets, mask_threshold=0.0):
    with torch.no_grad():
        pred = logits.detach() > mask_threshold
        truth = targets > .5
        inter = (pred & truth).flatten(1).sum(1).float()
        union = (pred | truth).flatten(1).sum(1).float()
        # Empty-background predictions are not a valid tree instance: target 0.
        positive = truth.flatten(1).any(1)
        return torch.where(positive, inter / union.clamp_min(1), torch.zeros_like(inter))


def loss(logits, scores, targets, plan, variant, mask_threshold=0.0):
    mask_loss = segmentation_loss(logits.float(), targets.float(), plan['background_weight'])
    q_target = quality_target(logits, targets, mask_threshold)
    # SAM's existing IoU head can already contain sigmoid. Never apply it twice.
    # Do not clamp here: out-of-range predictions must retain a correcting gradient.
    q_loss = F.smooth_l1_loss(scores[:, 0].float(), q_target, reduction='none')
    positive = targets.flatten(1).sum(1) > 0
    weights = torch.where(positive, 1., plan['background_weight'])
    q_loss = (q_loss * weights).sum() / weights.sum().clamp_min(1e-6)
    assert variant == 'D', 'Only the final D method is supported'
    total = mask_loss + plan['quality_weight'] * q_loss
    return total, dict(mask_loss=float(mask_loss.detach()), quality_loss=float(q_loss.detach()),
                      target_quality=float(q_target.mean()))


def _draw(pool, count, rng):
    pool = np.asarray(pool, np.int64)
    return rng.choice(pool, min(count, len(pool)), replace=False) if len(pool) else pool


def _mixed(pool, hard, count, fraction, rng):
    """Fixed count, without replacement, prioritizing hard + non-hard ordinary examples."""
    pool = np.asarray(pool, np.int64)
    hard = np.intersect1d(pool, np.asarray(hard, np.int64))
    count = min(count, len(pool))
    take = _draw(hard, int(round(count * fraction)), rng)
    ordinary = np.setdiff1d(pool, hard)
    take = np.concatenate((take, _draw(ordinary, count - len(take), rng)))
    remaining = np.setdiff1d(pool, take)
    return np.concatenate((take, _draw(remaining, count - len(take), rng)))


def sample(ids, conf, baseline_iou, baseline_area, cap, backgrounds, rng, variant, hard_fraction=.5):
    ids = np.asarray(ids)
    positives = np.flatnonzero(ids >= 0)
    bg = np.flatnonzero(ids == -1)
    nbg = min(backgrounds, len(bg))
    npos = min(cap - nbg, len(positives))
    if variant != 'D': raise ValueError('Only D is supported')
    pos = _mixed(positives, positives[baseline_iou[positives] < .5], npos, .25, rng)
    # Nonempty background outputs are actual baseline SAM errors. Among them,
    # use the same detector top-score pool limit as the old background sampler.
    false_bg = bg[baseline_area[bg] > 0]
    hard_bg = false_bg[np.argsort(-conf[false_bg], kind='stable')][:max(backgrounds * 4, backgrounds)]
    neg = _mixed(bg, hard_bg, nbg, hard_fraction, rng)
    chosen = rng.permutation(np.concatenate((pos, neg))).astype(np.int64)
    if len(np.unique(chosen)) != len(chosen) or np.any(ids[chosen] < -1):
        raise RuntimeError('Sampling violated duplicate/ambiguous-candidate guard')
    return chosen


def fuse_scores(conf, quality, alpha):
    conf = np.asarray(conf, np.float32)
    quality = np.asarray(quality, np.float32)
    if not np.isfinite(conf).all() or not np.isfinite(quality).all():
        raise ValueError('Nonfinite inference confidence')
    if alpha == 0:
        return conf.copy()  # Exact baseline identity, not an epsilon approximation.
    return conf * np.maximum(np.clip(quality, 0, 1), 1e-6) ** float(alpha)


def result_key(row):
    return row['Mask_mAP50'], row['Mask_mAP50_95']
