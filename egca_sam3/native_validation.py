"""Native validation matcher retained for historical checkpoint selection."""

import inspect
from pathlib import Path

import numpy as np
import torch

from .common import METRICS, box_overlap, images, label_data
from .objective import fuse_scores, result_key


class NativeMetrics:
    """Match predictions at the original IoU thresholds and aggregate Ultralytics metrics."""

    @staticmethod
    def match_predictions(pred_cls, true_cls, iou):
        import numpy as np
        import torch
        thresholds = torch.arange(0.50, 0.96, 0.05)
        correct = np.zeros((pred_cls.shape[0], len(thresholds)), dtype=bool)
        if pred_cls.numel() == 0 or true_cls.numel() == 0:
            return torch.as_tensor(correct, dtype=torch.bool, device=pred_cls.device)
        iou_np = (iou * (true_cls[:, None] == pred_cls)).detach().cpu().numpy()
        for threshold_index, threshold in enumerate(thresholds.tolist()):
            matches = np.asarray(np.nonzero(iou_np >= threshold)).T
            if len(matches):
                if len(matches) > 1:
                    matches = matches[iou_np[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                    matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                    matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
                correct[matches[:, 1].astype(int), threshold_index] = True
        return torch.as_tensor(correct, dtype=torch.bool, device=pred_cls.device)

    @staticmethod
    def update_metrics(metrics, stat):
        if not hasattr(metrics, 'update_stats'):
            if not hasattr(metrics, '_cached_stats'):
                metrics._cached_stats = {
                    key: [] for key in ('tp', 'tp_m', 'conf', 'pred_cls', 'target_cls')}
            for key in metrics._cached_stats:
                metrics._cached_stats[key].append(stat[key])
        else:
            metrics.update_stats(stat)

    @staticmethod
    def finish_metrics(metrics, save_dir):
        import numpy as np
        if hasattr(metrics, '_cached_stats'):
            metrics.process(**{
                key: np.concatenate(value) for key, value in metrics._cached_stats.items()})
        else:
            kwargs = {}
            parameters = inspect.signature(metrics.process).parameters
            if 'save_dir' in parameters:
                kwargs['save_dir'] = save_dir
            if 'plot' in parameters:
                kwargs['plot'] = False
            metrics.process(**kwargs)


def mask_ious(gt_masks, masks):
    n = len(masks)
    out = np.zeros((len(gt_masks), n), np.float32)
    areas = np.asarray([np.count_nonzero(m) for m in masks], np.int64)
    for g, truth in enumerate(gt_masks):
        truth = np.asarray(truth, bool)
        ys, xs = np.nonzero(truth)
        if not len(xs):
            continue
        y1, y2, x1, x2 = ys.min(), ys.max()+1, xs.min(), xs.max()+1
        crop = truth[y1:y2, x1:x2]
        inter = np.asarray([np.count_nonzero(crop & m[y1:y2, x1:x2]) for m in masks], np.int64)
        out[g] = inter / np.maximum(len(xs) + areas - inter, 1)
    return out


def pack_stats(boxes, conf, classes, masks, gt_boxes, gt_masks, gt_classes, index, name):
    return dict(box_iou=box_overlap(boxes, gt_boxes)[0].T,
                mask_iou=mask_ious(gt_masks, masks), conf=np.asarray(conf, np.float32),
                pred_cls=np.asarray(classes, np.int64), target_cls=np.asarray(gt_classes, np.int64),
                gt_areas=np.asarray([np.count_nonzero(m) for m in gt_masks], np.int64),
                gt_boxes=np.asarray(gt_boxes, np.float32).reshape(-1, 4),
                index=index, name=name)


def metric(rows, score_arrays, output):
    from ultralytics.utils.metrics import SegmentMetrics
    m = SegmentMetrics(names={0: 'tree'})
    for row, score in zip(rows, score_arrays):
        order = np.argsort(-score, kind='stable')
        pc = row['pred_cls'][order]
        gc = row['target_cls']
        stat = dict(tp=NativeMetrics.match_predictions(torch.as_tensor(pc), torch.as_tensor(gc),
                      torch.from_numpy(row['box_iou'][:, order])).numpy(),
                    tp_m=NativeMetrics.match_predictions(torch.as_tensor(pc), torch.as_tensor(gc),
                      torch.from_numpy(row['mask_iou'][:, order])).numpy(),
                    conf=score[order], pred_cls=pc.astype(np.float32), target_cls=gc.astype(np.float32),
                    target_img=np.full(len(gc), row['index'], np.int64),
                    image_name=row['name'], im_name=row['name'])
        NativeMetrics.update_metrics(m, stat)
    Path(output).mkdir(parents=True, exist_ok=True)
    NativeMetrics.finish_metrics(m, Path(output))
    values = [float(v) for v in m.mean_results()]
    if len(values) != 8 or not np.isfinite(values).all():
        raise RuntimeError('Legacy evaluation did not return eight finite metrics')
    return dict(zip(METRICS, values))


def evaluate_native_cache(plan, work, cache):
    """Select the checkpoint using the original native-resolution validator."""
    rows, qualities = [], []
    for index, image in enumerate(images(plan['dataset'], 'val', plan.get('data_yaml'))):
        with np.load(cache / f'{index:05d}.npz', allow_pickle=False) as results:
            if results['image_name'].item() != image.name:
                raise RuntimeError('Validation cache does not match its image')
            height, width = int(results['height']), int(results['width'])
            masks = np.unpackbits(results['b100_bits'], axis=-1)[..., :width].astype(bool)
            gt_boxes, gt_masks, gt_classes = label_data(plan['dataset'], 'val', image, height, width)
            rows.append(pack_stats(results['boxes'], results['conf'], results['classes'], masks,
                                   gt_boxes, gt_masks, gt_classes, index, image.name))
            qualities.append(results['b100_quality'])
    confidence = [r['conf'] for r in rows]
    raw = metric(rows, confidence, work / 'metrics/val_mask_only')
    options = []
    for alpha in plan['alphas']:
        scores = [fuse_scores(c, q, alpha) for c, q in zip(confidence, qualities)]
        values = metric(rows, scores, work / 'metrics' / f'val_alpha_{alpha}')
        options.append(dict(alpha=alpha, **values))
    return max(options, key=result_key), raw
