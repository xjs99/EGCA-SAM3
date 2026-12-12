"""Training data, identity matching, and reproducibility helpers."""
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from .labels import load_training_gt

METRICS = ('Box_Precision', 'Box_Recall', 'Box_mAP50', 'Box_mAP50_95',
           'Mask_Precision', 'Mask_Recall', 'Mask_mAP50', 'Mask_mAP50_95')
POLICY = 'D-sam3-unified-official84100-v2'


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def save_pt(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.pt')
    # Only the temporary file owned by this write; never remove an existing final model.
    if tmp.exists(): tmp.unlink()
    def tensor_bytes(item):
        if torch.is_tensor(item): return item.numel()*item.element_size()
        if isinstance(item,dict): return sum(tensor_bytes(x) for x in item.values())
        if isinstance(item,(list,tuple)): return sum(tensor_bytes(x) for x in item)
        if isinstance(item,np.ndarray): return item.nbytes
        return 0
    needed=tensor_bytes(value)+16*1024**2
    free=shutil.disk_usage(path.parent).free
    if free<needed:
        raise RuntimeError(f'Disk space insufficient for {path}: free={free/2**20:.1f} MiB, '
                           f'estimated required={needed/2**20:.1f} MiB. '
                           'Free space or use another output directory; image features are not stored on disk.')
    try:
        torch.save(value,tmp);tmp.replace(path)
    except Exception as exc:
        raise RuntimeError(f'Cannot write {path}; check disk space/quota/inodes. '
                           'The incomplete temporary file has been removed.') from exc
    finally:
        if tmp.exists():tmp.unlink()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def seed(value):
    random.seed(value); np.random.seed(value); torch.manual_seed(value)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(value)


def images(dataset, split, data_yaml=None):
    folder = Path(dataset)/'images'/split
    folders=[folder]
    if data_yaml:
        import yaml
        config=yaml.safe_load(Path(data_yaml).read_text(encoding='utf-8-sig'))
        base=Path(dataset).resolve();parts=config[split]
        if isinstance(parts,str):parts=[parts]
        folders=[(base/part).resolve() for part in parts]
    if any(not directory.is_dir() for directory in folders):raise FileNotFoundError(f'Missing image directory: {folders}')
    paths = sorted(p for directory in folders for p in (directory.rglob('*') if data_yaml else directory.iterdir()) if p.is_file() and p.suffix.lower() in
                   {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'})
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise RuntimeError(f'Empty split or duplicate stems: {folder}')
    return paths


def label_data(dataset, split, image, h, w):
    path = Path(dataset)/'labels'/split/(image.stem+'.txt')
    if not path.is_file(): raise FileNotFoundError(path)
    for i, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip(): continue
        v = np.asarray([float(x) for x in line.split()])
        if len(v)<7 or (len(v)-1)%2 or not np.isfinite(v).all() or v[0]!=0:
            raise ValueError(f'{path}:{i}: expected class 0 and normalized polygon')
        # Existing evaluator clips normalized boundary-crossing polygons.
        # Grossly pixel-scale coordinates must not be silently interpreted as normalized.
        if np.max(np.abs(v[1:])) > 2:
            raise ValueError(f'{path}:{i}: coordinates do not look normalized')
    masks, boxes, classes = load_training_gt(path, w, h)
    return np.asarray(boxes, np.float32).reshape(-1,4), masks, np.asarray(classes,np.int64)


def box_overlap(pred, gt):
    pred = np.asarray(pred,np.float32).reshape(-1,4); gt=np.asarray(gt,np.float32).reshape(-1,4)
    inter = np.maximum(np.minimum(pred[:,None,2:],gt[None,:,2:])-
                       np.maximum(pred[:,None,:2],gt[None,:,:2]),0).prod(-1)
    pa=np.maximum(pred[:,2:]-pred[:,:2],0).prod(-1)
    ga=np.maximum(gt[:,2:]-gt[:,:2],0).prod(-1)
    return inter/np.maximum(pa[:,None]+ga[None]-inter,1e-9), inter/np.maximum(ga[None],1e-9)


def identities(boxes, gt, positive=.30, gap=.05):
    """Independent candidate identity; duplicates stay positive, ambiguity ignored.

    -2 ignored, -1 definite background, >=0 target GT index.
    GT supervision never changes detector candidate membership.
    """
    result=np.full(len(boxes),-2,np.int64)
    if not len(gt): return np.full(len(boxes),-1,np.int64)
    iou,coverage=box_overlap(boxes,gt)
    for i,row in enumerate(iou):
        order=np.argsort(row)[::-1]; best=int(order[0]); second=float(row[order[1]]) if len(order)>1 else 0.
        if row[best]>=positive and row[best]-second>=gap: result[i]=best
        elif row.max()<=.05 and coverage[i].max()<=.10:
            # A zero-area GT box can still have a one-pixel raster mask. Never
            # supervise a containing detector box as background merely because
            # box IoU/coverage vanish. Preserve these annotations in evaluation.
            degenerate=np.any(gt[:,2:]<=gt[:,:2],axis=1)
            points=(gt[:,:2]+gt[:,2:])/2
            contains=np.all((points>=boxes[i,:2]) & (points<=boxes[i,2:]),axis=1)
            if not np.any(degenerate & contains):result[i]=-1
    return result








def elapsed(seconds):
    seconds=max(0,int(seconds));return f'{seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}'


class Timer:
    def __init__(self,total,label): self.total=total;self.label=label;self.started=time.perf_counter();self.times=[]
    def report(self,index,start,extra=''):
        self.times.append(time.perf_counter()-start)
        mean=float(np.mean((self.times[1:] or self.times)[-10:]))
        eta=mean*(self.total-index)
        print(f'[{self.label}] {index}/{self.total} time={elapsed(self.times[-1])} ETA={elapsed(eta)} {extra}',flush=True)
        return {'unit_seconds':self.times[-1],'eta_seconds':eta,'elapsed_seconds':time.perf_counter()-self.started}


def detection(model,image,plan):
    result=model.predict(source=str(image),conf=plan['yolo_conf'],iou=plan['nms'],
                         imgsz=plan['yolo_imgsz'],max_det=plan['max_det'],
                         device=plan['device'],verbose=False)[0]
    return (result.boxes.xyxy.detach().cpu().numpy().astype(np.float32),
            result.boxes.conf.detach().cpu().numpy().astype(np.float32),
            result.boxes.cls.detach().cpu().numpy().astype(np.int64))
