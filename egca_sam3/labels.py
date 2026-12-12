"""Native training targets. This module computes no evaluation metrics."""
from pathlib import Path
import cv2
import numpy as np

def load_training_gt(label_path, width, height):
    gt_masks, gt_boxes, gt_classes = [], [], []
    for line in Path(label_path).read_text(encoding='utf-8-sig').splitlines():
        values=line.strip().split()
        if not values:continue
        points=np.asarray(values[1:],dtype=np.float32).reshape(-1,2)
        points[:,0]=np.clip(points[:,0]*width,0,width-1)
        points[:,1]=np.clip(points[:,1]*height,0,height-1)
        box=np.asarray([points[:,0].min(),points[:,1].min(),points[:,0].max(),points[:,1].max()],np.float32)
        mask=np.zeros((height,width),np.uint8)
        cv2.fillPoly(mask,[np.rint(points).astype(np.int32)],1)
        if mask.any():
            gt_masks.append(mask.astype(bool));gt_boxes.append(box);gt_classes.append(int(values[0]))
    return gt_masks,gt_boxes,gt_classes
