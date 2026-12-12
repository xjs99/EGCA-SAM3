"""Generate paper-format predictions from a detector and an adapted SAM3 decoder."""

from pathlib import Path

import numpy as np
import torch

from .adapter import DecoderAdapter
from .common import detection, fingerprint, images, sha
from .inference import official, save_spec
from .training import npz_save


def predict_split(plan, checkpoint_path, output, split, predict_only=False):
    from ultralytics import YOLO

    if output.exists():
        raise ValueError("Choose a new output directory")
    root = Path(plan["dataset"])
    data_yaml = plan.get("data_yaml")
    identity = {name: sha(filename) for name, filename in
                (("sam", plan["sam"]), ("detector", plan["yolo"]), ("decoder", checkpoint_path))}
    signature = fingerprint(dict(weights=identity, split=split, plan=plan))
    paths = images(root, split, data_yaml)
    detector = YOLO(plan["yolo"])
    adapter = DecoderAdapter(plan)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    adapter.restore(checkpoint["decoder"])
    cache = output / "predictions"
    cache.mkdir(parents=True)
    with torch.no_grad():
        for index, image in enumerate(paths):
            boxes, conf, classes = detection(detector, image, plan)
            features = adapter.extract(image)
            height, width = features["height"], features["width"]
            masks, quality = adapter.predict_details(features, boxes, raw=True)
            bits = (np.packbits(np.asarray(masks, bool), axis=-1) if masks
                    else np.zeros((0, height, (width + 7) // 8), np.uint8))
            npz_save(cache / f"{index:05d}.npz", signature=np.asarray(signature),
                     image_name=np.asarray(image.name), height=np.asarray(height), width=np.asarray(width),
                     boxes=boxes, conf=conf, classes=classes,
                     b100_bits=bits, b100_quality=np.asarray(quality, np.float32))
            print(f"[{plan['name']} {split}] {index + 1}/{len(paths)} {image.name}", flush=True)
    del detector, adapter
    torch.cuda.empty_cache()

    setting = dict(mask_key="b100_bits", score_key="b100_quality", gate_key="b100_quality",
                   alpha=2.5, threshold=0., geometry_scoring=True)
    spec = dict(name=plan["name"], seed=plan["seed"], split=split, dataset=str(root),
                nms=plan["nms"], cache=str(cache), expected_signature=signature,
                output=str(output / "evaluation"), scenarios={"EGCA-SAM3": setting},
                data_yaml=data_yaml, count_threshold=plan["count_threshold"],
                selection="Fixed paper scoring and validation-selected counting threshold",
                weights_sha256=identity)
    if predict_only:
        print(f"Saved evaluation configuration: {save_spec(spec)}", flush=True)
    else:
        official(spec)
