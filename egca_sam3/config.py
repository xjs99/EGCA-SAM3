"""Resolve experiment inputs relative to the experiment configuration file."""

import math
from pathlib import Path

import yaml


def load_plan(config, name, seed, device, epochs):
    config = Path(config).resolve()
    profiles = yaml.safe_load(config.read_text(encoding="utf-8-sig"))
    try:
        profile = profiles[name]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Experiment {name!r} is missing from {config}") from exc
    threshold = float(profile["count_threshold"])
    validation = profile.get("validation", "official")
    if validation not in ("official", "native"):
        raise ValueError("Validation must be official or native")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Count threshold must be in [0, 1]")

    paths = {key: str((config.parent / profile[key]).resolve())
             for key in ("dataset", "yolo", "sam")}
    plan = dict(name=name, **paths, seed=seed, device=device, epochs=epochs, patience=10,
                val_interval=2, lr=1e-5, weight_decay=.01, prompt_batch=4, train_cap=32,
                backgrounds=4, background_weight=.25, quality_weight=.1, hard_fraction=.5,
                perturb_probability=0., augmentation="none", match_iou=.3, identity_gap=.05,
                sam_imgsz=1036, sam_conf=.25, yolo_imgsz=640, yolo_conf=.001,
                nms=.5, max_det=300, amp="off", alphas=[0., .25, .5],
                validation=validation, count_threshold=threshold)
    if profile.get("data_yaml"):
        data_yaml = (config.parent / profile["data_yaml"]).resolve()
        if data_yaml.parent != Path(plan["dataset"]):
            raise ValueError("Split YAML must be inside the dataset directory")
        if data_yaml.is_file():
            splits = yaml.safe_load(data_yaml.read_text(encoding="utf-8-sig"))
            if splits.get("path") or splits.get("train") != "images/train" or splits.get("val") != "images/val":
                raise ValueError("Split YAML must use dataset-local images/train and images/val paths")
        plan["data_yaml"] = str(data_yaml)
    return plan
