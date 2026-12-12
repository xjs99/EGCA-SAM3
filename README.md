# EGCA-SAM3

**Error-Guided Decoder Adaptation for Urban Tree Crown Extraction**

EGCA-SAM3 adapts the interactive SAM3 mask decoder to the errors encountered with real detector-generated box prompts. The original SAM3 predictions identify difficult foreground and background candidates. Mixed sampling combines these candidates with regular ones. Mask and mask-quality supervision update the decoder and its existing quality head while the image and prompt encoders remain frozen.

## Code

| Path | Role |
| --- | --- |
| `egca_sam3/training.py` | Candidate mining, sampling and decoder adaptation |
| `egca_sam3/adapter.py` | Differentiable SAM3 box-prompt path and segmentation loss |
| `egca_sam3/predict.py`, `scoring.py`, `evaluation.py` | Final prediction, instance ranking, segmentation and counting metrics |
| `configs/experiments.yaml` | Data paths, validation backends and counting thresholds for all experiments |

All experiments use the same training and prediction code. Select the original native-resolution validator or the isolated Ultralytics validator with the `validation` setting. The supplied configurations use native validation for CUCI and isolated Ultralytics evaluation for ITCD Urban and Residential Area, matching their checkpoint selection in the paper.

## Environments

The paper used Linux, Python 3.10, PyTorch 2.5.1 with CUDA 12.1 for training and prediction, Ultralytics 8.4.33 for the interactive SAM3 path, and Ultralytics 8.4.100 in a separate evaluation process. Create two environments from the repository root. The PyTorch installation commands below target Linux.

```bash
python3.10 -m venv .venv-train
.venv-train/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.venv-train/bin/python -m pip install -r requirements-training.txt

python3.10 -m venv .venv-eval
.venv-eval/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.venv-eval/bin/python -m pip install -r requirements-evaluation.txt
export EGCA_EVAL_PYTHON="$PWD/.venv-eval/bin/python"
```

Supply a trusted SAM3 base checkpoint and one trained single-class YOLOv8m detector for each dataset. The repository contains source code and example configurations. Obtain images, annotations and weights separately. The expected directory layout is `images/{train,val,test}` and `labels/{train,val,test}`, with matching basenames and class-0 YOLO polygon labels. For Residential Area, place a copy of `configs/residential.yaml` inside the dataset root. Its test split combines `test_residential` and `test_park`, with matching label directories.

## Training

Edit `configs/experiments.yaml` to point to your datasets and weights. Relative paths are resolved from the configuration file. Use the same command for any experiment listed in that file.

```bash
experiment=cuci  # cuci, itcd, or residential
seed=42
run="runs/${experiment}_${seed}"
.venv-train/bin/python -m egca_sam3 train --experiment "$experiment" --seed "$seed" --output "$run"
```

Checkpoints are saved under `checkpoints/` in the output directory. Use seeds 0 and 123 for the additional CUCI repeats. All three experiments use a maximum of 40 epochs, validation every two epochs, and early stopping after ten epochs without improvement. The per-image sampling budget is 32 prompts with up to four background prompts. The hard foreground and background priority fractions are 0.25 and 0.50, respectively.

## Final prediction and evaluation

Use the full adapted decoder checkpoint and the final instance score `s = c × clip(q, 10⁻⁶, 1)^2.5 × G`. Here `c` is the detector confidence, `q` is the decoder's mask-quality prediction, and `G` is the IoU between the image-clipped detector box and the tight box of its predicted mask. The historical validation ranking and the final paper ranking are implemented at their respective stages.

```bash
.venv-train/bin/python -m egca_sam3 predict --experiment "$experiment" --seed "$seed" \
  --decoder "$run/checkpoints/best.pt" --output "${run}_test"
```

The evaluator writes `official_metrics.json` and `per_image_counts.csv` under the output's `evaluation/` directory. It uses the configured count threshold. The supplied thresholds are 0.10 for CUCI and 0.05 for ITCD Urban and Residential Area. Residential and park predictions are pooled for the combined Residential Area result.

Use `--predict-only` to save the prediction cache without evaluating it. Evaluate a saved cache from the same repository root with the following command.

```bash
.venv-eval/bin/python -m egca_sam3 evaluate --spec "${run}_test/evaluation/evaluation_spec.json"
```

Run `.venv-train/bin/python -m egca_sam3 self-test` to check sampling and the joint objective. Full experiment reproduction requires the original splits and matching model checkpoints.

## License and dependencies

The EGCA-SAM3 source code is licensed under GNU AGPL-3.0. See [LICENSE](LICENSE).
Ultralytics, SAM3 and PyTorch are separate upstream projects with their own terms. This repository contains no datasets or model checkpoints.
