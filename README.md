# EGCA-SAM3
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

All experiments use the same training and prediction code. Select the original native-resolution validator or the isolated Ultralytics validator with the `validation` setting. 
