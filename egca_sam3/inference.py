"""Launch metric evaluation in the separate Ultralytics environment."""

import json
import os
from pathlib import Path
import subprocess
import sys


def save_spec(spec):
    output = Path(spec["output"])
    output.mkdir(parents=True, exist_ok=True)
    spec_path = output / "evaluation_spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    return spec_path


def official(spec):
    spec_path = save_spec(spec)
    evaluator = os.environ.get("EGCA_EVAL_PYTHON", sys.executable)
    subprocess.run([evaluator, "-u", "-m", "egca_sam3.evaluation",
                    "--spec", str(spec_path)], check=True)
    return json.loads(spec_path.with_name("official_metrics.json").read_text(encoding="utf-8"))


def scenarios(alpha):
    def scenario(token, power):
        return dict(mask_key=f"{token}_bits", gate_key=f"{token}_quality",
                    score_key=f"{token}_quality", alpha=power, threshold=.25)

    return dict(baseline=scenario("b000", 0.0), D=scenario("b100", alpha))
