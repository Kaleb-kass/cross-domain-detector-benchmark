"""E5: measure per-image latency of trained models on this machine's GPU.

For every E1 run with seed 0, the best checkpoint predicts N test images one at a time (batch 1) after a
warm-up, in FP32 and FP16. Ultralytics reports pre-processing, inference and post-processing time per
image; we store the medians in results/latency.csv.

Usage:
    python scripts/benchmark_latency.py              # all E1 seed-0 runs
    python scripts/benchmark_latency.py --n 200      # more images per measurement
"""

import argparse
import csv
import statistics
from pathlib import Path

import torch

from run_experiments import ROOT, YAMLS, load_model

RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "latency.csv"
FIELDS = ["run_id", "dataset", "model", "precision", "pre_ms", "inference_ms", "post_ms", "total_ms", "fps",
          "images", "gpu"]


def test_images(dataset, n):
    import yaml

    test_list = Path(yaml.safe_load((YAMLS / f"{dataset}.yaml").read_text())["test"])
    return test_list.read_text().split()[:n]


def measure(weights, model_name, images, half, warmup=10):
    model = load_model(str(weights), model_name)
    for img in images[:warmup]:
        model.predict(img, imgsz=640, half=half, verbose=False)
    speeds = [model.predict(img, imgsz=640, half=half, verbose=False)[0].speed for img in images]
    med = {k: statistics.median(s[k] for s in speeds) for k in ("preprocess", "inference", "postprocess")}
    total = sum(med.values())
    return {"pre_ms": round(med["preprocess"], 2), "inference_ms": round(med["inference"], 2),
            "post_ms": round(med["postprocess"], 2), "total_ms": round(total, 2), "fps": round(1000 / total, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=100, help="test images per measurement")
    args = parser.parse_args()

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    rows = []
    for run_dir in sorted(RUNS.glob("E1*_s0")):  # E1 and E1-voc
        weights = run_dir / "weights" / "best.pt"
        if not weights.exists():
            continue
        _, dataset, model_name = run_dir.name.split("_")[:3]
        images = test_images(dataset, args.n)
        for half in (False, True):
            r = measure(weights, model_name, images, half)
            rows.append({"run_id": run_dir.name, "dataset": dataset, "model": model_name,
                         "precision": "fp16" if half else "fp32", **r, "images": len(images), "gpu": gpu})
            print(f"{run_dir.name:40s} {rows[-1]['precision']}  total {r['total_ms']:6.2f} ms  {r['fps']:6.1f} FPS")

    with open(OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
