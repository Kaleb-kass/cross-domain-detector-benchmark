"""Run the training experiments defined in configs/experiments.yaml.

Each run trains one model on one dataset, then evaluates the best checkpoint on the test split and
appends one row to results/results.csv (per-class AP goes to results/per_class.csv). Runs that already
have a row are skipped. A run that was interrupted (Ctrl+C, closed window, crash) resumes from its last
completed epoch via weights/last.pt, so the script can be stopped and restarted at any time; at most the
epoch in progress is lost. train_min counts training time across all sessions of a run.

Usage:
    python scripts/run_experiments.py --list                 # show planned runs and their status
    python scripts/run_experiments.py --exp E1               # run one experiment
    python scripts/run_experiments.py --exp E1 --dataset neu --model yolo11n
    python scripts/run_experiments.py --smoke --exp E1 --dataset neu --model yolo11n --seed 0
                                                             # 1-epoch pipeline check (results/smoke/)
"""

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs" / "experiments.yaml"
YAMLS = ROOT / "datasets" / "yaml"

FIELDS = ["run_id", "experiment", "dataset", "model", "fraction", "pretrained", "seed", "epochs", "imgsz",
          "batch", "map50", "map50_95", "precision", "recall", "params_m", "gflops", "train_min", "finished"]


def expand(plan, only_exp=None, only_dataset=None, only_model=None, only_seed=None):
    """Turn the plan into a flat list of run dicts."""
    defaults = plan["defaults"]
    runs = []
    for exp, spec in plan["experiments"].items():
        if only_exp and exp not in only_exp:
            continue
        cfg = {**defaults, **spec}
        for dataset in cfg["datasets"]:
            for model in cfg["models"]:
                for fraction in cfg.get("fractions", [cfg["fraction"]]):
                    for seed in cfg["seeds"]:
                        run = {"experiment": exp, "dataset": dataset, "model": model, "fraction": fraction,
                               "pretrained": cfg["pretrained"], "seed": seed, "epochs": cfg["epochs"],
                               "imgsz": plan.get("dataset_imgsz", {}).get(dataset, cfg["imgsz"]),
                               "batch": plan["models"][model]["batch"]}
                        run["run_id"] = (f"{exp}_{dataset}_{model}_f{int(fraction * 100)}_"
                                         f"{'pt' if run['pretrained'] else 'scratch'}_s{seed}")
                        if ((only_dataset and dataset not in only_dataset) or (only_model and model not in only_model)
                                or (only_seed is not None and seed not in only_seed)):
                            continue
                        runs.append(run)
    return runs


def data_yaml(run):
    name = run["dataset"] if run["fraction"] >= 1 else f"{run['dataset']}_f{int(run['fraction'] * 100)}"
    path = YAMLS / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run scripts/prepare_data.py first")
    return str(path)


def load_model(source, model_name):
    from ultralytics import RTDETR, YOLO

    return RTDETR(source) if model_name.startswith("rtdetr") else YOLO(source)


def done_ids(csv_path):
    if not csv_path.exists():
        return set()
    with open(csv_path, newline="") as f:
        return {row["run_id"] for row in csv.DictReader(f)}


def append(csv_path, fields, rows):
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def checkpoint_state(run_dir):
    """Return ("new", 0), ("partial", epochs_done) or ("trained", -1) from weights/last.pt.

    Ultralytics saves last.pt after every epoch with its 0-based epoch number, and sets epoch to -1 once
    training has finished and the optimizer is stripped.
    """
    last = run_dir / "weights" / "last.pt"
    if not last.exists():
        return "new", 0
    import torch

    epoch = torch.load(last, map_location="cpu", weights_only=False).get("epoch", -1)
    return ("trained", -1) if epoch < 0 else ("partial", epoch + 1)


def logged_train_seconds(run_dir, epochs_done=None):
    """Sum of per-epoch durations in the run's results.csv, across interrupted sessions.

    The 'time' column is seconds since the start of the current session, so it restarts after a resume.
    Only the first entry for each of the first `epochs_done` epochs is counted.
    """
    path = run_dir / "results.csv"
    if not path.exists():
        return 0.0
    total, prev, seen = 0.0, 0.0, set()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            row = {k.strip(): v for k, v in row.items()}
            t, epoch = float(row["time"]), int(float(row["epoch"]))
            duration = t - prev if t >= prev else t
            prev = t
            if epoch not in seen and (epochs_done is None or epoch <= epochs_done):
                seen.add(epoch)
                total += duration
    return total


def train_and_test(run, plan, out_dir, smoke=False):
    from ultralytics.utils.torch_utils import get_flops, get_num_params

    spec = plan["models"][run["model"]]
    data = data_yaml(run)
    epochs = 1 if smoke else run["epochs"]
    run_dir = out_dir / run["run_id"]

    state, epochs_done = checkpoint_state(run_dir)
    if state == "new":
        model = load_model(spec["weights"] if run["pretrained"] else spec["scratch"], run["model"])
        start = time.time()
        model.train(data=data, epochs=epochs, imgsz=run["imgsz"], batch=run["batch"], seed=run["seed"],
                    deterministic=True, pretrained=run["pretrained"], patience=epochs, workers=2,
                    project=str(out_dir), name=run["run_id"], exist_ok=True, verbose=False)
        train_min = (time.time() - start) / 60
    elif state == "partial":
        # Interrupted run: continue from the last completed epoch with the original settings.
        print(f"resuming {run['run_id']} after epoch {epochs_done}/{epochs}")
        earlier = logged_train_seconds(run_dir, epochs_done)
        start = time.time()
        load_model(str(run_dir / "weights" / "last.pt"), run["model"]).train(resume=True)
        train_min = (earlier + time.time() - start) / 60
    else:
        # Training finished but testing did not (stopped in between): test only.
        print(f"{run['run_id']} already trained, testing only")
        train_min = logged_train_seconds(run_dir) / 60

    best = load_model(str(run_dir / "weights" / "best.pt"), run["model"])
    m = best.val(data=data, split="test", imgsz=run["imgsz"], batch=run["batch"], project=str(out_dir),
                 name=f"{run['run_id']}/test", exist_ok=True, verbose=False)

    row = {**run, "epochs": epochs, "map50": round(m.box.map50, 4), "map50_95": round(m.box.map, 4),
           "precision": round(m.box.mp, 4), "recall": round(m.box.mr, 4),
           "params_m": round(get_num_params(best.model) / 1e6, 2),
           "gflops": round(get_flops(best.model, 640), 1),  # model size at a common 640 px for all runs
           "train_min": round(train_min, 1),
           "finished": datetime.now().isoformat(timespec="seconds")}
    per_class = [{"run_id": run["run_id"], "class": m.names[c], "ap50": round(m.box.ap50[i], 4),
                  "ap50_95": round(m.box.ap[i], 4)} for i, c in enumerate(m.box.ap_class_index)]
    return row, per_class


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", nargs="+", help="experiments to run, e.g. E1 E4 (default: all)")
    parser.add_argument("--dataset", nargs="+", help="only these datasets")
    parser.add_argument("--model", nargs="+", help="only these models")
    parser.add_argument("--seed", nargs="+", type=int, help="only these seeds")
    parser.add_argument("--list", action="store_true", help="list runs and exit")
    parser.add_argument("--smoke", action="store_true", help="1-epoch pipeline check, written to results/smoke/")
    args = parser.parse_args()

    plan = yaml.safe_load(PLAN.read_text())
    runs = expand(plan, args.exp, args.dataset, args.model, args.seed)
    out_dir = ROOT / "results" / ("smoke" if args.smoke else "runs")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_csv = out_dir.parent / ("smoke.csv" if args.smoke else "results.csv")
    done = done_ids(results_csv)

    if args.list:
        for r in runs:
            status = "done " if r["run_id"] in done else "todo "
            if r["run_id"] not in done and (out_dir / r["run_id"] / "weights" / "last.pt").exists():
                status = "part "  # interrupted; will resume
            print(f"{status} {r['run_id']}")
        print(f"{sum(r['run_id'] in done for r in runs)}/{len(runs)} done")
        return

    todo = [r for r in runs if r["run_id"] not in done]
    print(f"{len(todo)} runs to do ({len(runs) - len(todo)} already done)")
    for i, run in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {run['run_id']}")
        try:
            row, per_class = train_and_test(run, plan, out_dir, smoke=args.smoke)
        except Exception as e:  # keep going; failed runs are retried on the next call
            print(f"FAILED {run['run_id']}: {e}")
            with open(out_dir.parent / "failed.log", "a") as f:
                f.write(f"{datetime.now().isoformat(timespec='seconds')} {run['run_id']}: {e}\n")
            continue
        append(results_csv, FIELDS, [row])
        append(out_dir.parent / ("smoke_per_class.csv" if args.smoke else "per_class.csv"),
               ["run_id", "class", "ap50", "ap50_95"], per_class)
        print(f"test mAP50={row['map50']} mAP50-95={row['map50_95']} ({row['train_min']} min)")


if __name__ == "__main__":
    main()
