"""Download the public datasets and write YOLO dataset configs with fixed split lists.

Output (all under datasets/, which is not part of the source code):
    datasets/<name>/                  raw download
    datasets/splits/<name>_<split>.txt   absolute image paths, one per line
    datasets/yaml/<name>.yaml            Ultralytics dataset config used by run_experiments.py
    datasets/yaml/<name>_f<pct>.yaml     training-fraction variants for E2

Usage:
    python scripts/prepare_data.py            # neu, gc10, pcb, pcb_random
    python scripts/prepare_data.py --voc      # also Pascal VOC (about 2.8 GB download)
"""

import argparse
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
SPLITS = DATA / "splits"
YAMLS = DATA / "yaml"
FRACTIONS = [0.1, 0.25, 0.5]  # E2 training fractions (nested, seed 0)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

HF_REPOS = {
    "neu": "KeenForgeAI/NEU-DET-corrected",
    "gc10": "dronefreak/GC10-DET",
    "pcb": "KeenForgeAI/PKU-Market-PCB-corrected",
}


def download(name):
    """Download one Hugging Face dataset repo (skipped if already present)."""
    from huggingface_hub import snapshot_download

    target = DATA / name
    if not target.exists():
        print(f"Downloading {HF_REPOS[name]} -> {target}")
        snapshot_download(HF_REPOS[name], repo_type="dataset", local_dir=target)
    return target


def images_in(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)


def write_list(name, split, paths):
    SPLITS.mkdir(parents=True, exist_ok=True)
    out = SPLITS / f"{name}_{split}.txt"
    out.write_text("\n".join(str(p) for p in paths) + "\n")
    return out


def write_yaml(name, splits, names, fractions=True):
    """Write datasets/yaml/<name>.yaml (+ fraction variants). `splits` maps split -> list of image paths."""
    YAMLS.mkdir(parents=True, exist_ok=True)
    lists = {s: write_list(name, s, p) for s, p in splits.items()}
    cfg = {"train": str(lists["train"]), "val": str(lists["val"]), "test": str(lists["test"]), "names": names}
    (YAMLS / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    if fractions:  # nested random subsets: 10% within 25% within 50%
        shuffled = list(splits["train"])
        random.Random(0).shuffle(shuffled)
        for f in FRACTIONS:
            subset = sorted(shuffled[: round(len(shuffled) * f)])
            tag = f"f{int(f * 100)}"
            sub_list = write_list(name, f"train_{tag}", subset)
            (YAMLS / f"{name}_{tag}.yaml").write_text(yaml.safe_dump({**cfg, "train": str(sub_list)}, sort_keys=False))

    counts = ", ".join(f"{s}={len(p)}" for s, p in splits.items())
    print(f"{name}: {counts}, {len(names)} classes")


def names_from(data_yaml):
    names = yaml.safe_load(Path(data_yaml).read_text())["names"]
    return names if isinstance(names, dict) else dict(enumerate(names))


def prepare_neu():
    d = download("neu")
    splits = {s: images_in(d / "images" / s) for s in ("train", "val", "test")}
    write_yaml("neu", splits, names_from(d / "data.yaml"))


def prepare_gc10():
    d = download("gc10") / "data"
    splits = {"train": images_in(d / "images/train"), "val": images_in(d / "images/valid"),
              "test": images_in(d / "images/test")}
    write_yaml("gc10", splits, names_from(d / "data.yaml"))


def prepare_pcb():
    d = download("pcb")
    names = names_from(d / "data.yaml")
    by_board = {}
    for p in images_in(d / "images"):
        by_board.setdefault(p.name[:2], []).append(p)  # file names start with the board id, e.g. "04_..."

    def boards(*ids):
        return sorted(p for b in ids for p in by_board.get(b, []))

    # Main split, board-disjoint: no template board appears in two parts.
    write_yaml("pcb", {"train": boards("01", "04", "05", "06", "07", "08"), "val": boards("09"),
                       "test": boards("10", "11", "12")}, names)

    # E4 split: the upstream random split; its val half doubles as test (as in most published work).
    def listed(txt):
        return [d / "images" / line.strip() for line in (d / "ImageSets" / txt).read_text().splitlines() if line.strip()]

    val = listed("val.txt")
    write_yaml("pcb_random", {"train": listed("train.txt"), "val": val, "test": val}, names, fractions=False)


def prepare_voc():
    """Pascal VOC via the Ultralytics config; train = 2007 trainval (5,011), val = test = 2007 test (4,952).

    VOC2007-only keeps the general-domain runs affordable (about 3x less than 07+12). The Ultralytics
    download script still fetches the 2012 archive; it is simply not used.
    """
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml

    cfg = YAML.load(check_yaml("VOC.yaml"))
    cfg["path"] = str(DATA / "VOC")
    cfg["train"] = ["images/train2007", "images/val2007"]
    cfg["test"] = cfg["val"]
    YAMLS.mkdir(parents=True, exist_ok=True)
    out = YAMLS / "voc.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    check_det_dataset(str(out), autodownload=True)  # runs the download script inside VOC.yaml
    print(f"voc: config written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--voc", action="store_true", help="also download and prepare Pascal VOC")
    args = parser.parse_args()

    prepare_neu()
    prepare_gc10()
    prepare_pcb()
    if args.voc:
        prepare_voc()
