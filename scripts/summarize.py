"""Turn results/*.csv into paper-ready Markdown tables (docs/tables/) and figures (docs/figures/).

Tables use Pandoc syntax (`Table: caption {#tbl:id}`) so they convert to LaTeX unchanged.
Accuracy cells are mean +/- standard deviation over seeds. Sections with no results yet are skipped.

Usage:
    python scripts/summarize.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TABLES = ROOT / "docs" / "tables"
FIGS = ROOT / "docs" / "figures"
MODEL_ORDER = ["yolov8n", "yolo11n", "yolo26n", "rtdetr-l"]
DATASET_ORDER = ["neu", "gc10", "pcb", "pcb_random", "voc"]


def pm(values):
    """Format a series as mean +/- std (std omitted for a single seed)."""
    v = values.dropna() * 100
    return f"{v.mean():.1f}" if len(v) < 2 else f"{v.mean():.1f} $\\pm$ {v.std():.1f}"


def md_table(df, caption, label):
    header = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, rule, *body, "", f"Table: {caption} {{#tbl:{label}}}", ""])


def ordered(df, col, order):
    return df.assign(_o=df[col].map({k: i for i, k in enumerate(order)})).sort_values("_o").drop(columns="_o")


def e1_table(df):
    e1 = df[df.experiment.str.startswith("E1")]
    if e1.empty:
        return None
    rows = []
    for model, g in ordered(e1, "model", MODEL_ORDER).groupby("model", sort=False):
        row = {"Model": model, "Params (M)": g.params_m.iloc[0], "GFLOPs": g.gflops.iloc[0]}
        for ds in DATASET_ORDER:
            d = g[g.dataset == ds]
            if not d.empty:
                row[f"{ds} mAP50-95 (%)"] = pm(d.map50_95)
        rows.append(row)
    return md_table(pd.DataFrame(rows), "E1: test mAP@0.5:0.95 per dataset (mean $\\pm$ std over seeds).", "e1")


def paired_table(df, base, other, label_base, label_other, caption, label, model="yolo11n"):
    a, b = df[base & (df.model == model)], df[other & (df.model == model)]
    if a.empty or b.empty:
        return None
    rows = []
    for ds in DATASET_ORDER:
        da, db = a[a.dataset == ds], b[b.dataset == ds]
        if da.empty or db.empty:
            continue
        rows.append({"Dataset": ds, f"{label_base} mAP50 (%)": pm(da.map50), f"{label_other} mAP50 (%)": pm(db.map50),
                     f"{label_base} mAP50-95 (%)": pm(da.map50_95), f"{label_other} mAP50-95 (%)": pm(db.map50_95)})
    return md_table(pd.DataFrame(rows), caption, label) if rows else None


def e2_figure(df):
    if df[df.experiment == "E2"].empty:
        return None
    full = df[(df.experiment == "E1") & df.model.isin(df[df.experiment == "E2"].model.unique())]
    e2 = pd.concat([df[df.experiment == "E2"], full])
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    datasets = [d for d in DATASET_ORDER if d in set(e2.dataset)]
    fig, axes = plt.subplots(1, len(datasets), figsize=(4 * len(datasets), 3.2), sharey=True)
    for ax, ds in zip(axes if len(datasets) > 1 else [axes], datasets):
        for model, g in e2[e2.dataset == ds].groupby("model"):
            s = g.groupby("fraction").map50_95.agg(["mean", "std"]).fillna(0) * 100
            ax.errorbar(s.index * 100, s["mean"], yerr=s["std"], marker="o", capsize=3, label=model)
        ax.set_title(ds)
        ax.set_xlabel("Training data used (%)")
        ax.set_xscale("log")
        ax.set_xticks([10, 25, 50, 100], ["10", "25", "50", "100"])
    axes[0].set_ylabel("Test mAP@0.5:0.95 (%)") if len(datasets) > 1 else axes.set_ylabel("Test mAP@0.5:0.95 (%)")
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="lower right")
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"e2_data_efficiency.{ext}", dpi=200)
    return "![E2: test accuracy versus amount of training data.](figures/e2_data_efficiency.pdf){#fig:e2}\n"


def e5_table():
    path = RES / "latency.csv"
    if not path.exists():
        return None
    lat = pd.read_csv(path)
    t = (lat.groupby(["model", "precision"])[["pre_ms", "inference_ms", "post_ms", "total_ms", "fps"]].mean()
         .round(1).reset_index())
    t = ordered(t, "model", MODEL_ORDER)
    t.columns = ["Model", "Precision", "Pre (ms)", "Inference (ms)", "Post (ms)", "Total (ms)", "FPS"]
    gpu = lat.gpu.iloc[0]
    return md_table(t, f"E5: median per-image latency, batch 1, 640 px, {gpu} (mean over datasets).", "e5")


def main():
    path = RES / "results.csv"
    df = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["experiment"])
    TABLES.mkdir(parents=True, exist_ok=True)

    sections = {
        "e1_benchmark": e1_table(df) if not df.empty else None,
        "e2_data_efficiency": e2_figure(df) if not df.empty else None,
        "e3_pretraining": paired_table(
            df, (df.experiment == "E1") & df.pretrained, df.experiment == "E3", "Pretrained", "Scratch",
            "E3: YOLO11n with COCO pretraining versus training from scratch.", "e3") if not df.empty else None,
        "e4_split_leakage": paired_table(
            df.assign(dataset=df.dataset.replace("pcb_random", "pcb")),
            (df.experiment == "E1") & (df.dataset == "pcb"), df.experiment == "E4", "Board-disjoint", "Random",
            "E4: YOLO11n on PCB with a board-disjoint versus a random split.", "e4") if not df.empty else None,
        "e5_latency": e5_table(),
    }
    for name, text in sections.items():
        if text:
            (TABLES / f"{name}.md").write_text(text)
            print(f"wrote docs/tables/{name}.md")
        else:
            print(f"skip {name}: no results yet")


if __name__ == "__main__":
    main()
