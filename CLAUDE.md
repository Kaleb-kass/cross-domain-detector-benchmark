# CLAUDE.md

Guidance for Claude Code (and any collaborator) working in this folder.

## Project

Research code and documentation for the paper:

> **A Cross-Domain Evaluation of Deep Learning Detectors for Real-Time Object Detection and Industrial Defect Inspection**

Four real-time detectors (YOLOv8n, YOLO11n, YOLO26n, RT-DETR-L) are trained with one fixed recipe
on Pascal VOC and three industrial defect datasets (NEU-DET, GC10-DET, PKU-Market-PCB), then compared on
accuracy, data efficiency, pretraining, split leakage and speed on a 4 GB GPU. 48 training runs, all on
the laptop GPU (no cloud): 50 epochs; NEU at 320 px, others 640; VOC2007 only with the 3 YOLO models;
RT-DETR-L on NEU only (`E1-rtdetr`); E1/E4 three seeds, VOC/E2/E3 one seed. Full design:
`docs/methodology.md`. Robot navigation is out of scope for now. A planned CFD extension (YOLO vortex tracking in
OpenFOAM) is described in `README.md`.

## Ground rules (from the project owner)

1. Keep it simple: one framework (Ultralytics), one plan file, four scripts. Do not add tooling without need.
2. Public, already-labelled datasets only. The owner has no time to label or correct labels.
3. All documentation is Markdown that converts cleanly to LaTeX (see "Documentation conventions").
4. Changing files in this directory is allowed for project work. Do not delete data, results or anything in
   `legacy/` without asking. Announce downloads, installs and long-running jobs.
5. Every number in the paper comes from `results/*.csv` via `scripts/summarize.py`, never typed by hand.

## Layout

| Path | Purpose |
| --- | --- |
| `configs/experiments.yaml` | The experiment plan (E1--E4): datasets, models, seeds, fractions, recipe |
| `scripts/prepare_data.py` | Download datasets from Hugging Face, write split lists and dataset YAMLs |
| `scripts/run_experiments.py` | Train + test every planned run; skips finished runs, resumes interrupted ones from `last.pt`; appends to `results/results.csv` |
| `scripts/benchmark_latency.py` | E5: per-image latency (FP32/FP16) of E1 seed-0 models -> `results/latency.csv` |
| `scripts/stream_latency.py` | E5 live demo: webcam or phone IP stream, FPS and latency -> `results/stream_latency.csv` |
| `scripts/summarize.py` | Results -> `docs/tables/*.md` and `docs/figures/*` |
| `docs/methodology.md` | Methodology (paper section draft) |
| `docs/literature_review.md`, `docs/refs.bib` | Literature review and BibTeX (entries marked VERIFY need checking) |
| `datasets/` | Downloaded data, `splits/` (absolute-path image lists), `yaml/` (generated configs). Not source. |
| `results/` | `results.csv`, `per_class.csv`, `latency.csv`, `runs/<run_id>/` (weights, plots), `smoke/` tests |
| `legacy/` | Earlier YOLOv5 learning project: notebooks, original yolov5 repo, labelImg, awake/drowsy data, old weights, videos |

Run IDs look like `E1_neu_yolo11n_f100_pt_s0` (experiment, dataset, model, training %, pretrained/scratch, seed).

## Environment

- Windows 11, Python 3.12.4, torch 2.3.1+cu121, ultralytics 8.4.216, OpenCV 4.10.
- GPU: NVIDIA GTX 1650 Max-Q, 4 GB (no tensor cores). RT-DETR-L needs batch 4; YOLO n models use 16.
  At 640 px RT-DETR-L overflows the 4 GB and runs ~10x slower, hence NEU (320 px) only. No cloud GPU.
- Git repository on GitHub (Kaleb-kass/cross-domain-detector-benchmark); `legacy/`, `datasets/`, weights and `results/runs/` are not committed. Linux and Windows both supported; rerun `prepare_data.py` on each machine (split lists hold absolute paths).
- The project path contains spaces; always quote it.

## Commands

```bash
python scripts/prepare_data.py                       # add --voc for Pascal VOC (~2.8 GB)
python scripts/run_experiments.py --list             # planned runs and status
python scripts/run_experiments.py --exp E1           # filters: --dataset --model --seed
python scripts/run_experiments.py --smoke --exp E1 --dataset neu --model yolo11n --seed 0
python scripts/benchmark_latency.py
python scripts/stream_latency.py --weights results/runs/<run_id>/weights/best.pt --source 0
python scripts/summarize.py
```

## Datasets and splits

| Name | Source (Hugging Face) | Split |
| --- | --- | --- |
| `neu` | KeenForgeAI/NEU-DET-corrected | provided train/val/test (1,437/180/180) |
| `gc10` | dronefreak/GC10-DET | provided train/valid/test |
| `pcb` | KeenForgeAI/PKU-Market-PCB-corrected | board-disjoint: train 01,04-08 / val 09 / test 10-12 |
| `pcb_random` | same | upstream random split, val doubles as test (E4 only) |
| `voc` | Ultralytics VOC.yaml | VOC2007 trainval (5,011) / 07 test (val = test) |

E2 fractions are nested random subsets of train (seed 0): `<name>_f10/f25/f50.yaml`.

## Known pitfalls

- Ultralytics finds labels by replacing `\images\` with `\labels\` in each image path; keep that layout.
- Do not use Ultralytics' `fraction=` argument for E2: it takes the first N files (class-ordered), not a
  random subset. The prepared `_fNN` lists are used instead.
- `legacy/old_run/best.pt` never learned (class-id mismatch); the awake/drowsy data is a smoke test only.
- TensorBoard/protobuf import errors in the global Python environment are harmless.

## Documentation conventions (Markdown -> LaTeX)

Docs are converted later with Pandoc, e.g.
`pandoc docs/methodology.md -o methodology.tex --citeproc --bibliography docs/refs.bib`.

- One `#` title per file; `##`/`###` become `\section`/`\subsection`; no skipped levels.
- Plain pipe tables with a header row; units in headers; caption line `Table: text {#tbl:id}` below.
- Math in `$...$` / `$$...$$` with LaTeX syntax.
- Citations as `[@key]`, entries in `docs/refs.bib`; no bare URLs in paper text.
- Figures: `![Caption.](figures/name.pdf){#fig:id}`, generated by scripts.
- Labels `{#sec:...}`, `{#fig:...}`, `{#tbl:...}` for pandoc-crossref.
- No emoji, raw HTML or Markdown features without a LaTeX equivalent.
