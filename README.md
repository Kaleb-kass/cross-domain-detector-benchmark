# Cross-Domain Evaluation of Real-Time Object Detectors

Research code and paper draft for:

> **A Cross-Domain Evaluation of Deep Learning Detectors for Real-Time Object Detection and Industrial Defect Inspection**

The project has two parts:

1. **Main study (in progress):** a fair, reproducible benchmark of modern real-time detectors (YOLOv8n,
   YOLO11n, YOLO26n, RT-DETR-L) on general scenes and industrial defect inspection, trained on budget
   hardware (4 GB laptop GPU).
2. **Planned extension:** applying the same detection pipeline to computational fluid dynamics (CFD), e.g.
   detecting and tracking vortices in OpenFOAM simulations (see [CFD applications](#cfd-applications-planned-extension)).

## 1. Aim and target

**Aim.** Find out which real-time detector to use when moving from everyday images to industrial inspection,
how much labelled data it needs, whether COCO pretraining still helps, how much a careless data split
inflates reported scores, and what speed is achievable on cheap hardware.

**Target outputs.**

- A paper (methodology and literature review drafted in `docs/`, written in Markdown that converts to LaTeX).
- A clean, one-command reproducible codebase (this repository).
- Portfolio material: results tables, figures and a short write-up for a personal website / LinkedIn.

**Why it matters.** Industrial defect papers usually use their own splits, recipes and hardware, so results
cannot be compared. This study uses one protocol across domains, checks split leakage explicitly, and reports
deployment numbers on a budget GPU.

## 2. Research questions and experiments

| ID | Question | Experiment | Runs |
| --- | --- | --- | --- |
| RQ1 | How do current real-time detectors rank on general versus industrial data? | E1 (+ E1-rtdetr, E1-voc) | 27 + 3 + 3 |
| RQ2 | How much labelled data does each domain need? | E2: 10/25/50% of train, YOLO11n | 9 |
| RQ3 | Does COCO pretraining help when the target looks nothing like COCO? | E3: from scratch, YOLO11n | 3 |
| RQ4 | How much does a random (leaky) split inflate industrial results? | E4: random vs board-disjoint PCB split | 3 |
| RQ5 | What accuracy/speed trade-off is achievable on a budget GPU and live stream? | E5: latency FP32/FP16, webcam | no training |

**48 training runs in total.** Full design: [`docs/methodology.md`](docs/methodology.md).
The plan itself lives in one file: [`configs/experiments.yaml`](configs/experiments.yaml).

### Datasets (public, already labelled)

| Name | Domain | Classes | Notes |
| --- | --- | --- | --- |
| `neu` | Hot-rolled steel surface (NEU-DET) | 6 | 200 px images, trained at 320 px |
| `gc10` | Steel sheet, production line (GC10-DET) | 10 | 640 px |
| `pcb` | Printed circuit boards (PKU-Market-PCB) | 6 | board-disjoint split (no board in two parts) |
| `pcb_random` | same | 6 | upstream random split, E4 only |
| `voc` | General scenes (Pascal VOC 2007) | 20 | reference domain, 3 YOLO models, 1 seed |

### Recipe

Ultralytics 8.4.216, 50 epochs, COCO-pretrained (except E3), default hyperparameters, batch 16 (YOLO) /
4 (RT-DETR-L), early stopping off, seeds 0/1/2 for E1 and E4, seed 0 elsewhere. RT-DETR-L runs only on NEU
because it does not fit in 4 GB at 640 px.

## 3. Current status (2026-12-04)

- Done: datasets prepared, scripts written and tested, methodology and literature review drafted.
- Training: **4 / 48 runs finished** (all on NEU). A fifth run (`E1_neu_yolo11n_f100_pt_s1`) was
  interrupted at epoch 35/50; its checkpoint is not in this repository, so it will restart from scratch on a
  new machine.
- Finished results (from `results/results.csv`, test split):

| Run | mAP@0.5 | mAP@0.5:0.95 | Train time (min) |
| --- | --- | --- | --- |
| YOLOv8n NEU seed 0 | 0.730 | 0.422 | 14.0 |
| YOLOv8n NEU seed 1 | 0.761 | 0.451 | 13.8 |
| YOLOv8n NEU seed 2 | 0.756 | 0.442 | 13.9 |
| YOLO11n NEU seed 0 | 0.747 | 0.437 | 14.8 |

- Compute is the bottleneck: the remaining runs are estimated at 40 to 55 GPU-hours on a GTX 1650.
  Simplifying the test cases further (e.g. dropping GC10, one seed for GC10/PCB, dropping E2 or VOC) was
  under discussion and **not decided yet**.

Run order after E1: E4, E3, then E2, then E1-rtdetr, then E1-voc.

## 4. Repository layout

| Path | Purpose |
| --- | --- |
| `configs/experiments.yaml` | The experiment plan: datasets, models, seeds, fractions, recipe |
| `scripts/prepare_data.py` | Download datasets (Hugging Face), write split lists and dataset YAMLs |
| `scripts/run_experiments.py` | Train + test every planned run; skips finished runs, resumes interrupted ones from `last.pt` |
| `scripts/benchmark_latency.py` | E5 latency (FP32/FP16) of E1 seed-0 models |
| `scripts/stream_latency.py` | E5 live demo on a webcam or phone IP stream |
| `scripts/summarize.py` | `results/*.csv` -> `docs/tables/*.md` and `docs/figures/*` |
| `docs/` | Methodology, literature review, BibTeX (Pandoc-friendly Markdown) |
| `results/results.csv`, `results/per_class.csv` | One row per finished run (source of every number in the paper) |
| `CLAUDE.md` | Ground rules and conventions for AI assistants and collaborators |

Not in the repository (re-created by the scripts or too large): `datasets/`, `results/runs/` (weights,
plots), `*.pt` weights, and `legacy/` (an earlier YOLOv5 learning project).

## 5. Running it (Linux)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # install a CUDA build of torch first if needed
python scripts/prepare_data.py           # downloads neu, gc10, pcb (+ --voc for Pascal VOC, ~2.8 GB)
python scripts/run_experiments.py --list # planned runs and their status
python scripts/run_experiments.py --exp E1
python scripts/summarize.py              # tables and figures into docs/
```

Notes:

- The split lists in `datasets/splits/` hold absolute paths, so `prepare_data.py` must be run once on each
  machine (they are not in the repository).
- Runs already in `results/results.csv` are skipped. Press Ctrl+C to pause; rerunning the same command
  resumes from `weights/last.pt`.
- On a bigger GPU the original scope (more seeds, RT-DETR-L on all datasets, 640 px for NEU) can be restored
  by editing `configs/experiments.yaml` only.

## 6. CFD applications (planned extension)

The detection pipeline is not limited to camera images. Any field that can be rendered as an image, such as
a CFD flow field, can be searched for coherent structures. Three routes were discussed:

### Route 1 (chosen for a portfolio project): real-time vortex tracking in OpenFOAM

1. **Simulate** the classic 2D flow past a cylinder (von Karman vortex street) with OpenFOAM `pimpleFoam`
   at Reynolds number 100 to 200. Runs on a laptop CPU.
2. **Export automatically:** a script converts saved flow fields (velocity magnitude or vorticity) into
   images and creates bounding-box labels from the **Q-criterion** (no manual labelling).
3. **Train** YOLO11n on those images with the scripts in this repository.
4. **Track** vortices frame by frame as they move downstream.
5. **Validate physically:** compute the shedding frequency (Strouhal number) from the tracked vortices and
   compare it with the textbook value (about 0.16 to 0.2 in this Reynolds range) and with the value from the
   lift force on the cylinder.
6. **Stretch:** test generalisation on a square cylinder or a higher Reynolds number never seen in training;
   RANS-trained model applied to LES fields.

Deliverables: a GIF/video of tracked vortices, one Strouhal-number plot, a clean repository and a one-page
write-up. Honest limitations: Q-criterion labels are a proxy, 2D laminar flow only.

Relevance: this links CFD, AI and automation, and touches the idea of **digital twins for wind engineering**
(fast detection of flow features in simulation or measurement data), and can later move toward tornado-like
or building-wake vortices.

### Route 2: public CFD datasets

Use existing simulation datasets instead of running OpenFOAM, e.g. AirfRANS (airfoil RANS), The Well
(PDE/flow simulations) or the Johns Hopkins Turbulence Database (DNS), and detect vortices or flow features
there. Less setup, but less ownership of the simulation pipeline.

### Route 3: satellite imagery to wind-farm wake simulation (energy engineering)

Detect wind turbines in satellite images (public datasets exist, e.g. ~1,270 to ~11,000 labelled images),
convert detections to turbine positions, build an OpenFOAM actuator-disk RANS model of the wind farm, and
study how detection errors change the predicted farm power and wake losses. No full end-to-end paper was
found (a US patent covers satellite mapping plus wake prediction). Judged too large for a personal project
for now; kept as a possible thesis-level direction.

### Other energy-engineering angles

- Defect detection on energy assets (wind-turbine blades, solar-panel cells, pipelines) with the same
  benchmark protocol.
- Inference energy per image on budget hardware as an extra metric of the speed study.

## 7. Next steps

1. Decide whether to simplify the detection study further, then finish E1 (the core result).
2. Set up OpenFOAM (native on Linux) and build Route 1 as a small, separate project or folder.
3. Generate tables/figures with `scripts/summarize.py` and write the results section.

## 8. Ground rules

Keep it simple (one framework, one plan file, a handful of scripts); public, already-labelled data only;
documentation in Pandoc-friendly Markdown; every reported number generated from `results/*.csv`. Details in
[`CLAUDE.md`](CLAUDE.md).
