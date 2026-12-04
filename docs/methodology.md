# Methodology {#sec:methodology}

**Working title:** A Cross-Domain Evaluation of Deep Learning Detectors for Real-Time Object Detection and
Industrial Defect Inspection.

## Overview {#sec:overview}

We train four real-time detectors with one fixed recipe on one general-scene dataset and three industrial
defect datasets, then answer five questions with five experiments (E1--E5). Every run is defined in a single
plan file (`configs/experiments.yaml`), logged to one table (`results/results.csv`) and can be repeated with
one command. All training and timing is done on one budget GPU (NVIDIA GTX 1650 Max-Q, 4 GB), and the
scope is sized to what that GPU can complete.

What makes the study distinct from existing work:

1. **One protocol across domains.** The same models, recipe and metrics on general and industrial data, so
   results are directly comparable (industrial papers usually use their own splits and settings).
2. **Leakage-aware evaluation.** We quantify how much a random image split inflates scores on PCB data,
   compared with a board-disjoint split.
3. **CNN versus transformer on defects.** A real-time transformer (RT-DETR) is benchmarked beside three YOLO
   generations on steel defect data (NEU-DET), where it is rarely tested, under the same 4 GB budget.
4. **Budget-hardware deployment numbers.** Latency is measured on a 4 GB laptop GPU, split into
   pre-processing, inference and post-processing, plus a live camera stream.

## Research questions {#sec:rq}

| ID | Question | Experiment |
| --- | --- | --- |
| RQ1 | How do current real-time detectors rank on general versus industrial data? | E1 |
| RQ2 | How much labelled data does each domain need? | E2 |
| RQ3 | Does COCO pretraining help when the target looks nothing like COCO? | E3 |
| RQ4 | How much does a leaky (random) split inflate industrial results? | E4 |
| RQ5 | What accuracy--speed trade-off do these models give on a budget GPU and a live stream? | E5 |

## Datasets {#sec:datasets}

All datasets are public and already labelled. We use cleaned, YOLO-format mirrors with fixed splits; image
pixels and boxes are unchanged from the original releases.

| Name | Domain | Classes | Images (train / val / test) | Source |
| --- | --- | --- | --- | --- |
| `neu` | Hot-rolled steel surface | 6 | 1,437 / 180 / 180 | NEU-DET [@song2013neu], cleaned mirror `KeenForgeAI/NEU-DET-corrected` |
| `gc10` | Steel sheet, real production line | 10 | 1,841 / 230 / 230 | GC10-DET [@lv2020gc10], mirror `dronefreak/GC10-DET` |
| `pcb` | Printed circuit boards (missing / faulty parts) | 6 | board-disjoint, see below | PKU-Market-PCB [@huang2019pcb], mirror `KeenForgeAI/PKU-Market-PCB-corrected` |
| `voc` | General scenes | 20 | 5,011 / 4,952 (val = test) | Pascal VOC 2007 [@everingham2010voc] |

**PCB splits.** All PCB images are renders of 10 template boards. We build two splits:

- `pcb` (main, board-disjoint): train = boards 01, 04--08; val = board 09; test = boards 10, 11, 12.
  No board appears in more than one part.
- `pcb_random` (E4 only): the upstream random split (555 / 138 images); the 138 images serve as both
  validation and test, as in most published work. Every board appears in both halves.

**VOC.** We use the VOC2007 protocol: train on VOC2007 trainval, test on VOC2007 test. It has no separate
validation set, so test doubles as validation. Adding VOC2012 trainval (the larger 07+12 protocol) would
triple the training cost for the general domain without changing its role as a reference point. VOC runs
use the three YOLO models and one seed.

**Data fractions (E2).** Random, nested subsets of the training images (10% within 25% within 50%), drawn
once with seed 0 and saved as file lists. Validation and test sets are never reduced. To limit compute, E2
uses one model (YOLO11n) and one training seed; the 100% point comes from E1.

## Models {#sec:models}

| Model | Family | Year | Why included |
| --- | --- | --- | --- |
| YOLOv8n | CNN, YOLO | 2023 | Base of most recent "improved YOLO" papers; common industrial baseline |
| YOLO11n | CNN, YOLO | 2024 | Current mainstream YOLO |
| YOLO26n | CNN, YOLO, NMS-free | 2025 | Newest edge-oriented YOLO |
| RT-DETR-L | Transformer | 2024 | Real-time transformer reference [@zhao2024rtdetr] |

We use the nano (n) size of each YOLO because the study targets budget hardware; RT-DETR-L is the smallest
RT-DETR released with Ultralytics, so it is larger than the YOLO models and this is reported. At 640 px
RT-DETR-L exceeds the 4 GB GPU memory even at batch 4 and training slows by an order of magnitude, so it is
trained only on NEU-DET, whose native 200 px images are trained at 320 px (E1, three seeds).
All models start from COCO-pretrained weights except in E3. YOLOv5n, the older baseline of many industrial
papers, is left out to limit compute; YOLOv8n, YOLO11n and YOLO26n cover the recent YOLO line.

## Training recipe {#sec:recipe}

Identical for every run unless stated:

| Setting | Value |
| --- | --- |
| Framework | Ultralytics 8.4.216, PyTorch 2.3.1, CUDA 12.1 |
| Hardware | NVIDIA GTX 1650 Max-Q, 4 GB, for all runs |
| Input size | 640 x 640; NEU 320 x 320 (native images are 200 x 200 px) |
| Epochs | 50 |
| Batch size | 16 for YOLO models, 4 for RT-DETR-L (4 GB memory limit) |
| Optimiser, learning rate, augmentation | Ultralytics defaults for each model family |
| Model selection | Best epoch by validation fitness; final numbers on the test split |
| Seeds | 0, 1, 2 for E1 and E4; 0 for VOC, E2 and E3 |
| Early stopping | Off (`patience` = epochs) so every run gets the same budget |

## Experiments {#sec:experiments}

| ID | Purpose | Datasets | Models | Variable | Runs |
| --- | --- | --- | --- | --- | --- |
| E1 | Cross-domain benchmark | neu, gc10, pcb (+ voc) | 3 YOLO (+ RT-DETR-L on neu) | dataset x model | 27 + 3 (+3 VOC) |
| E2 | Data efficiency | neu, gc10, pcb | YOLO11n | 10, 25, 50% of train (100% from E1) | 9 |
| E3 | Pretraining | neu, gc10, pcb | YOLO11n | from scratch (pretrained from E1) | 3 |
| E4 | Split leakage | pcb_random | YOLO11n | random vs board-disjoint (from E1) | 3 |
| E5 | Speed | all E1 weights | all 4 | FP32 vs FP16; live stream | no training |

Table: Experiments; 48 training runs in total, all on the 4 GB GPU. {#tbl:experiments}

Run order follows priority: E1 industrial first (core result), then E4 and E3 (cheap), then E2, then
RT-DETR-L on NEU, then VOC (most expensive).

## Metrics {#sec:metrics}

- **Accuracy:** $\text{mAP}_{0.5}$ and $\text{mAP}_{0.5:0.95}$ on the test split, precision, recall and
  per-class AP.
- **Size:** parameters (millions) and GFLOPs at 640 x 640 for every model, including NEU runs.
- **Speed (E5):** per-image pre-processing, inference and post-processing time (ms), batch 1, measured on
  the test images after 10 warm-up images, in FP32 and FP16; frames per second.
- **Live stream (E5):** frames per second and per-frame processing time on a webcam or phone IP-camera
  stream (`scripts/stream_latency.py`).
- **Training cost:** wall-clock training time per run.

## Statistics and reporting {#sec:stats}

- E1 and E4 are reported as mean $\pm$ standard deviation over three seeds; VOC, E2 and E3 use one seed.
- A difference between two models is called meaningful only if their mean difference exceeds the sum of
  their standard deviations; for key comparisons we add a paired t-test across seeds.
- Every number in the paper is generated from `results/results.csv` by `scripts/summarize.py`; no number is
  typed by hand.

## Reproducing the study {#sec:reproduce}

```bash
pip install -r requirements.txt
python scripts/prepare_data.py              # downloads neu, gc10, pcb; add --voc for VOC
python scripts/run_experiments.py --list    # show the planned runs
python scripts/run_experiments.py --exp E1  # train + test; finished runs are skipped
python scripts/benchmark_latency.py         # E5 speed table
python scripts/stream_latency.py --weights <best.pt> --source 0
python scripts/summarize.py                 # Markdown tables in docs/tables/
```

## Threats to validity {#sec:threats}

- **Fixed recipe.** Default hyperparameters may favour some models; tuning each one would cost more compute
  than the study allows. We state this rather than tune selectively.
- **Input size.** PCB defects are a few dozen pixels on large images; 640 px resizing may hurt them. This is
  reported, and a 1024 px PCB run can be added if memory allows.
- **Mirrors.** Cleaned mirrors removed a few duplicates (NEU-DET: 3 images), so numbers differ slightly from
  papers that used the raw release.
- **One GPU.** Speeds are specific to the GTX 1650; the relative ranking is the transferable result.
- **Transformer on one dataset.** RT-DETR-L is evaluated only on NEU-DET because of the 4 GB memory limit,
  so the CNN-versus-transformer comparison holds for one defect domain and is not generalised.
- **One seed** for VOC, E2 and E3 gives no variance estimate there; their differences are read against
  the three-seed spread of the matching E1 configuration.
- **Training budget.** 50 epochs is enough for fine-tuning COCO-pretrained models on small datasets, but
  likely leaves from-scratch models (E3) undertrained, so E3 measures the benefit of pretraining under an
  equal, limited budget rather than at convergence.
- **VOC2007 only.** Absolute VOC scores are lower than the commonly reported 07+12 numbers; the study uses
  VOC for the ranking of models across domains, not for absolute comparison with other papers.
- **Model scope.** YOLOv5n is not included; comparisons with older YOLO papers rely on YOLOv8n.
