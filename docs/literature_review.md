# Literature Review {#sec:literature}

Gathered on 2026-11-23. Figures come from search summaries of the cited pages and **must be checked against
each paper before they enter the manuscript**. Live version with chart: Claude Doc "Literature Review:
Cross-Domain Evaluation of Deep Learning Detectors".

## Summary {#sec:lit-summary}

There is room for this paper: no study tests today's real-time detectors on everyday scenes and factory
defects under the same fair rules, on cheap hardware.

Fast object detectors improved quickly. The smallest YOLOv5 model scores 28.0 mAP on COCO; the smallest 2025
models score 40 to 48, and the best real-time transformer passes 60. Two families now compete: YOLO and
real-time transformers such as RT-DETR and RF-DETR.

In industrial inspection, most papers take a YOLO model, add a module and report a gain of 2 to 5 points on
steel or circuit-board data. Each paper uses its own split and settings, so numbers cannot be compared, and
transformer models are almost never tested. Speeds are quoted on data-centre GPUs, not on budget hardware.

## Background: how object detection evolved {#sec:lit-background}

| Family | How it works | Examples | Strength | Weakness |
| --- | --- | --- | --- | --- |
| Two-stage | Proposes candidate regions, then classifies and refines each | R-CNN, Faster R-CNN [@ren2015faster] | Accurate, good on small objects | Slow; rarely real-time |
| One-stage CNN | Predicts boxes and classes in one pass over a grid | SSD, RetinaNet, YOLOv1--YOLO26 [@redmon2016yolo] | Fast, simple to deploy | Weaker on small or crowded objects; needs NMS |
| Transformer (DETR) | Set prediction with attention; no anchors, no NMS | DETR [@carion2020detr], RT-DETR [@zhao2024rtdetr], RF-DETR [@robinson2026rfdetr] | End-to-end, accurate | Early versions slow; real-time only since 2023 |

Table: Families of object detectors. {#tbl:families}

**YOLO lineage.** YOLOv1 (2016) introduced single-pass detection [@redmon2016yolo]. YOLOv5 (2020) made
training and deployment easy in PyTorch and became the standard research baseline. YOLOv8 (2023) moved to
anchor-free heads; YOLOv10 (2024) removed NMS; YOLO11 (2024) improved accuracy per parameter
[@ultralytics2024yolo11]; YOLOv12 (2025) added attention [@tian2025yolov12]; YOLO26 is natively NMS-free and
aimed at edge devices [@ultralytics2025yolo26]. Surveys: [@sapkota2025yolo; @kotthapalli2025yolo].

**Transformer branch.** DETR (2020) removed anchors and NMS but was slow [@carion2020detr]. RT-DETR was the
first real-time DETR and beat contemporary YOLOs on COCO [@zhao2024rtdetr]. DEIM [@huang2025deim] and RF-DETR
[@robinson2026rfdetr] pushed accuracy further; RF-DETR reports the first real-time model above 60 AP on COCO.

## State of the art in general object detection {#sec:lit-general}

| Model (smallest size) | Year | COCO mAP@0.5:0.95 |
| --- | --- | --- |
| YOLOv5n | 2020 | 28.0 |
| YOLOv8n | 2023 | 37.3 |
| YOLO11n | 2024 | 39.5 |
| YOLOv12-N | 2025 | 40.5 |
| YOLO26n | 2025 | 40.9 |
| D-FINE-N | 2024 | 42.7 |
| RF-DETR-N | 2025 | 48.4 |

Table: COCO val2017 accuracy of the smallest model in each family, as reported by each source. {#tbl:coco}

- COCO (80 classes, about 118k training images) is the reference benchmark; Pascal VOC (20 classes)
  [@everingham2010voc] is smaller and fits a 4 GB GPU.
- YOLO11 reports 39.5 / 47.0 / 51.5 mAP (n / s / m) at 1.5 / 2.5 / 4.7 ms on a T4 with TensorRT
  [@ultralytics2024yolo11]; YOLOv12 reports 40.5 / 48.0 / 52.5 [@tian2025yolov12].
- RT-DETR-R50 reaches 53.1 mAP at 108 FPS on a T4 [@zhao2024rtdetr].
- Speeds in papers come from different GPUs, TensorRT versions and settings, so they cannot be compared
  directly; every model must be timed on the same hardware.

## State of the art in industrial defect detection {#sec:lit-industrial}

| Dataset | Content | Size | Reported mAP@0.5 |
| --- | --- | --- | --- |
| NEU-DET [@song2013neu] | Hot-rolled steel, 6 defect types | 1,800 images, 200 x 200 px | about 74% (plain YOLOv8) to 80% (improved variants) |
| GC10-DET [@lv2020gc10] | Factory steel sheet, 10 defect types | about 2,300 images | about 70% to 81% |
| PKU-Market-PCB [@huang2019pcb] | PCBs, 6 defects incl. missing hole | 693 images, 2,953 defects | about 84% (board-grouped split) to 97% (other papers) |

Table: Industrial defect benchmarks used in this study. {#tbl:industrial}

- **Plain baselines already do well on steel.** YOLOv8n scores 73.6% and YOLOv8l 74.1% mAP@0.5 on NEU-DET
  at 2.1 and 15.8 ms on a T4 [@edge2026neu]: 20 times more compute buys half a point.
- **Most gains come from added modules** (attention, feature fusion, lightweight backbones), each reporting
  2--5 points over YOLOv8 [@peerj2023yolov7tiny; @ctg2026yolo].
- **Small defects are hardest:** crazing and rolled-in scale on NEU-DET; mouse bite and spur on PCBs.
- **The split changes the answer.** On PCB data a board-grouped split gives about 84% mAP@0.5 while other
  papers report up to 97% [@sme2026yolo], often without stating how they split.
- **Transformer detectors are rarely tested** on these datasets.

## Cross-domain, transfer and data efficiency {#sec:lit-transfer}

- **Multi-domain benchmarks.** Roboflow 100 gathers 100 crowd-sourced datasets in 7 domains with YOLOv5 and
  YOLOv7 baselines [@ciaglia2022rf100]; RF100-VL targets vision-language models [@robicheaux2025rf100vl].
  They are broad but noisy, and steel or PCB data is a small slice.
- **Pretraining.** On COCO, training from scratch can match ImageNet pretraining given a long enough
  schedule; pretraining mainly speeds convergence [@he2019rethinking]. Whether this holds for small,
  texture-like industrial data is much less studied.
- **Data efficiency.** How accuracy scales with labelled data in inspection is poorly characterised compared
  with COCO [@edge2026neu]; few-shot work fine-tunes YOLOv8n on NEU-DET and PCB with 5--50 images per class
  [@fewshot2026defect].

## Real-time and edge deployment {#sec:lit-deployment}

- Headline latencies are model execution on a T4 with TensorRT, batch 1, excluding pre-processing and NMS.
  Studies that separate inference from the full prediction call show the difference matters
  [@fruit2026edge].
- FP16 is the usual sweet spot; INT8 gives about 1.5--3.3 times speed-up at a cost of about 3--7%
  mAP@0.5:0.95 [@int8robust2025].
- NMS-free models (YOLOv10, YOLO26, DETRs) make latency more predictable.
- Over Wi-Fi, streaming and buffering can add more delay than the model; full camera-to-display latency is
  rarely reported.

## Research gap {#sec:lit-gap}

| Gap | Evidence | Our response |
| --- | --- | --- |
| Industrial results not comparable | Own splits, epochs and metrics per paper | One recipe, fixed splits, both mAP metrics (E1) |
| Transformers rarely tested on defects | Papers compare YOLO variants only | RT-DETR beside three YOLO generations (E1) |
| Data needs unclear outside COCO | Scaling poorly characterised | Learning curves at 10--100% (E2) |
| Pretraining value unclear for textures | Evidence mainly from COCO | Pretrained vs scratch (E3) |
| Leaky splits inflate scores | PCB 84% vs up to 97% | Board-disjoint vs random split (E4) |
| Latency on data-centre GPUs only | T4 + TensorRT, model only | 4 GB laptop GPU, full pipeline and live stream (E5) |

Table: Gaps in the literature and how this study addresses them. {#tbl:gaps}
