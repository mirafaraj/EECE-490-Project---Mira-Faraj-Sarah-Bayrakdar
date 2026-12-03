# Agent handoff: SatLens SegFormer-B0 land-cover project

## Mission

Build a reproducible, geospatially correct satellite-image segmentation system using `boehnen/satlens-segformer`. The system must identify bare land, rangeland, developed space, roads, trees, water, agriculture, and buildings; preserve map coordinates; export useful masks/statistics; and demonstrate deployment on a small machine through FP32/FP16/INT8 benchmarking.

Use the SatLens **checkpoint**, but do not copy its demo pipeline unchanged. Its frontend displays Esri imagery while its backend fetches rendered OpenStreetMap tiles, and it resizes an entire viewport to 512 x 512. Replace that with tiled inference on the actual input GeoTIFF.

Vehicles remain Sarah's YOLO11n-OBB module. Design this module so both outputs can later be overlaid on a common image/map.

## Non-negotiable scientific rules

- Start with the released checkpoint; training is not the first step.
- Pin model/repository revisions and record hashes, package versions, random seeds, hardware, and timing method.
- Never use validation/test images for training, calibration, threshold selection, or early stopping.
- Split locally collected data geographically, not by randomly splitting neighboring patches.
- Do not claim the model distinguishes houses from tall buildings. It predicts one `building` class. Treat contiguous tree regions as a forest-cover proxy, not a separate learned forest class.
- Compare reported metrics only under the same dataset and split.
- Keep the raw class-index output. A color overlay alone is not an evaluation artifact.

## Target repository structure

```text
ML project/
├── README.md
├── requirements.txt or pyproject.toml
├── configs/
│   ├── baseline.yaml
│   ├── finetune.yaml
│   └── deployment.yaml
├── src/
│   ├── model.py              # pinned checkpoint loading and label map
│   ├── preprocess.py         # RGB conversion and exact HF normalization
│   ├── tiling.py             # overlap, padding, batching, logit blending
│   ├── inference.py          # image/GeoTIFF inference API
│   ├── geospatial.py         # CRS/transform preservation and vectorization
│   ├── evaluate.py           # confusion matrix, IoU, F1, accuracy
│   ├── train.py              # optional domain adaptation
│   ├── export.py             # TorchScript/ONNX export and parity checks
│   ├── quantize.py           # calibrated INT8 pipeline
│   └── benchmark.py          # latency, RAM, size, accuracy comparison
├── notebooks/
│   └── final_demo.ipynb
├── scripts/
│   ├── download_model.py
│   └── run_demo.ps1
├── tests/
│   ├── test_tiling.py
│   ├── test_georeferencing.py
│   ├── test_model_parity.py
│   └── test_metrics.py
├── assets/                   # small legal sample inputs and figures
├── outputs/                  # ignored generated artifacts
├── reports/
│   ├── metrics.json
│   ├── benchmark.csv
│   ├── error_analysis.md
│   └── final_summary.md
└── MODEL_CARD.md
```

Do not commit large downloaded weights or datasets. Provide deterministic download scripts and checksums.

## Phase 1 — Reproduce the pretrained baseline

1. Pin `boehnen/satlens-segformer` to an exact Hugging Face revision.
2. Load it with `SegformerForSemanticSegmentation` and `SegformerImageProcessor`.
3. Confirm the nine output indices:
   `background, bareland, rangeland, developed, road, tree, water, agriculture, building`.
4. Record parameter count, serialized size, input normalization, and model configuration.
5. Run one known OpenEarthMap sample and save:
   - input image;
   - raw class-index PNG/GeoTIFF;
   - colored mask;
   - overlay;
   - per-class pixel counts.
6. Add a deterministic smoke test that produces the same output shape and stable checksum/statistics.

**Gate:** Do not continue until the checkpoint loads from a fresh environment and produces valid nine-class logits without depending on the SatLens web application.

## Phase 2 — Build correct large-image/geospatial inference

1. Read PNG/JPEG for demonstrations and GeoTIFF for mapping.
2. For GeoTIFF, retain CRS, affine transform, bounds, resolution, and NoData mask.
3. Process large imagery in 512 x 512 windows with 64–128 px overlap.
4. Pad boundary tiles rather than stretching them.
5. Blend **logits/probabilities**, not final class IDs, using a Hann/Gaussian weight window to suppress seams.
6. Batch tiles where memory allows.
7. Restore the result to the exact source dimensions.
8. Export:
   - single-band class-ID GeoTIFF;
   - colorized preview and overlay;
   - CSV/JSON class areas;
   - optional GeoPackage/GeoJSON polygons for buildings/agriculture/tree cover;
   - polygon area in square metres only when the CRS permits valid area calculation.
9. Add tests proving that output bounds, dimensions, CRS, and transform equal the source.

**Gate:** A checkerboard or synthetic image must reveal no missing tiles, coordinate shift, or visible seam caused by stitching.

## Phase 3 — Establish an honest evaluation set

Use two evaluation lanes:

### Lane A: reproducible benchmark

- Use the official OpenEarthMap validation/test material under its license.
- Recreate the label mapping carefully; verify whether zero is background or ignore.
- Report overall mIoU, macro F1, pixel accuracy, and per-class IoU/F1.
- Save the confusion matrix.

### Lane B: local/domain-transfer check

- Select imagery representative of the final demonstration geography and sensor.
- Label a small but geographically diverse holdout set. Twenty to thirty full tiles is acceptable for a course validation pilot; more is preferable.
- Ensure the holdout never participates in fine-tuning or INT8 calibration.
- Document annotation rules and ambiguous cases.

**Gate:** Decide on fine-tuning only after obtaining baseline metrics and visual error categories on Lane B.

## Phase 4 — Fine-tune only if evidence justifies it

Fine-tune when local imagery has clear domain shift or critical road/building IoU is inadequate. Do not fine-tune merely to add activity to the report.

Recommended starting recipe:

- Initialize from the SatLens checkpoint, not from generic ImageNet MiT-B0.
- Native 512 x 512 crops; do not resize a large scene into one square.
- AdamW; encoder LR about `1e-5`, decoder LR about `1e-4`.
- Weighted cross-entropy plus Dice loss.
- Flips, 90-degree rotations, and mild brightness/color augmentation.
- Early stopping on validation mIoU.
- 10–20 initial epochs with fixed seed; extend only if validation is still improving.
- Use geographic train/validation partitions.

Run at least these comparisons on the same holdout:

1. Released checkpoint, no training.
2. Decoder-only adaptation.
3. Full-model fine-tuning, if enough labelled data exist.

Keep the simplest model whose improvement is repeatable and meaningful. Report negative results too.

## Phase 5 — Export and quantize

Perform this after selecting the final FP32 checkpoint.

1. Export a fixed 512 x 512 ONNX model first; dynamic shapes are optional later.
2. Compare PyTorch and ONNX logits on at least 20 tiles. Record maximum/mean absolute error and mask agreement.
3. Establish FP32 ONNX and FP16 baselines.
4. Create a calibration set of roughly 100–300 representative **training-only** tiles.
5. Apply static INT8 post-training quantization with ONNX Runtime or OpenVINO. Quantize convolution and linear operations where the runtime supports them.
6. If PTQ damages accuracy materially, try quantization-aware fine-tuning; do not start with QAT.
7. Benchmark after warm-up with batch size 1:
   - serialized model size;
   - cold-start time;
   - median and p95 tile latency;
   - throughput;
   - peak RAM;
   - overall and per-class IoU/F1.
8. Run the benchmark on the actual target small machine when available. Desktop-only numbers must be labelled as desktop results.

Suggested acceptance target: INT8 should reduce model storage by about 3–4x versus FP32, improve CPU latency or memory meaningfully, lose no more than roughly 1–1.5 mIoU points overall, and avoid a large road/building IoU collapse. Treat these as project targets, not guaranteed results.

## Phase 6 — Integrate the project story

Produce one combined example that can display:

- SatLens land-cover mask and area statistics;
- Sarah's oriented vehicle boxes where applicable;
- georeferenced overlays on the same source image;
- a concise JSON result containing model versions, input metadata, detected classes, areas, and timing.

Keep the two models modular. A failure in vehicle detection must not break land-cover inference.

## Phase 7 — Professor-ready evidence package

The final report/notebook should contain:

1. Problem definition and why semantic segmentation fits the task.
2. SegFormer-B0 architecture diagram and parameter breakdown.
3. Dataset, licences, label definitions, and leakage-resistant splits.
4. Baseline results before any local training.
5. Fine-tuning decision and ablation results.
6. FP32/FP16/INT8 size–latency–accuracy table.
7. Per-class IoU/F1 and confusion matrix.
8. Good examples and at least five categorized failure examples.
9. Geospatial output demonstration with CRS and scale.
10. Limitations: sensor/resolution shift, shadows, seasonal effects, class ambiguity, and no house/tall-building distinction.
11. Reproduction instructions from a clean environment.

Prefer a compact quantitative report over many screenshots. Every headline claim should point to a saved metric, configuration, or reproducible command.

## Definition of done

- Clean install and one-command demo work.
- Model revision and dependencies are pinned.
- Large GeoTIFF inference preserves coordinates and has no obvious seams.
- Baseline metrics are reproduced on a documented split.
- Fine-tuning is performed only if the baseline evidence supports it.
- ONNX output parity is measured.
- FP32/FP16/INT8 are benchmarked on identical inputs.
- Raw masks, overlays, metrics, benchmark data, and error analysis are saved.
- Unit tests cover tiling, georeferencing, metrics, and model parity.
- README, notebook, model card, and final summary are clear enough for the professor to reproduce the work.

## First task for the assigned agent

Implement Phases 1 and 2 only, with tests. Return the exact checkpoint revision, environment lock/pins, model configuration, a working CLI for tiled GeoTIFF inference, sample artifacts, and any discrepancies found in the upstream checkpoint or label mapping. Do not begin training or quantization until those outputs have been reviewed.
