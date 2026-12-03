# Phase 3 honest baseline evaluation

## Reproducible benchmark lane

The unchanged checkpoint revision
`19cdd879e535d76e7fcbbd1e8b54dac9c1da90d6` was evaluated on 28 real,
manually labelled OpenEarthMap tiles from seven regions in the checkpoint
author's deterministic validation holdout. The subset contains 26,661,520
pixels across 650×650, 1000×1000, and 1024×1024 source tiles. It is downloaded
by HTTP range requests from the immutable 9.1 GB Zenodo archive; the complete
archive is not committed.

Headline metrics average foreground IDs 1–8, matching SatLens:

| Metric | Result |
|---|---:|
| Foreground mIoU | **59.65%** |
| Foreground macro F1 | **73.63%** |
| Foreground pixel accuracy | **76.24%** |
| All-class pixel accuracy | **76.35%** |

| Class | IoU | F1 |
|---|---:|---:|
| Bareland | 37.31% | 54.34% |
| Rangeland | 50.37% | 67.00% |
| Developed space | 50.81% | 67.38% |
| Road | 44.66% | 61.74% |
| Tree | 71.12% | 83.12% |
| Water | 80.13% | 88.97% |
| Agriculture | 67.94% | 80.91% |
| Building | 74.82% | 85.59% |

The subset mIoU is consistent with the upstream reported validation mIoU of
59.6%, but it must not be treated as an independent reproduction of the full
269-tile holdout or the hidden leaderboard test set.

## Timing

Measured on Windows 11, AMD64 Family 25 Model 116, PyTorch 2.9.1 CPU build,
eight Torch threads, batch size 1 for the 512×512 tile microbenchmark:

| Measurement | Result |
|---|---:|
| Model load | 8.344 s |
| 512×512 tile median | 541.8 ms |
| 512×512 tile p95 | 569.9 ms |
| Full tiled image median | 2.089 s |
| Full tiled image p95 | 2.253 s |

Five warm-ups were excluded and tile latency uses 30 timed runs. Tile timing includes processor normalization and model
inference. Full-image timing includes tiled inference and logit blending but not
disk image decoding. No CUDA GPU is installed, so GPU timing is explicitly **not
measured** and is not estimated.

## Errors and examples

The raw confusion matrix is in `reports/phase3_confusion_matrix.csv`, with a
row-normalized visualization in `reports/phase3_confusion_matrix.png`. Top-three
success and bottom-five failure panels are under
`outputs/phase3_openearthmap/examples/`; selection is deterministic by per-image
foreground mIoU. Dominant error categories include tree↔rangeland,
road↔developed space, agriculture↔rangeland, and building↔developed space.

## Gate decision

The OpenEarthMap baseline is credible and matches the reported aggregate result,
but it does not answer local transfer. The proposed 24-site Lebanon pilot is
prepared in `configs/local_pilot_manifest.csv`; licensed imagery and independent
human labels are still required. Therefore the Phase 4 decision is **pending**:
do not train, export the final ONNX model, or calibrate INT8 yet.
