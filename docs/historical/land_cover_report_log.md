# Historical working log

This file records project development, including preliminary runs and plans that later changed. It is retained as history. For final methods and results, use the merged submission report, reports/cnn_loveda/int8_ptq_v1/, reports/segformer/deployment_full/, reports/vehicle/int8_ptq/ and shared_demo/.

---

# Land-cover report log

## Completed: preliminary baseline

Evidence: inspected local `train_baseline_colab.py`; user-shared Colab outputs confirm Drive files exist and show saved `history.csv`. Checkpoint contents and per-class metrics have not yet been inspected.

- Dataset: LoveDA. Download source recorded in setup notebook: https://zenodo.org/records/5706578 ; dataset repository: https://github.com/Junjue-Wang/LoveDA . Source details and reuse terms still to be reviewed for the report.
- Runtime: user output confirms Tesla T4 GPU.
- Files: Train.zip, Val.zip, experiment.json, history.csv, metrics.csv, best.pt, latest.pt, training_curves.png, urban_prediction.png, rural_prediction.png were found in Drive. Existing downloads and baseline preserved.
- Source code reused: existing project script `train_baseline_colab.py`; architecture supplied by Segmentation Models PyTorch; ImageNet-pretrained ResNet18 encoder.
- Architecture: U-Net, ResNet18 encoder, RGB input, seven output classes. All model parameters trained.
- Split procedure in source: seed 490; sorted filenames shuffled separately for Urban and Rural with random.Random(490). 80 images/domain from Train (160 total); 20/domain from Val (40 total). Exact saved filenames in experiment.json still to inspect. No independent test evaluated.
- Preprocessing: RGB / 255; ImageNet mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]. Raw labels 1–7 mapped to 0–6; raw 0 mapped to ignore index 255.
- Sampling: four random 256x256 training crops per image/epoch; independent horizontal and vertical flips with probability 0.5. Validation uses five fixed crops/image (four corners and center).
- Hyperparameters: five epochs, batch size 8, AdamW, learning rate 0.0003, weight decay 0.0001, ordinary cross-entropy with ignore index 255. No scheduler in source.
- Checkpoint selection: highest validation mean IoU, computed from pooled crop confusion counts across classes with nonzero union.

### Verified saved training history

| Epoch | Training loss | Validation mean IoU |
|---|---|---|
| 1 | 1.599464 | 0.233988 |
| 2 | 1.289619 | 0.278373 |
| 3 | 1.250073 | 0.293598 |
| 4 | 1.193346 | 0.318817 |
| 5 | 1.209947 | 0.298442 |

Interpretation: loss generally decreased and validation mean IoU improved through epoch 4. Both worsened slightly at epoch 5. Epoch 4 is the best by the declared validation criterion. One declining epoch alone does not establish overfitting. Mean IoU is not pixel accuracy.

Limitations: small subset; crop-based validation; validation also used for checkpoint selection; no independent test result; five epochs; exact package versions and saved split manifest pending inspection. Source resume logic does not restore RNG states, so interrupted training may differ from uninterrupted training.

Saved figures found: training_curves.png, urban_prediction.png, rural_prediction.png in MyDrive/EECE490_Project/baseline_unet_v1. Figures have not yet been visually reviewed in this walkthrough.

### Verified per-class baseline results

User-shared Colab output of metrics.csv confirms:

| Class | IoU |
|---|---|
| Background | 0.390232 |
| Building | 0.358804 |
| Road | 0.157560 |
| Water | 0.413976 |
| Barren | 0.112575 |
| Forest | 0.331307 |
| Agriculture | 0.467263 |
| Mean IoU | 0.318817 |

Interpretation: agriculture and water have the strongest predicted-region overlap with their respective ground-truth regions; barren land and roads have the weakest. These scores do not establish the causes of errors, class frequencies, or confusion between specific classes. Qualitative prediction review is next.

## Accepted protocol — implementation/execution pending

User supplied and requested the following protocol after evaluator feedback:

- All 2522 official Train images: Urban 1156, Rural 1366.
- Tuning validation from official Val: Urban 271, Rural 398 (669 total), retaining every original baseline validation image.
- Locked local test from official Val: Urban 406, Rural 594 (1000 total).
- Check geographic/neighbor metadata before finalizing random selection; if available, use grouped allocation and report any conflict with exact requested counts rather than separating neighbors to force counts. Geographic independence has not been verified.
- Seed 490 and exact filenames; pair/existence/uniqueness/domain-count/disjointness checks. Audit mask values, dimensions and per-domain pixel frequencies/class presence for Train and tuning validation only. Locked test may receive structural existence/count checks; no test pixel statistics, visual inspection or scoring before experiment choices are final.
- Raw no-data 0 -> ignore index 255; raw classes 1..7 -> classes 0..6. Ignore no-data in cross-entropy, Dice, and confusion counts. Final details to verify through implementation and audits.
- New baseline: ImageNet-pretrained U-Net/ResNet18; all Train; 512x512 crops; full-image validation; AdamW; AMP; learning-rate decay; best and final checkpoints; validation-based stopping.
- Primary comparison: ordinary cross-entropy vs cross-entropy plus Dice. Architecture, split, initial state, random sampling/augmentations, optimizer, scheduler and maximum training budget held constant. Several paired seeds preferred; one seed explicitly preliminary.
- Identical augmentation policy in both arms: image/mask matched flips, 90-degree rotations, scale/crop (nearest-neighbor for masks), mild image-only color changes.
- Stronger models and test-time augmentation deferred until after pipeline and primary comparison. No training implementation approved or executed in this walkthrough.
- Report full-image pooled class IoUs and mIoU, domain-specific metrics, confusion matrix, full-resolution examples and failures. Final test locked through model/loss/augmentation/stopping decisions.

Superseded proposals (not completed experiments): 800/40/40 and 2522/400/1269 splits; class-weighted CE as primary alternative; arbitrary fixed ten-epoch budget. Preserve any pre-existing files; do not execute the old split cell.

Baseline wording remains: epoch 4 was the best observed checkpoint in five epochs. Epoch 5 alone does not establish overfitting.

## Unsuccessful experiments

None reported so far. Epoch 5's lower validation score is retained above as part of the completed baseline.

## Current notebook progress

- Extraction completed in Colab: Train/Urban 1156, Train/Rural 1366, Val/Urban 677, Val/Rural 992 (user-provided output). Total Train 2522; total Val 1669.
- User agreed that upcoming training should use 512x512 crops. Existing baseline remains 256x256. Proposed batch size 4 requires a memory/runtime check. Reference LoveDA training config uses RandomCrop(512,512): https://github.com/Junjue-Wang/LoveDA/blob/master/Semantic_Segmentation/configs/base/loveda.py . This is a proposed setup, not a completed new experiment.
- User requested skipping further qualitative inspection of the confusing urban crop. Possible annotation/alignment concern remains unverified; no claim of incorrect labels is established.
- Next step: select and persist new split manifest; execution and exact selections pending user output.

1. Introduction and completed Drive/GPU/file check.
2. Library explanation and import cell supplied; successful import output not yet shared.
3. Reviewing the preliminary baseline: history output verified. Per-class results are the next inspection.

Presentation deferred at user's request. Notebook work proceeds one manageable cell at a time, with explanations and interpretations.

## Revised final project protocol (2026-11-28)

- Current scope: complete U-Net with ImageNet-pretrained ResNet18 first. MobileNetV2 and INT8 quantization are deferred until this model is complete and verified.
- Final saved split: all 2522 official Train images; 669 tuning-validation images (271 Urban, 398 Rural) from official Val; remaining 1000 images locked for later final testing (406 Urban, 594 Rural). The original 40 baseline-validation images remain in tuning validation. Filenames saved to `MyDrive/EECE490_Project/land_cover_final_split.json`; images were not copied.
- Locked-test pixels and masks have not been inspected or scored.
- CPU runtime is used for extraction, split construction, and mask auditing. GPU is reserved for model training and accelerated validation.

### Completed mask audit

User-reported notebook output confirms that all 3191 training and tuning-validation selections have a corresponding same-named mask. The raw labels found across those masks were exactly `[0, 1, 2, 3, 4, 5, 6, 7]`. This supports the planned conversion of raw no-data `0` to ignore index `255`, and raw land-cover labels `1..7` to model targets `0..6`. The conversion itself is the next verification step.

### U-Net/ResNet18 notebook progress

- Model: Segmentation Models PyTorch U-Net with ImageNet-pretrained ResNet18 encoder, three RGB inputs and seven output classes.
- User-reported construction output: 14,329,079 total parameters; all 14,329,079 trainable.
- Construction was performed on CPU; the pretrained encoder weights downloaded successfully. The displayed unauthenticated Hugging Face Hub warning did not prevent loading.
- Final model training has not started. Cross-entropy plus Dice loss, full-image validation, optimizer, scheduler, checkpointing, and training remain to be defined and executed.

### U-Net/ResNet18 training in progress

User-reported Colab output on a CUDA runtime confirms training has begun with the agreed setup. The notebook saves a new best checkpoint and a recoverable latest checkpoint after completed epochs.

| Epoch | Training loss | Validation mIoU | Validation pixel accuracy | Learning rate |
|---|---:|---:|---:|---:|
| 1 | 2.0095 | 0.3343 | 0.5693 | 0.000300 |
| 2 | 1.7596 | 0.3383 | 0.5382 | 0.000300 (rounded display) |
| 3 | 1.6358 | 0.3832 | 0.5877 | 0.000299 |
| 4 | 1.5604 | 0.3955 | 0.6086 | 0.000297 |
| 5 | 1.4962 | 0.3785 | 0.5641 | 0.000295 |
| 6 | 1.4252 | 0.4430 | 0.6735 | 0.000293 |
| 7 | 1.3911 | 0.4189 | 0.6420 | 0.000289 |
| 8 | 1.3940 | 0.4019 | 0.6364 | 0.000286 |

Interpretation to date: average training loss decreased substantially from 2.0095 at epoch 1 to 1.3911 at epoch 7, then changed negligibly to 1.3940 at epoch 8. This small fluctuation is expected with random crops and augmentation and is not evidence of a failure. Validation mIoU reached its current best of 0.4430 at epoch 6; epochs 7 and 8 were lower, so the epoch-6 best checkpoint remains preserved. Two lower validation epochs are insufficient to conclude overfitting; the agreed patience of 10 validation checks controls stopping. Epoch 9 was running when these results were reported.

Later user-reported results show a new best at epoch 14:

| Epoch | Training loss | Validation mIoU | Validation pixel accuracy | Learning rate |
|---|---:|---:|---:|---:|
| 14 | 1.2377 | 0.4868 | 0.6771 | 0.000253 |
| 15 | 1.2244 | 0.4437 | 0.6554 | 0.000246 |
| 16 | 1.2075 | 0.4814 | 0.6709 | 0.000238 |
| 17 | 1.1901 | 0.4600 | 0.6579 | 0.000230 |
| 18 | 1.1795 | 0.4543 | 0.6574 | 0.000222 |
| 19 | 1.1662 | 0.4275 | 0.6191 | 0.000214 |

Interpretation at epoch 20 in progress: epoch 14 remains the best observed checkpoint. Training loss continued to fall while validation mIoU and pixel accuracy were lower across epochs 15–19 (with a partial recovery at epoch 16), which is consistent with emerging overfitting but may still include optimization fluctuation. The agreed early-stopping patience remains active; no manual intervention was made. If no new best occurs, the patience counter should stop after ten consecutive non-improving validation checks, preserving epoch 14.

Training completed through epoch 24 and stopped according to the agreed patience of 10 validation checks:

| Epoch | Training loss | Validation mIoU | Validation pixel accuracy | Learning rate |
|---|---:|---:|---:|---:|
| 20 | 1.1631 | 0.4637 | 0.6481 | 0.000205 |
| 21 | 1.1415 | 0.4819 | 0.6729 | 0.000196 |
| 22 | 1.1291 | 0.4845 | 0.6744 | 0.000187 |
| 23 | 1.1125 | 0.4524 | 0.6593 | 0.000178 |
| 24 | 1.1207 | 0.4784 | 0.6711 | 0.000169 |

Final training outcome: early stopping triggered after epoch 24 because no epoch from 15 through 24 exceeded the epoch-14 validation mIoU. Validation performance recovered substantially at epochs 21, 22 and 24, so the earlier decline was partly optimization fluctuation; nevertheless, the best observed checkpoint remains epoch 14 with validation mIoU `0.4868473708629608` (displayed as 0.4868) and pixel accuracy 0.6771. The last-epoch checkpoint is preserved separately, but all subsequent evaluation must load the epoch-14 `best_model.pt` checkpoint.
