# Ready-made model research — non-vehicle part

## What Sarah already completed

Sarah's notebook handles **vehicles only**. It fine-tunes YOLO11n-OBB on VEDAI and reports **95.38% mAP@50** and **73.26% mAP@50–95** on the held-out test fold. The clearest complement is therefore semantic segmentation of roads, buildings, vegetation, and crops.

## Recommended approach

Use an OpenEarthMap semantic-segmentation checkpoint as the main model, without training. It produces a pixel map with eight classes: bare land, rangeland, developed space, road, tree, water, agriculture, and building. These classes directly cover streets, crops, buildings, plants/trees, and forests (tree regions can be grouped as forest cover).

The accuracy-first candidate is **KAO-TerraMind-C-OpenEarthMap**:

- Ready checkpoint plus tiled inference script; no dataset preparation or training is required.
- Apache-2.0 model license.
- Self-reported OpenEarthMap test results: **62.96% mIoU**, **77.04% overall accuracy**. Per-class F1: building **86.64%**, agriculture **84.41%**, tree **81.73%**, road **72.75%**.
- Designed for high-resolution RGB imagery around **0.25–0.5 m/pixel**. Results will weaken if our images have a very different resolution or sensor.
- Repository: https://huggingface.co/kaopanboonyuen/KAO-TerraMind-C-OpenEarthMap

This gives the project a clean combined story: **Sarah's oriented vehicle detections + our dense land-cover map**, with areas/percentages and map overlays derived from the masks.

The small-machine candidate is **[SatLens SegFormer-B0](https://github.com/boehnen/satlens)**. It predicts the same OpenEarthMap class family, has only **3.72M parameters**, and reports **59.6% validation mIoU**. Its public [Hugging Face weights](https://huggingface.co/boehnen/satlens-segformer) are MIT-licensed. The reported mIoU is only 3.36 points below KAO-C while the network has roughly 32 times fewer parameters, making it the most promising final deployment model. Use the weights, but rebuild the demo input pipeline: its current frontend displays Esri imagery while the backend code fetches rendered OpenStreetMap tiles and resizes the entire viewport to 512 x 512, which is not a sound satellite-mapping inference path.

**Selection rule:** first run KAO-C and SatLens on the same representative images. Choose KAO-C if its visible/local validation gain is meaningful; otherwise choose SatLens because it is dramatically smaller and easier to deploy.

## Other useful ready-made options

| Option | Best use | Verdict |
|---|---|---|
| [LoveDA HRNet checkpoints](https://github.com/open-mmlab/mmsegmentation/blob/main/configs/hrnet/README.md) | Building, road, forest, and agriculture baseline | Mature framework and downloadable weights, but lower reported LoveDA mIoU (up to 51.42%) and fewer useful classes. |
| [SamGeo](https://github.com/opengeos/segment-geospatial) | Text-prompt experiments such as “building” or “tree”; exports GeoTIFF/GeoJSON | No training and very flexible, but less consistent than a fixed land-cover model. Best as a bonus demo, not the main scored pipeline. |
| [Satlas/SatlasPretrain](https://github.com/allenai/satlas) | A future custom model or unusual landmark classes | Strong remote-sensing foundation model, but its authors position the base weights mainly for downstream fine-tuning. Keep this as the last resort if the ready models fail on our imagery. |

## Tall buildings and houses

An overhead RGB segmentation model usually identifies the **building footprint**, not dependable building height or whether the building is a house. Do not invent those labels from the land-cover mask alone.

For a higher-quality project, overlay the predicted building footprints with an existing height/product layer:

- [Google Open Buildings 2.5D Temporal](https://sites.research.google/gr/open-buildings/temporal): ready annual building-presence/count/height rasters for 2016–2023 in covered Global South regions. Google reports an effective 4 m output and about 1.5 m height MAE in limited checks, but warns that tall-building errors and geographic coverage are limitations. The data are open; the model itself is access-by-request.
- [Microsoft Global ML Building Footprints](https://github.com/microsoft/GlobalMLBuildingFootprints): global footprint polygons, some with estimated height and confidence. Coverage of height fields must be checked for the chosen study area.
- [SHAFTS](https://github.com/LllC-mmd/SHAFTS): public pretrained height/footprint model, but it needs Sentinel imagery plus SRTM and is comparatively heavy/coarse. Use only if a genuine height-inference model is required.

A defensible rule is then: building mask + available height/levels -> tall building above a stated threshold; low-rise footprint + residential/context evidence -> possible house. Label the latter as an estimate, not ground truth.

## Final choice

1. Test **KAO-TerraMind-C** (accuracy-first) and **SatLens SegFormer-B0** (edge-first) on identical images, with no training.
2. Add a height/footprint overlay only if the selected location has usable coverage.
3. Fine-tune TerraMind only if a small validation sample proves that the ready checkpoint does not transfer to our imagery.

## Quantization/deployment note

Quantization should be phase two, after confirming prediction quality:

- **SatLens SegFormer-B0:** about 15 MB in FP32 by parameter count, roughly 7.5 MB in FP16 or 3.7 MB in INT8 before packaging overhead. SegFormer is explicitly supported by Hugging Face's ONNX exporter, and ONNX Runtime/OpenVINO support calibrated INT8. This is the safest edge path.
- **KAO-TerraMind-C:** about 480 MB FP32, 240 MB FP16, or 120 MB INT8 by parameter count. It uses a custom TerraTorch/UperNet stack and has no documented ready ONNX/edge export in the model card, so deployment risk is much higher.
- **Sarah's YOLO11n-OBB:** only 2.65M parameters in the notebook. Ultralytics officially supports OBB export to ONNX, OpenVINO, and TensorRT with calibrated INT8, so the vehicle side is already edge-friendly.

For the professor, the strongest experiment is to report **FP32 versus INT8 model size, latency, and accuracy/IoU on the same small validation set**. Do not claim that quantization is lossless until it is measured.

Reported metrics above come from different datasets/protocols and should not be compared as if they were one leaderboard. For the final report, manually label a small local test set (even 20–30 tiles) and report IoU/F1 on that sample; this validates transfer without training a new model.
