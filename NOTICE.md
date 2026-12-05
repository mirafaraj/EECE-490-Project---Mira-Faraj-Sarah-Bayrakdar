# Third-party sources and notices

This project is by Mira Faraj and Sarah Bayrakdar for EECE 490. The following upstream datasets, models and software retain their own notices and conditions.

## Datasets

- **LoveDA**: Junjue Wang and coauthors, *LoveDA: A Remote Sensing Land-Cover Dataset for Domain Adaptive Semantic Segmentation* (2021). The supplied dataset documentation states academic use. Source and conditions: https://github.com/Junjue-Wang/LoveDA.
- **VEDAI**: Sébastien Razakarivony and Frédéric Jurie, *Vehicle Detection in Aerial Imagery: A Small Target Detection Benchmark*. The experiment uses the 1024-pixel RGB release, converts annotations to four-corner labels and groups categories into one vehicle class. Dataset and attribution: https://downloads.greyc.fr/vedai/. Publisher terms: https://downloads.greyc.fr/vedai/TermsandConditionsofUseVeDAI2014.pdf.
- **OpenEarthMap**: source data used for the separate U-Net pretraining and pretrained SegFormer study. Release and accompanying conditions: https://zenodo.org/records/7223446.

## Models and software

- **SatLens SegFormer**: public checkpoint `boehnen/satlens-segformer`, pinned revision `19cdd879e535d76e7fcbbd1e8b54dac9c1da90d6`. The supplied model record identifies MIT licensing. Retain its model card, attribution and applicable license text with redistributed artifacts. Sources: https://huggingface.co/boehnen/satlens-segformer and https://github.com/boehnen/satlens.
- **Ultralytics YOLO11n-OBB**: pretrained DOTA-v1 starting model, fine-tuned by the team on VEDAI. Original export metadata identifies the AGPL-3.0 license and links https://ultralytics.com/license. Source: https://github.com/ultralytics/ultralytics. Retain the original metadata and upstream notices.
- PyTorch, torchvision, segmentation_models_pytorch, Transformers, ONNX, ONNX Runtime, OpenVINO, NNCF and other dependencies retain their respective upstream licenses. Their package distributions provide the applicable license texts.

The original trained U-Net and fine-tuned vehicle weights, and their quantized exports, preserve the experiment identities recorded in the manifests. This notice records third-party provenance and does not grant a new license over upstream material.
