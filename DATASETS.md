# Dataset sources and exact downloads

The shared demo includes its two sample images. Download the datasets below only for training or labelled evaluation. Keep the recorded split/calibration manifests unchanged when reproducing the reported results.

## LoveDA

- [Official project, paper and label definitions](https://github.com/Junjue-Wang/LoveDA)
- [Original Zenodo release](https://zenodo.org/records/5706578)
- [Train.zip](https://zenodo.org/records/5706578/files/Train.zip?download=1)
- [Val.zip](https://zenodo.org/records/5706578/files/Val.zip?download=1)

The experiment uses all 2,522 official training images. Official Val provides 669 tuning-validation and 1,000 project-defined locked-test images, saved with seed 490 in [configs/land_cover_final_split.json](configs/land_cover_final_split.json). The official hidden-test images are unnecessary for these reported scores because their masks were unavailable locally. CNN calibration uses 100 training images, with IDs in [calibration_manifest.json](reports/cnn_loveda/int8_ptq_v1/calibration_manifest.json).

Extract with the original Train/Urban, Train/Rural, Val/Urban and Val/Rural directories, each containing images_png and masks_png. Preserve filenames. Raw labels 1–7 become classes 0–6; raw 0 is ignored. Credit Junjue Wang and coauthors and follow the academic-use conditions on the official project page.

## OpenEarthMap

- [Official project](https://open-earth-map.org/)
- [Dataset release](https://zenodo.org/records/7223446)
- [OpenEarthMap.zip, original archive](https://zenodo.org/api/records/7223446/files/OpenEarthMap.zip/content)

Two separate experiments use this dataset. Additional U-Net pretraining used its saved 2,334/353 train/validation source split. The unchanged pretrained SegFormer study used the checkpoint author's 269-image holdout and 32 disjoint training-only calibration images. These are different protocols.

For the exact SegFormer membership and acquisition procedure, see [scripts/download_deployment_data.py](scripts/download_deployment_data.py), [deployment_colab_paths.json](configs/deployment_colab_paths.json), and [the final experiment log](reports/segformer/deployment_full/experiment_log.json). The script records archive members and hashes and can read the archive remotely or from a supplied local file. The U-Net transfer notebook and separate full source package retain the pretraining split configuration. Preserve the release's region-specific source credits and conditions.

## VEDAI, 1024-pixel colour release

- [Official dataset, citation and download page](https://downloads.greyc.fr/vedai/)
- [Annotations1024.tar](https://downloads.greyc.fr/vedai/Annotations1024.tar)
- Image archive parts: [001](https://downloads.greyc.fr/vedai/Vehicules1024.tar.001), [002](https://downloads.greyc.fr/vedai/Vehicules1024.tar.002), [003](https://downloads.greyc.fr/vedai/Vehicules1024.tar.003), [004](https://downloads.greyc.fr/vedai/Vehicules1024.tar.004), [005](https://downloads.greyc.fr/vedai/Vehicules1024.tar.005)
- [Publisher terms of use](https://downloads.greyc.fr/vedai/TermsandConditionsofUseVeDAI2014.pdf)

All five image parts form one archive and must be joined in numerical order. The original vehicle notebook downloads, joins and extracts them. Use the RGB files ending in _co.png; the preparation step assigns eight-digit image IDs. This project groups all annotated categories into one vehicle class.

The selected official folds provide 968 training, 121 validation and 121 test images, with 366 labelled test vehicles. Test follows fold01test.txt; validation follows fold02test.txt within the fold01 training pool and is removed from training. Original INT8 calibration uses 320 training images, seed 42. Exact ID manifests are inside shared_demo/EECE490_Shared_Assets.zip and Sarah's separately supplied run kit. See [the vehicle notebook](notebooks/vehicle/Sarah_VEDAI_YOLO11n_OBB.ipynb) and [matched export records](reports/vehicle/int8_ptq/quantization_results.json).

Credit Sébastien Razakarivony and Frédéric Jurie. Dataset attribution and upstream model/software notices are collected in [NOTICE.md](NOTICE.md). Dataset archives are not included in Git.
