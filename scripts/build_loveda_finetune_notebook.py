"""Build a Colab notebook for a small, honest LoveDA adaptation preview."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def markdown(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(source: str):
    return nbf.v4.new_code_cell(source.strip())


def build(path: Path) -> None:
    notebook = nbf.v4.new_notebook()
    notebook["metadata"] = {
        "accelerator": "GPU",
        "colab": {"name": "LoveDA subset fine-tuning preview", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10+"},
    }
    notebook["cells"] = [
        markdown("""
# SatLens SegFormer fine-tuning on a LoveDA subset

This Colab notebook answers a narrow question: **does a small amount of LoveDA fine-tuning improve the unchanged SatLens checkpoint on held-out LoveDA images?** It keeps the existing nine-output head, trains on a deterministic subset of the official LoveDA training split, and evaluates on a deterministic subset of the official validation split before and after training.

The score is **compatible-class mIoU**, not the project's nine-class OpenEarthMap mIoU. LoveDA has no `rangeland` or `developed` annotation, so those classes are excluded. This preview does not replace the untouched 269-image OpenEarthMap evaluation or a future Lebanon evaluation.

Large data stays under `/content`, Colab's temporary disk. Only the small result JSON or approximately 15 MB checkpoint needs to be downloaded or copied to Drive.
"""),
        markdown("""
## What you need from the other Drive account

Use one of these approaches:

1. **Recommended:** share the LoveDA folder from the owner account to the current account, then choose **Organize → Add shortcut** and place that shortcut in the current account's `My Drive`. Keep `SOURCE_MODE='mounted_drive'` and point `MOUNTED_DATASET_PATH` at the shortcut. The files continue to use the owner's storage; the shortcut uses essentially none of the current account's quota.
2. Alternatively, create a small ZIP in the owner account, set it to **Anyone with the link: Viewer**, choose `shared_zip`, and paste its Google Drive file ID. The ZIP is downloaded only to temporary Colab storage.

The default smoke run reads only 80 training images and 20 validation images from the mounted dataset. It does not copy the remaining LoveDA files.

The ZIP should ultimately contain paths resembling `Train/Urban/images_png/*.png`, `Train/Urban/masks_png/*.png`, `Val/Rural/images_png/*.png`, and `Val/Rural/masks_png/*.png`. Urban and rural folders are both discovered automatically.
"""),
        code("""
#@title 1. Configuration
SOURCE_MODE = "mounted_drive" #@param ["mounted_drive", "shared_zip"]
DRIVE_FILE_ID = "PASTE_SHARED_ZIP_FILE_ID" #@param {type:"string"}
MOUNTED_DATASET_PATH = "/content/drive/MyDrive/LoveDA" #@param {type:"string"}

TRAIN_IMAGES = 80 #@param {type:"integer"}
VAL_IMAGES = 20 #@param {type:"integer"}
EPOCHS = 1 #@param {type:"integer"}
BATCH_SIZE = 4 #@param {type:"integer"}
LEARNING_RATE = 5e-5 #@param {type:"number"}
TRAIN_ENCODER = False #@param {type:"boolean"}
SAVE_MODEL = False #@param {type:"boolean"}
SEED = 2026 #@param {type:"integer"}

MODEL_ID = "boehnen/satlens-segformer"
MODEL_REVISION = "19cdd879e535d76e7fcbbd1e8b54dac9c1da90d6"
WORK = "/content/loveda_work"
"""),
        markdown("""
## Runtime and installation

Select **Runtime → Change runtime type → T4 GPU**. Colab's preinstalled PyTorch is retained; only the lightweight notebook dependencies are installed.
"""),
        code("""
!pip -q install "transformers==4.57.3" "safetensors==0.7.0" "gdown==5.2.0"

import json, os, random, shutil, time, zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE)
assert DEVICE.type == "cuda", "Use a GPU runtime for training."
"""),
        markdown("""
## Acquire the dataset without using current-Drive storage

`shared_zip` downloads from the other account directly to `/content`. The current account needs only permission to view the shared file. Colab temporary storage disappears when the runtime is deleted, so save the final JSON/checkpoint before leaving.
"""),
        code("""
work = Path(WORK)
work.mkdir(parents=True, exist_ok=True)

if SOURCE_MODE == "shared_zip":
    assert DRIVE_FILE_ID != "PASTE_SHARED_ZIP_FILE_ID", "Paste the shared ZIP file ID."
    archive = work / "loveda.zip"
    !gdown --id "$DRIVE_FILE_ID" -O "$archive"
    assert archive.is_file() and archive.stat().st_size > 0, "Download failed."
    extract_root = work / "dataset"
    extract_root.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(extract_root)
    archive.unlink()  # recover temporary disk immediately
    DATA_ROOT = extract_root
else:
    from google.colab import drive
    drive.mount("/content/drive")
    DATA_ROOT = Path(MOUNTED_DATASET_PATH)

print("dataset root:", DATA_ROOT)
assert DATA_ROOT.exists()
"""),
        markdown("""
## Discover official Train/Val pairs and select reproducible subsets

The validation subset is sampled only from paths containing `Val`; it is never used for optimization. Image/mask values and pair membership are checked before model work.
"""),
        code("""
def discover_pairs(root: Path, split: str):
    split = split.lower()
    pairs = []
    mask_dir_names = {"masks_png", "masks", "labels", "labels_png"}
    image_dir_names = ("images_png", "images")
    for mask in root.rglob("*.png"):
        parts = [part.lower() for part in mask.parts]
        if split not in parts or mask.parent.name.lower() not in mask_dir_names:
            continue
        image = None
        for image_dir_name in image_dir_names:
            candidate = mask.parent.parent / image_dir_name / mask.name
            if candidate.is_file():
                image = candidate
                break
        if image is not None:
            pairs.append((image, mask))
    return sorted(set(pairs), key=lambda pair: str(pair[0]))

def deterministic_subset(items, count, seed):
    if count > len(items):
        raise ValueError(f"Requested {count} from only {len(items)} pairs")
    rng = random.Random(seed)
    selected = list(items)
    rng.shuffle(selected)
    return sorted(selected[:count], key=lambda pair: str(pair[0]))

all_train = discover_pairs(DATA_ROOT, "train")
all_val = discover_pairs(DATA_ROOT, "val")
train_pairs = deterministic_subset(all_train, TRAIN_IMAGES, SEED)
val_pairs = deterministic_subset(all_val, VAL_IMAGES, SEED + 1)

assert not ({p[0].name for p in train_pairs} & {p[0].name for p in val_pairs})
print("available train/val:", len(all_train), len(all_val))
print("selected train/val:", len(train_pairs), len(val_pairs))

for _, mask_path in (train_pairs[:3] + val_pairs[:3]):
    values = set(np.unique(np.asarray(Image.open(mask_path))).tolist())
    assert values <= set(range(8)), (mask_path, sorted(values))
"""),
        markdown("""
## LoveDA → existing SatLens label mapping

LoveDA native `0` is NoData and becomes `255` (ignored). Its seven semantic IDs map into the existing nine-class model as follows. `rangeland` and `developed` receive no LoveDA supervision.
"""),
        code("""
SATLENS_LABELS = ["background", "bareland", "rangeland", "developed", "road", "tree", "water", "agriculture", "building"]
LOVEDA_TO_SATLENS = {
    0: 255, # native LoveDA NoData
    1: 0,   # background
    2: 8,   # building
    3: 4,   # road
    4: 6,   # water
    5: 1,   # barren -> bareland
    6: 5,   # forest -> tree
    7: 7,   # agriculture
}
COMPATIBLE_FOREGROUND_IDS = [1, 4, 5, 6, 7, 8]
COMPATIBLE_ALL_IDS = [0, 1, 4, 5, 6, 7, 8]

def remap_mask(native):
    native = np.asarray(native, dtype=np.uint8)
    mapped = np.full(native.shape, 255, dtype=np.uint8)
    for source, target in LOVEDA_TO_SATLENS.items():
        mapped[native == source] = target
    return mapped

print({key: SATLENS_LABELS[value] if value != 255 else "ignore" for key, value in LOVEDA_TO_SATLENS.items()})
"""),
        markdown("""
## Load the unchanged pinned checkpoint

The baseline is evaluated before any gradient update. By default the encoder is frozen and the SegFormer decode head is adapted. This is a quick preview, not the final model-selection experiment.
"""),
        code("""
processor = SegformerImageProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
assert model.config.num_labels == 9
model.to(DEVICE)

if not TRAIN_ENCODER:
    for parameter in model.segformer.parameters():
        parameter.requires_grad = False

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"trainable parameters: {trainable:,}/{total:,}")
"""),
        markdown("""
## Training data: native 512×512 crops

Training uses random 512-pixel crops, flips, and 90-degree rotations. Large scenes are never resized into a square. The official validation images remain untouched and are evaluated in complete 512-pixel tiles.
"""),
        code("""
def pad_to_tile(image, mask, size=512):
    h, w = mask.shape
    pad_h, pad_w = max(0, size - h), max(0, size - w)
    if pad_h or pad_w:
        image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
    return image, mask

class LoveDACrops(Dataset):
    def __init__(self, pairs, size=512):
        self.pairs, self.size = pairs, size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        native = np.asarray(Image.open(mask_path), dtype=np.uint8)
        if native.ndim == 3:
            native = native[..., 0]
        image, native = pad_to_tile(image, native, self.size)
        h, w = native.shape
        row = random.randint(0, h - self.size)
        col = random.randint(0, w - self.size)
        image = image[row:row+self.size, col:col+self.size]
        native = native[row:row+self.size, col:col+self.size]
        if random.random() < 0.5:
            image, native = image[:, ::-1], native[:, ::-1]
        if random.random() < 0.5:
            image, native = image[::-1], native[::-1]
        turns = random.randrange(4)
        image, native = np.rot90(image, turns).copy(), np.rot90(native, turns).copy()
        pixels = processor(images=image, return_tensors="pt", do_resize=False)["pixel_values"][0]
        labels = torch.from_numpy(remap_mask(native).astype(np.int64))
        return {"pixel_values": pixels, "labels": labels}

train_loader = DataLoader(
    LoveDACrops(train_pairs), batch_size=BATCH_SIZE, shuffle=True,
    num_workers=0, pin_memory=True,
    generator=torch.Generator().manual_seed(SEED),
)
print("optimizer steps per epoch:", len(train_loader))
"""),
        markdown("""
## Full-image compatible-class evaluation

Every selected validation image is evaluated over its complete extent in 512×512 tiles. The foreground mIoU averages only `bareland`, `road`, `tree`, `water`, `agriculture`, and `building`.
"""),
        code("""
def tile_starts(length, size=512):
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, size))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts

def confusion_update(matrix, truth, prediction):
    valid = truth != 255
    encoded = truth[valid].astype(np.int64) * 9 + prediction[valid].astype(np.int64)
    matrix += np.bincount(encoded, minlength=81).reshape(9, 9)

def metrics(matrix, class_ids):
    tp = np.diag(matrix).astype(float)
    support = matrix.sum(axis=1).astype(float)
    predicted = matrix.sum(axis=0).astype(float)
    union = support + predicted - tp
    iou = np.divide(tp, union, out=np.full(9, np.nan), where=union > 0)
    selected = np.asarray([iou[i] for i in class_ids])
    return {
        "miou": float(np.nanmean(selected)),
        "per_class_iou": {SATLENS_LABELS[i]: None if np.isnan(iou[i]) else float(iou[i]) for i in class_ids},
    }

@torch.inference_mode()
def evaluate(pairs):
    model.eval()
    matrix = np.zeros((9, 9), dtype=np.int64)
    for number, (image_path, mask_path) in enumerate(pairs, 1):
        image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        native = np.asarray(Image.open(mask_path), dtype=np.uint8)
        if native.ndim == 3:
            native = native[..., 0]
        truth = remap_mask(native)
        prediction = np.zeros(truth.shape, dtype=np.uint8)
        rows, cols = tile_starts(image.shape[0]), tile_starts(image.shape[1])
        pending = []
        locations = []
        for row in rows:
            for col in cols:
                tile = image[row:row+512, col:col+512]
                original_h, original_w = tile.shape[:2]
                if original_h < 512 or original_w < 512:
                    tile = np.pad(tile, ((0, 512-original_h), (0, 512-original_w), (0, 0)), mode="reflect")
                pending.append(tile)
                locations.append((row, col, original_h, original_w))
                if len(pending) == BATCH_SIZE:
                    batch = processor(images=pending, return_tensors="pt", do_resize=False)["pixel_values"].to(DEVICE)
                    logits = F.interpolate(model(pixel_values=batch).logits, size=(512, 512), mode="bilinear", align_corners=False)
                    for output, (r, c, h, w) in zip(logits.argmax(1).cpu().numpy(), locations):
                        prediction[r:r+h, c:c+w] = output[:h, :w]
                    pending, locations = [], []
        if pending:
            batch = processor(images=pending, return_tensors="pt", do_resize=False)["pixel_values"].to(DEVICE)
            logits = F.interpolate(model(pixel_values=batch).logits, size=(512, 512), mode="bilinear", align_corners=False)
            for output, (r, c, h, w) in zip(logits.argmax(1).cpu().numpy(), locations):
                prediction[r:r+h, c:c+w] = output[:h, :w]
        confusion_update(matrix, truth, prediction)
        if number % 20 == 0 or number == len(pairs):
            print(f"evaluated {number}/{len(pairs)}")
    return {
        "compatible_foreground": metrics(matrix, COMPATIBLE_FOREGROUND_IDS),
        "compatible_with_background": metrics(matrix, COMPATIBLE_ALL_IDS),
        "confusion": matrix.tolist(),
    }
"""),
        code("""
# Baseline: unchanged SatLens checkpoint on the held-out LoveDA subset.
baseline = evaluate(val_pairs)
print(json.dumps(baseline["compatible_foreground"], indent=2))
"""),
        markdown("""
## Fine-tune

The default one decoder-only epoch over 80 images is intentionally a smoke experiment. LoveDA-only training can improve its compatible classes while harming the unsupported OpenEarthMap classes, so this checkpoint must not silently replace the primary model.
"""),
        code("""
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE, weight_decay=0.01,
)
scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
history = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    losses = []
    started = time.perf_counter()
    for step, batch in enumerate(train_loader, 1):
        pixels = batch["pixel_values"].to(DEVICE, non_blocking=True)
        labels = batch["labels"].to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=DEVICE.type == "cuda"):
            loss = model(pixel_values=pixels, labels=labels).loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))
        if step % 25 == 0 or step == len(train_loader):
            print(f"epoch {epoch}/{EPOCHS} step {step}/{len(train_loader)} loss={np.mean(losses[-25:]):.4f}")
    history.append({"epoch": epoch, "mean_loss": float(np.mean(losses)), "seconds": time.perf_counter() - started})
print(history)
"""),
        code("""
# Same images, mapping, tiling, and metric as the baseline.
adapted = evaluate(val_pairs)
before = baseline["compatible_foreground"]["miou"]
after = adapted["compatible_foreground"]["miou"]
print(f"compatible foreground mIoU before: {before:.4f}")
print(f"compatible foreground mIoU after:  {after:.4f}")
print(f"absolute change:                 {after-before:+.4f}")
print(json.dumps(adapted["compatible_foreground"]["per_class_iou"], indent=2))
"""),
        markdown("""
## Save small evidence artifacts

The JSON is tiny. The optional model directory is approximately the size of the original SatLens checkpoint and can be zipped and downloaded without storing the LoveDA images in the current Drive account.
"""),
        code("""
result = {
    "experiment": "LoveDA subset decoder adaptation preview",
    "model_id": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "seed": SEED,
    "train_images": len(train_pairs),
    "validation_images": len(val_pairs),
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "train_encoder": TRAIN_ENCODER,
    "metric_scope": "LoveDA-compatible SatLens foreground IDs 1,4,5,6,7,8 only",
    "mapping": {str(k): v for k, v in LOVEDA_TO_SATLENS.items()},
    "history": history,
    "baseline": baseline,
    "adapted": adapted,
    "miou_change": adapted["compatible_foreground"]["miou"] - baseline["compatible_foreground"]["miou"],
}
result_path = work / "loveda_subset_results.json"
result_path.write_text(json.dumps(result, indent=2))

print("result:", result_path, result_path.stat().st_size, "bytes")
archive_path = None
if SAVE_MODEL:
    checkpoint = work / "satlens_loveda_preview"
    model.save_pretrained(checkpoint, safe_serialization=True)
    processor.save_pretrained(checkpoint)
    archive_path = shutil.make_archive(str(checkpoint), "zip", checkpoint)
    print("checkpoint:", archive_path, Path(archive_path).stat().st_size / 2**20, "MiB")
"""),
        code("""
# Download the evidence you want before the Colab runtime is deleted.
from google.colab import files
files.download(str(result_path))
# Optional model download (uncomment):
# if archive_path is not None:
#     files.download(archive_path)
"""),
        markdown("""
## Interpretation gate

- A higher compatible-class mIoU means this small adaptation helped on the selected LoveDA validation subset.
- It does **not** establish improvement on the nine-class OpenEarthMap task or Lebanon imagery.
- Before adopting the checkpoint, evaluate it on the untouched 269-image OpenEarthMap holdout and compare all original classes, especially unsupported `rangeland` and `developed`.
- A final experiment should use multiple seeds and joint OpenEarthMap/LoveDA training if preservation of all nine classes matters.
"""),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, path)


if __name__ == "__main__":
    build(Path("notebooks/loveda_subset_finetune.ipynb"))
