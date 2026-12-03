"""Run in the existing Colab session after LoveDA has been extracted."""
from pathlib import Path
import csv
import json
import random
import time

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp

SEED = 490
EPOCHS = 5
BATCH_SIZE = 8
PATCH_SIZE = 256
CLASS_NAMES = ['Background', 'Building', 'Road', 'Water', 'Barren', 'Forest', 'Agriculture']
PALETTE = np.array([[180,180,180], [220,50,50], [255,215,0], [40,120,240],
                    [170,120,70], [20,120,40], [150,220,60]], dtype=np.uint8)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if not torch.cuda.is_available():
    raise RuntimeError('Enable a GPU under Runtime > Change runtime type before running this cell.')
device = torch.device('cuda')
print('GPU:', torch.cuda.get_device_name(0), flush=True)

data_dir = Path('/content/loveda')
drive_dir = Path('/content/drive/MyDrive/EECE490_Project')
if not drive_dir.is_dir():
    raise RuntimeError('Run the Google Drive connection cell from the setup notebook first.')
output_dir = drive_dir / 'baseline_unet_v1'
output_dir.mkdir(exist_ok=True)

# Select whole source images before sampling patches. Train and Val remain separate.
def select_images(split, per_domain):
    selected = []
    for domain in ['Urban', 'Rural']:
        paths = sorted(data_dir.glob(f'**/{split}/{domain}/images_png/*.png'))
        if not paths:
            raise FileNotFoundError(f'{split}/{domain} is missing. Finish the dataset extraction first.')
        random.Random(SEED).shuffle(paths)
        selected.extend(paths[:per_domain])
    for path in selected:
        mask = path.parent.parent / 'masks_png' / path.name
        if not mask.is_file():
            raise FileNotFoundError(mask)
    return selected

train_paths = select_images('Train', 80)
val_paths = select_images('Val', 20)
manifest = {'seed': SEED, 'train': [str(p.relative_to(data_dir)) for p in train_paths],
            'validation': [str(p.relative_to(data_dir)) for p in val_paths],
            'evaluation': 'Five fixed 256-pixel crops per validation image; subset evaluation only.',
            'architecture': 'U-Net, ImageNet-pretrained ResNet18 encoder',
            'epochs': EPOCHS, 'batch_size': BATCH_SIZE}
manifest_path = output_dir / 'experiment.json'
if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
    raise RuntimeError('Existing output belongs to a different experiment. Use a new output folder.')
manifest_path.write_text(json.dumps(manifest, indent=2))
print(f'Using {len(train_paths)} training images and {len(val_paths)} validation images.', flush=True)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

class LandCoverCrops(Dataset):
    def __init__(self, paths, training):
        self.paths = paths
        self.training = training
        self.repeats = 4 if training else 5

    def __len__(self):
        return len(self.paths) * self.repeats

    def __getitem__(self, index):
        path = self.paths[index // self.repeats]
        mask_path = path.parent.parent / 'masks_png' / path.name
        with Image.open(path) as source:
            width, height = source.size
            if width < PATCH_SIZE or height < PATCH_SIZE:
                raise ValueError(f'Image is smaller than the crop size: {path}')
            if self.training:
                left = random.randint(0, width - PATCH_SIZE)
                top = random.randint(0, height - PATCH_SIZE)
            else:
                positions = [(0, 0), (width-PATCH_SIZE, 0), (0, height-PATCH_SIZE),
                             (width-PATCH_SIZE, height-PATCH_SIZE),
                             ((width-PATCH_SIZE)//2, (height-PATCH_SIZE)//2)]
                left, top = positions[index % self.repeats]
            box = (left, top, left+PATCH_SIZE, top+PATCH_SIZE)
            image = np.array(source.convert('RGB').crop(box))
        with Image.open(mask_path) as source:
            mask = np.array(source.crop(box))
        if mask.ndim != 2 or not np.isin(mask, np.arange(8)).all():
            raise ValueError(f'Unexpected mask labels in {mask_path}')
        if self.training:
            if random.random() < 0.5:
                image, mask = np.fliplr(image), np.fliplr(mask)
            if random.random() < 0.5:
                image, mask = np.flipud(image), np.flipud(mask)
        image = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255
        target = torch.from_numpy(mask.copy()).long() - 1
        target[target == -1] = 255
        return (image-MEAN)/STD, target

train_data = LandCoverCrops(train_paths, True)
val_data = LandCoverCrops(val_paths, False)
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print('Loading U-Net and pretrained encoder weights...', flush=True)
checkpoint_path = output_dir / 'latest.pt'
model = smp.Unet(encoder_name='resnet18', encoder_weights=None if checkpoint_path.exists() else 'imagenet',
                 in_channels=3, classes=7).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
criterion = nn.CrossEntropyLoss(ignore_index=255)
start_epoch = 0
history = []
if checkpoint_path.exists():
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    start_epoch = checkpoint['epoch'] + 1
    history = checkpoint['history']
    print(f'Resuming after {start_epoch} completed epochs.', flush=True)

def validate():
    model.eval()
    confusion = torch.zeros((7, 7), dtype=torch.int64, device=device)
    with torch.inference_mode():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images).argmax(1)
            valid = labels != 255
            values = labels[valid] * 7 + predictions[valid]
            confusion += torch.bincount(values, minlength=49).reshape(7, 7)
    matrix = confusion.cpu().numpy()
    intersection = np.diag(matrix)
    union = matrix.sum(0) + matrix.sum(1) - intersection
    iou = np.divide(intersection, union, out=np.full(7, np.nan), where=union > 0)
    return float(np.nanmean(iou)), iou, matrix

print('Starting training. Progress prints every 20 batches.', flush=True)
for epoch in range(start_epoch, EPOCHS):
    started = time.time()
    model.train()
    loss_sum = 0.0
    batches = 0
    for batch_index, (images, labels) in enumerate(train_loader, 1):
        if not (labels != 255).any():
            continue
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite loss. Stop and inspect the input data.')
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()
        batches += 1
        if batch_index % 20 == 0 or batch_index == len(train_loader):
            print(f'Epoch {epoch+1}/{EPOCHS} | batch {batch_index}/{len(train_loader)} | loss {loss_sum/max(batches,1):.4f}', flush=True)
    if batches == 0:
        raise RuntimeError('No labeled pixels were sampled during training.')
    mean_iou, per_class, _ = validate()
    history.append({'epoch': epoch+1, 'train_loss': loss_sum/batches, 'validation_miou': mean_iou})
    temporary = output_dir / 'latest.pt.part'
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'epoch': epoch, 'history': history}, temporary)
    temporary.replace(checkpoint_path)
    if not (output_dir / 'best.pt').exists() or mean_iou >= max(row['validation_miou'] for row in history):
        best_temporary = output_dir / 'best.pt.part'
        torch.save(model.state_dict(), best_temporary)
        best_temporary.replace(output_dir / 'best.pt')
    with (output_dir / 'history.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['epoch', 'train_loss', 'validation_miou'])
        writer.writeheader()
        writer.writerows(history)
    print(f'Epoch finished in {(time.time()-started)/60:.1f} minutes. Validation mean IoU: {mean_iou:.3f}. Checkpoint saved to Drive.', flush=True)

print('Evaluating the best saved epoch...', flush=True)
model.load_state_dict(torch.load(output_dir / 'best.pt', map_location=device, weights_only=True))
mean_iou, per_class, confusion = validate()
with (output_dir / 'metrics.csv').open('w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['class', 'iou'])
    for name, score in zip(CLASS_NAMES, per_class):
        writer.writerow([name, float(score) if np.isfinite(score) else 'not present'])
        print(f'{name}: {score:.3f}', flush=True)
    writer.writerow(['mean_iou', mean_iou])
np.save(output_dir / 'confusion_matrix.npy', confusion)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot([h['epoch'] for h in history], [h['train_loss'] for h in history], marker='o')
axes[0].set_title('Training loss')
axes[1].plot([h['epoch'] for h in history], [h['validation_miou'] for h in history], marker='o')
axes[1].set_title('Validation mean IoU on sampled crops')
for axis in axes:
    axis.set_xlabel('Epoch')
fig.tight_layout()
fig.savefig(output_dir / 'training_curves.png', dpi=150)
plt.show()

for domain in ['Urban', 'Rural']:
    image_number = next(i for i, path in enumerate(val_paths) if path.parent.parent.name == domain)
    # Center crop, selected by position rather than model performance.
    image, label = val_data[image_number * 5 + 4]
    with torch.inference_mode():
        prediction = model(image.unsqueeze(0).to(device)).argmax(1)[0].cpu().numpy()
    rgb = (image * STD + MEAN).permute(1, 2, 0).numpy().clip(0, 1)
    truth = label.numpy()
    colored_truth = PALETTE[np.clip(truth, 0, 6)].copy()
    colored_truth[truth == 255] = 0
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    axes[0].imshow(rgb)
    axes[0].set_title(f'{domain}: held-out image crop')
    axes[1].imshow(colored_truth)
    axes[1].set_title('Human labels (black = ignored)')
    axes[2].imshow(PALETTE[prediction])
    axes[2].set_title('Model prediction')
    for axis in axes:
        axis.axis('off')
    fig.legend(handles=[Patch(facecolor=color/255, label=name) for color, name in zip(PALETTE, CLASS_NAMES)],
               loc='lower center', ncol=4)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(output_dir / f'{domain.lower()}_prediction.png', dpi=160)
    plt.show()

print('BASELINE FINISHED. Results saved in My Drive/EECE490_Project/baseline_unet_v1', flush=True)
print('These are preliminary subset/crop results, not full LoveDA benchmark scores.', flush=True)
