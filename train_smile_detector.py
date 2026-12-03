import inspect
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from datasets import load_dataset
import onnx

# --- 設定 ---
SEED = 42
DATASET_ID = "tpremoli/CelebA-attrs"
IMG_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 8
LR = 3e-4
TRAIN_SAMPLES = 80000  # 精度をさらに上げたい場合は増やす（最大約16万枚）
VAL_SAMPLES = 4000
ONNX_OUTPUT_PATH = "smile_detector.onnx"
PTH_OUTPUT_PATH = "smile_detector_best.pth"

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- 1. Hugging Face から CelebA をロード ＆ クラスバランスサンプリング ---
print(f"Loading {DATASET_ID} from Hugging Face...")
raw_train = load_dataset(DATASET_ID, split="train")
raw_val = load_dataset(DATASET_ID, split="validation")

assert "image" in raw_train.column_names and "Smiling" in raw_train.column_names, (
    f"想定外のカラム構成です: {raw_train.column_names}"
)

def parse_smile_label(val) -> int:
    if isinstance(val, bool):
        return 1 if val else 0
    return 1 if int(val) == 1 else 0

def balanced_indices(dataset, max_total: int):
    pos_idx, neg_idx = [], []
    for idx, val in enumerate(dataset["Smiling"]):
        if parse_smile_label(val) == 1:
            pos_idx.append(idx)
        else:
            neg_idx.append(idx)
    half = min(max_total // 2, len(pos_idx), len(neg_idx))
    random.shuffle(pos_idx)
    random.shuffle(neg_idx)
    selected = pos_idx[:half] + neg_idx[:half]
    random.shuffle(selected)
    return selected

train_indices = balanced_indices(raw_train, TRAIN_SAMPLES)
val_indices = balanced_indices(raw_val, VAL_SAMPLES)
print(f"Sampled -> Train: {len(train_indices)}, Val: {len(val_indices)}")

class CelebASmileDataset(Dataset):
    def __init__(self, hf_dataset, indices, transform):
        self.ds = hf_dataset.select(indices)
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        img = item["image"].convert("RGB")
        label = float(parse_smile_label(item["Smiling"]))
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)

# Web推論時のMediaPipe顔切り抜きズレに耐えるためのデータ拡張
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.65, 1.0), ratio=(0.85, 1.15)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=12),
    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
    transforms.ToTensor(),  # [0.0, 1.0]
])

val_transform = transforms.Compose([
    transforms.CenterCrop((178, 178)),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

train_loader = DataLoader(
    CelebASmileDataset(raw_train, train_indices, train_transform),
    batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True
)
val_loader = DataLoader(
    CelebASmileDataset(raw_val, val_indices, val_transform),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True
)

# --- 2. モデル定義（ImageNet正規化をモデル内に内包） ---
class SmileNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        in_features = backbone.classifier[3].in_features
        backbone.classifier[3] = nn.Linear(in_features, 1)
        self.backbone = backbone

    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.backbone(x).squeeze(1)

class SmileNetInference(nn.Module):
    def __init__(self, base_model: SmileNet):
        super().__init__()
        self.base_model = base_model

    def forward(self, x):
        return torch.sigmoid(self.base_model(x)).unsqueeze(1)

model = SmileNet().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# --- 3. 学習・最良モデル保存 ---
best_val_acc = 0.0
best_state_dict = None

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * imgs.size(0)
    scheduler.step()

    model.eval()
    val_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            val_loss += criterion(logits, labels).item() * imgs.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    train_loss /= len(train_loader.dataset)
    val_loss /= len(val_loader.dataset)
    val_acc = correct / total
    print(f"Epoch {epoch}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}

print(f"Best Val Accuracy: {best_val_acc:.4f}")
model.load_state_dict(best_state_dict)
torch.save(best_state_dict, PTH_OUTPUT_PATH)
model.cpu().eval()

# --- 4. 単一 ONNX ファイルとしてエクスポート ---
export_model = SmileNetInference(model).eval()
dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)

export_kwargs = dict(
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["smile_prob"],
    dynamic_axes={"input": {0: "batch_size"}, "smile_prob": {0: "batch_size"}},
)
if "dynamo" in inspect.signature(torch.onnx.export).parameters:
    export_kwargs["dynamo"] = False

torch.onnx.export(export_model, dummy_input, ONNX_OUTPUT_PATH, **export_kwargs)

onnx_model = onnx.load(ONNX_OUTPUT_PATH)
onnx.checker.check_model(onnx_model)
print(f"Exported: {ONNX_OUTPUT_PATH} ({os.path.getsize(ONNX_OUTPUT_PATH)/1e6:.2f} MB)")

from google.colab import files
files.download(ONNX_OUTPUT_PATH)
