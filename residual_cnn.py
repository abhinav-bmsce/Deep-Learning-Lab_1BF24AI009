# =====================================================================
# INSTALL DATASET & REQUIRED PACKAGES:
# Local : python -m pip install numpy matplotlib torch torchvision datasets huggingface_hub pillow
# Colab : %pip install -q datasets huggingface_hub pillow matplotlib torchvision
# =====================================================================

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from datasets import load_dataset

# Set seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Executing on device: {device}")

# =====================================================================
# 1. DATASET LOADING, AUGMENTATION & SUBSET CREATION
# =====================================================================
print("\n" + "=" * 65)
print("1. LOADING CIFAR-10 WITH DATA AUGMENTATION")
print("=" * 65)

raw_datasets = load_dataset("uoft-cs/cifar10")
class_names = raw_datasets["train"].features["label"].names

# Subset sizes matching Lab 1 specifications (10k train, 2k val, 2k test)
train_hf = raw_datasets["train"].select(range(0, 10000))
val_hf   = raw_datasets["train"].select(range(10000, 12000))
test_hf  = raw_datasets["test"].select(range(0, 2000))

# Data Augmentation for training; standard normalization for validation/test
train_transform_32 = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

eval_transform_32 = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

# Transforms for Pretrained Lightweight CNN (upsampled to 96x96 for ResNet-18)
train_transform_pre = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

eval_transform_pre = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class CIFAR10TransformedDataset(Dataset):
    def __init__(self, hf_dataset, transform):
        self.dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        img = item["img"].convert("RGB")
        return self.transform(img), torch.tensor(item["label"], dtype=torch.long)

train_loader = DataLoader(CIFAR10TransformedDataset(train_hf, train_transform_32), batch_size=64, shuffle=True)
val_loader   = DataLoader(CIFAR10TransformedDataset(val_hf, eval_transform_32), batch_size=64, shuffle=False)
test_loader  = DataLoader(CIFAR10TransformedDataset(test_hf, eval_transform_32), batch_size=64, shuffle=False)

print(f"Subsets Ready -> Train: {len(train_hf)} (Augmented), Val: {len(val_hf)}, Test: {len(test_hf)}")


# =====================================================================
# 2. PLAIN CNN vs. RESIDUAL CNN (WITH BATCH NORMALIZATION)
# =====================================================================
print("\n" + "=" * 65)
print("2. IMPLEMENTING & COMPARING PLAIN CNN vs. RESIDUAL CNN")
print("=" * 65)

class PlainOrResidualBlock(nn.Module):
    """Configurable 2-layer block with Batch Normalization and optional skip connection."""
    def __init__(self, channels, use_residual=True):
        super().__init__()
        self.use_residual = use_residual
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.use_residual:
            out = out + identity  # Skip / Residual connection: F(x) + x
        return F.relu(out)

class DeepCIFARNet(nn.Module):
    """Deep CNN that can operate as either a Plain network or a Residual network (ResNet)."""
    def __init__(self, use_residual=True, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.stage1 = nn.Sequential(*[PlainOrResidualBlock(64, use_residual) for _ in range(3)])
        self.downsample = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        self.stage2 = nn.Sequential(*[PlainOrResidualBlock(128, use_residual) for _ in range(3)])
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc   = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.downsample(x)
        x = self.stage2(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)

def train_and_evaluate(model, train_dl, val_dl, epochs=5, lr=1e-3, name="Model"):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    history = {"train_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_samples = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            total_samples += x.size(0)

        model.eval()
        correct, val_total = 0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(dim=1)
                correct += (preds == y).sum().item()
                val_total += y.size(0)

        avg_loss = total_loss / total_samples
        val_acc = (correct / val_total) * 100
        history["train_loss"].append(avg_loss)
        history["val_acc"].append(val_acc)
        print(f"[{name}] Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_loss:.4f} | Val Acc: {val_acc:.2f}%")
    return history

print("--- Training Plain CNN (No Skip Connections) ---")
plain_cnn = DeepCIFARNet(use_residual=False).to(device)
plain_hist = train_and_evaluate(plain_cnn, train_loader, val_loader, epochs=6, lr=1e-3, name="Plain-CNN")

print("\n--- Training Residual CNN (With Skip Connections) ---")
res_cnn = DeepCIFARNet(use_residual=True).to(device)
res_hist = train_and_evaluate(res_cnn, train_loader, val_loader, epochs=6, lr=1e-3, name="Residual-CNN")

# Plot Plain vs Residual Comparison
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(plain_hist["train_loss"], marker='o', label="Plain CNN")
plt.plot(res_hist["train_loss"], marker='s', label="Residual CNN")
plt.title("Training Loss: Plain vs. Residual CNN")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(plain_hist["val_acc"], marker='o', label="Plain CNN")
plt.plot(res_hist["val_acc"], marker='s', label="Residual CNN")
plt.title("Validation Accuracy: Plain vs. Residual CNN")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("plain_vs_residual.png")
plt.show()


# =====================================================================
# 3. PRETRAINED LIGHTWEIGHT CNN: FROZEN vs. PARTIAL FINE-TUNING
# =====================================================================
print("\n" + "=" * 65)
print("3. TRANSFER LEARNING: FROZEN FEATURE EXTRACTION vs. PARTIAL FINE-TUNING")
print("=" * 65)

# Use a compact 3,000 train / 1,000 val subset for fast transfer learning comparison
train_pre_loader = DataLoader(CIFAR10TransformedDataset(train_hf.select(range(3000)), train_transform_pre), batch_size=64, shuffle=True)
val_pre_loader   = DataLoader(CIFAR10TransformedDataset(val_hf.select(range(1000)), eval_transform_pre), batch_size=64, shuffle=False)

def build_pretrained_resnet18(mode="frozen", num_classes=10):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    if mode == "frozen":
        # Freeze entire backbone; only train final classifier head
        for param in model.parameters():
            param.requires_grad = False
    elif mode == "partial":
        # Freeze early layers; unfreeze final residual stage (layer4) + classifier head
        for name, param in model.named_parameters():
            param.requires_grad = ("layer4" in name)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)

print("--- 3a. Frozen Feature Extraction (Only Linear Head Trained) ---")
frozen_model = build_pretrained_resnet18(mode="frozen")
frozen_hist = train_and_evaluate(frozen_model, train_pre_loader, val_pre_loader, epochs=4, lr=1e-3, name="Frozen-Backbone")

print("\n--- 3b. Partial Fine-Tuning (Layer4 + Linear Head Trained) ---")
partial_model = build_pretrained_resnet18(mode="partial")
partial_hist = train_and_evaluate(partial_model, train_pre_loader, val_pre_loader, epochs=4, lr=3e-4, name="Partial-FineTune")


# =====================================================================
# 4. VISUALIZING INTERMEDIATE FEATURE MAPS & GRAD-CAM EXPLANATIONS
# =====================================================================
print("\n" + "=" * 65)
print("4. FEATURE MAP VISUALIZATION & GRAD-CAM EXPLANATIONS")
print("=" * 65)

# Grab a single test image for visualization
sample_raw_img = test_hf[0]["img"].convert("RGB")
sample_label   = class_names[test_hf[0]["label"]]
input_tensor_32 = eval_transform_32(sample_raw_img).unsqueeze(0).to(device)

# 4a. Extract & Plot First-Layer Feature Maps from Residual CNN
res_cnn.eval()
with torch.no_grad():
    stem_features = res_cnn.stem(input_tensor_32).cpu().squeeze(0)  # Shape: (64, 32, 32)

plt.figure(figsize=(10, 5))
for i in range(8):
    plt.subplot(2, 4, i + 1)
    plt.imshow(stem_features[i], cmap="viridis")
    plt.title(f"Filter {i+1}")
    plt.axis("off")
plt.suptitle(f"Intermediate Feature Maps (Stem Conv+BN+ReLU) for '{sample_label}'", fontsize=12)
plt.tight_layout()
plt.savefig("feature_maps.png")
plt.show()

# 4b. Grad-CAM Implementation on Pretrained Fine-Tuned ResNet-18
partial_model.eval()
activations = []
gradients   = []

def forward_hook(module, inp, out):
    activations.append(out)

def backward_hook(module, grad_in, grad_out):
    gradients.append(grad_out[0])

# Register hooks on the last convolutional layer of ResNet-18 (layer4[-1].conv2)
target_layer = partial_model.layer4[-1].conv2
fh = target_layer.register_forward_hook(forward_hook)
bh = target_layer.register_full_backward_hook(backward_hook)

input_tensor_96 = eval_transform_pre(sample_raw_img).unsqueeze(0).to(device)
output = partial_model(input_tensor_96)
pred_class = output.argmax(dim=1).item()

partial_model.zero_grad()
output[0, pred_class].backward()

# Compute Grad-CAM heatmap
acts  = activations[0].detach().cpu().squeeze(0)   # (C, H, W)
grads = gradients[0].detach().cpu().squeeze(0)     # (C, H, W)
weights = grads.mean(dim=(1, 2), keepdim=True)     # Global Average Pooling of gradients
cam = torch.relu((weights * acts).sum(dim=0)).numpy()
cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

fh.remove()
bh.remove()

# Resize heatmap to match original image size (32x32) and overlay
cam_tensor = torch.tensor(cam).unsqueeze(0).unsqueeze(0)
cam_resized = F.interpolate(cam_tensor, size=(32, 32), mode="bilinear", align_corners=False).squeeze().numpy()

plt.figure(figsize=(9, 3.5))
plt.subplot(1, 3, 1)
plt.imshow(sample_raw_img)
plt.title(f"Original ({sample_label})")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(cam_resized, cmap="jet")
plt.title("Grad-CAM Heatmap")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(sample_raw_img)
plt.imshow(cam_resized, cmap="jet", alpha=0.45)
plt.title(f"Overlay (Pred: {class_names[pred_class]})")
plt.axis("off")

plt.suptitle("Grad-CAM Visual Explanation (Pretrained ResNet-18)", fontsize=12)
plt.tight_layout()
plt.savefig("gradcam_explanation.png")
plt.show()
