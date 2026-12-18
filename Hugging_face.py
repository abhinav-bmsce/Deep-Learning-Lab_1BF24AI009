# =====================================================================
# INSTALL DATASET & REQUIRED PACKAGES:
# Local : python -m pip install numpy matplotlib torch datasets huggingface_hub pillow
# Colab : %pip install -q datasets huggingface_hub pillow matplotlib
# =====================================================================

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from huggingface_hub import HfApi, ModelCard

# Set seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# =====================================================================
# OUTCOME 1: Hugging Face Hub, Dataset Loading & Model Cards
# =====================================================================
print("=" * 65)
print("1. HUGGING FACE HUB, DATASET REPOSITORY & MODEL CARDS")
print("=" * 65)

api = HfApi()

# 1a. Inspect Dataset Repository Metadata
dataset_id = "uoft-cs/cifar10"
ds_info = api.dataset_info(dataset_id)
print(f"Dataset Repository : {ds_info.id}")
print(f"Downloads          : {ds_info.downloads}")
print(f"Task Categories    : {ds_info.card_data.get('task_categories', 'image-classification') if ds_info.card_data else 'image-classification'}")

# 1b. Inspect a Public Model Repository & Model Card
model_id = "google/vit-base-patch16-224"
model_info = api.model_info(model_id)
card = ModelCard.load(model_id)
print(f"\nModel Repository   : {model_info.id}")
print(f"Pipeline Tag       : {model_info.pipeline_tag}")
print(f"Model Card Summary (First 300 chars):\n{card.text[:300]}...\n")


# =====================================================================
# OUTCOME 2 & 3: NumPy Convolution, Max-Pooling & Output Dimensions
# =====================================================================
print("=" * 65)
print("2 & 3. NUMPY CONVOLUTION, MAX-POOLING & DIMENSION EXPLORATION")
print("=" * 65)

def compute_output_dim(input_size, kernel_size, stride=1, padding=0):
    """Formula: floor((W - K + 2P) / S) + 1"""
    return ((input_size - kernel_size + 2 * padding) // stride) + 1

def conv2d_numpy(image, kernel, stride=1, padding=0):
    """Single-channel 2D convolution using NumPy."""
    if padding > 0:
        image_padded = np.pad(image, ((padding, padding), (padding, padding)), mode='constant')
    else:
        image_padded = image

    H, W = image.shape
    K_h, K_w = kernel.shape
    out_h = compute_output_dim(H, K_h, stride, padding)
    out_w = compute_output_dim(W, K_w, stride, padding)

    output = np.zeros((out_h, out_w), dtype=np.float32)
    for i in range(out_h):
        for j in range(out_w):
            h_start, w_start = i * stride, j * stride
            region = image_padded[h_start:h_start + K_h, w_start:w_start + K_w]
            output[i, j] = np.sum(region * kernel)
    return output

def maxpool2d_numpy(image, pool_size=2, stride=2):
    """Single-channel 2D Max-Pooling using NumPy."""
    H, W = image.shape
    out_h = compute_output_dim(H, pool_size, stride, padding=0)
    out_w = compute_output_dim(W, pool_size, stride, padding=0)

    output = np.zeros((out_h, out_w), dtype=np.float32)
    for i in range(out_h):
        for j in range(out_w):
            h_start, w_start = i * stride, j * stride
            region = image[h_start:h_start + pool_size, w_start:w_start + pool_size]
            output[i, j] = np.max(region)
    return output

# Verify on a small 5x5 matrix and 3x3 edge-detection kernel
sample_matrix = np.array([
    [1, 2, 0, 1, 3],
    [4, 1, 1, 0, 2],
    [2, 3, 1, 2, 1],
    [0, 1, 4, 3, 2],
    [2, 0, 1, 1, 0]
], dtype=np.float32)

sample_kernel = np.array([
    [ 1,  0, -1],
    [ 1,  0, -1],
    [ 1,  0, -1]
], dtype=np.float32)

conv_out = conv2d_numpy(sample_matrix, sample_kernel, stride=1, padding=0)
pool_out = maxpool2d_numpy(conv_out, pool_size=2, stride=1)

print("Input Matrix (5x5):\n", sample_matrix)
print("\nKernel (3x3):\n", sample_kernel)
print(f"\nConv2D Output (stride=1, padding=0) -> Shape {conv_out.shape}:\n", conv_out)
print(f"\nMaxPool2D Output (pool=2x2, stride=1) -> Shape {pool_out.shape}:\n", pool_out)

# Explore effects of Kernel Size (K), Stride (S), and Padding (P) on a 32x32 image
print("\n--- Exploring Kernel Size, Stride, and Padding on a 32x32 Input ---")
configs = [
    (3, 1, 0, "Valid padding: shrinks spatial size by (K-1)"),
    (3, 1, 1, "Same padding (P=1 for K=3, S=1): preserves 32x32 dimensions"),
    (5, 1, 2, "Larger kernel (K=5) with P=2: larger receptive field, preserves 32x32"),
    (3, 2, 1, "Stride=2: downsamples spatial dimensions by half")
]
for K, S, P, desc in configs:
    dim = compute_output_dim(32, K, S, P)
    print(f"K={K}, S={S}, P={P} -> Output: {dim}x{dim} | {desc}")


# =====================================================================
# OUTCOME 4: Convert RGB Images to Tensors & Subset CIFAR-10
# =====================================================================
print("\n" + "=" * 65)
print("4. LOADING CIFAR-10 & CREATING TRAIN / VAL / TEST SUBSETS")
print("=" * 65)

raw_datasets = load_dataset("uoft-cs/cifar10")
class_names = raw_datasets["train"].features["label"].names
print(f"CIFAR-10 Classes: {class_names}")

# Subset requirements: 10,000 train, 2,000 validation, 2,000 test images
train_hf = raw_datasets["train"].select(range(0, 10000))
val_hf   = raw_datasets["train"].select(range(10000, 12000))
test_hf  = raw_datasets["test"].select(range(0, 2000))

print(f"Subset Sizes -> Train: {len(train_hf)}, Validation: {len(val_hf)}, Test: {len(test_hf)}")

class CIFAR10TensorDataset(Dataset):
    """Converts PIL RGB images (H, W, C) in [0, 255] to normalized PyTorch tensors (C, H, W) in [-1, 1]."""
    def __init__(self, hf_dataset):
        self.dataset = hf_dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        # Convert PIL Image to float32 NumPy array in range [0, 1]
        img_np = np.array(item["img"].convert("RGB"), dtype=np.float32) / 255.0
        # Standardize to [-1, 1]
        img_np = (img_np - 0.5) / 0.5
        # Transpose from (H, W, C) to (C, H, W)
        img_tensor = torch.from_numpy(np.transpose(img_np, (2, 0, 1)))
        label_tensor = torch.tensor(item["label"], dtype=torch.long)
        return img_tensor, label_tensor

train_loader = DataLoader(CIFAR10TensorDataset(train_hf), batch_size=64, shuffle=True)
val_loader   = DataLoader(CIFAR10TensorDataset(val_hf), batch_size=64, shuffle=False)
test_loader  = DataLoader(CIFAR10TensorDataset(test_hf), batch_size=64, shuffle=False)

sample_x, sample_y = next(iter(train_loader))
print(f"Batch Tensor Shape : {sample_x.shape} (Batch, Channels, Height, Width)")


# =====================================================================
# OUTCOME 5: Build, Train & Evaluate Basic CNN + Visualizations
# =====================================================================
print("\n" + "=" * 65)
print("5. TRAINING & EVALUATING BASIC CNN ON CIFAR-10")
print("=" * 65)

class BasicCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 3x32x32 -> 32x32x32 -> MaxPool -> 32x16x16
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: 32x16x16 -> 64x16x16 -> MaxPool -> 64x8x8
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: 64x8x8 -> 128x8x8 -> MaxPool -> 128x4x4
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Executing on device: {device}")

model = BasicCNN(num_classes=10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 10
history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

for epoch in range(1, epochs + 1):
    # Training Loop
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / total
    train_acc = correct / total

    # Validation Loop
    model.eval()
    val_running_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

    val_loss = val_running_loss / val_total
    val_acc = val_correct / val_total

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    print(f"Epoch [{epoch:02d}/{epochs:02d}] | "
          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}% | "
          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%")

# Test Set Evaluation & Confusion Matrix Construction
model.eval()
conf_matrix = np.zeros((10, 10), dtype=np.int32)
test_correct, test_total = 0, 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        test_correct += (preds == labels).sum().item()
        test_total += labels.size(0)
        for t, p in zip(labels.cpu().numpy(), preds.cpu().numpy()):
            conf_matrix[t, p] += 1

print(f"\nFinal Test Accuracy (2,000 images): {(test_correct / test_total) * 100:.2f}%")

# --- Plot 1: Learning Curves ---
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), history["train_loss"], marker='o', label="Train Loss")
plt.plot(range(1, epochs + 1), history["val_loss"], marker='s', label="Val Loss")
plt.title("Training vs. Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), history["train_acc"], marker='o', label="Train Acc")
plt.plot(range(1, epochs + 1), history["val_acc"], marker='s', label="Val Acc")
plt.title("Training vs. Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("learning_curves.png")
plt.show()

# --- Plot 2: Confusion Matrix ---
plt.figure(figsize=(8, 7))
plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("CIFAR-10 Test Confusion Matrix")
plt.colorbar()
tick_marks = np.arange(len(class_names))
plt.xticks(tick_marks, class_names, rotation=45)
plt.yticks(tick_marks, class_names)

thresh = conf_matrix.max() / 2.0
for i in range(10):
    for j in range(10):
        plt.text(j, i, str(conf_matrix[i, j]),
                 horizontalalignment="center",
                 color="white" if conf_matrix[i, j] > thresh else "black")

plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# --- Plot 3: Example Test Predictions ---
test_images, test_labels = next(iter(test_loader))
with torch.no_grad():
    sample_preds = model(test_images[:10].to(device)).argmax(dim=1).cpu().numpy()

plt.figure(figsize=(14, 6))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    # Un-normalize image from [-1, 1] back to [0, 1] for display
    img_display = (test_images[i].numpy().transpose(1, 2, 0) * 0.5) + 0.5
    img_display = np.clip(img_display, 0, 1)
    plt.imshow(img_display)
    true_name = class_names[test_labels[i]]
    pred_name = class_names[sample_preds[i]]
    color = "green" if true_name == pred_name else "red"
    plt.title(f"True: {true_name}\nPred: {pred_name}", color=color, fontsize=10)
    plt.axis("off")

plt.suptitle("Sample Test Predictions (Green = Correct, Red = Incorrect)", fontsize=13)
plt.tight_layout()
plt.savefig("example_predictions.png")
plt.show()
