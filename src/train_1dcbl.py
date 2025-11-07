"""
DL based ARRHYTHMIA DETECTION MODEL training script
Features:
- 1D CNN
- BiLSTM
- Gradient Clipping
- Data Augmentation (noise, time warping) 
- Early Stopping
- Mixup
- SWA (Stochastic Weight Averaging)
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
FORCE_GPU = os.environ.get("FORCE_GPU", "1") == "1"

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.interpolate import CubicSpline
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from deep_models import CNNBiLSTM

# Paths
ROOT_DIR = Path(__file__).resolve().parents[1]

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = True

# Configuration
DATA_PATH = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)
DEEP_MODEL_DIR = MODEL_DIR / "model_1dcbl"
DEEP_MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Hyperparameters
BATCH_SIZE = 256
EPOCHS = 100
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.15
if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
else:
    if FORCE_GPU:
        raise RuntimeError(
            "CUDA GPU not detected. Install a CUDA-enabled PyTorch build or set FORCE_GPU=0 to allow CPU execution."
        )
    print("⚠️  CUDA GPU not detected. Running on CPU (set FORCE_GPU=1 to require GPU builds).")
    DEVICE = torch.device('cpu')

PIN_MEMORY = DEVICE.type == 'cuda'

# Advanced regularization settings
GRADIENT_CLIP = 1.0  # Gradient clipping threshold
EARLY_STOP_PATIENCE = 15  # Early stopping patience
MIXUP_ALPHA = 0.2  # Mixup parameter
SWA_START = 30  # Start SWA after epoch 30
SWA_LR = 0.0005  # SWA learning rate

# ==================== DATA AUGMENTATION FUNCTIONS ====================
def add_noise(signal, noise_level=0.05):
    """Add Gaussian noise to signal"""
    noise = np.random.normal(0, noise_level, signal.shape)
    return signal + noise

def time_warp(signal, sigma=0.2, knot=4):
    """Apply random time warping"""
    orig_steps = np.arange(signal.shape[0])
    random_warps = np.random.normal(loc=1.0, scale=sigma, size=(knot + 2,))
    warp_steps = np.linspace(0, signal.shape[0] - 1, knot + 2)

    try:
        warper = CubicSpline(warp_steps, warp_steps * random_warps)
        warped_steps = warper(orig_steps)
    except ValueError:
        return signal  # Fallback to original signal if spline fails

    warped_steps = np.maximum.accumulate(np.clip(warped_steps, 0, signal.shape[0] - 1))
    warped = np.interp(orig_steps, warped_steps, signal)
    return warped

def scale_signal(signal, scale_range=(0.8, 1.2)):
    """Random amplitude scaling"""
    scale = np.random.uniform(scale_range[0], scale_range[1])
    return signal * scale

def augment_signal(signal, prob=0.5):
    """Apply random augmentation with probability"""
    signal = signal.copy()
    if np.random.rand() < prob:
        signal = add_noise(signal, noise_level=np.random.uniform(0.01, 0.05))
    if np.random.rand() < prob:
        signal = time_warp(signal, sigma=np.random.uniform(0.1, 0.3))
    if np.random.rand() < prob:
        signal = scale_signal(signal, scale_range=(0.9, 1.1))
    return signal

def mixup_data(x, y, alpha=0.2):
    """Mixup augmentation"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup loss"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def safe_load_checkpoint(path: Path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)

print("=" * 80)
print("🫀 PROFESSIONAL ARRHYTHMIA DETECTION - 1D CNN-BiLSTM + Advanced Regularization")
print("=" * 80)
print(f"Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"\n🔧 Regularization Techniques:")
print(f"   ✅ Gradient Clipping: {GRADIENT_CLIP}")
print(f"   ✅ Early Stopping: Patience {EARLY_STOP_PATIENCE}")
print(f"   ✅ Mixup Alpha: {MIXUP_ALPHA}")
print(f"   ✅ SWA Start: Epoch {SWA_START}")
print(f"   ✅ Data Augmentation: Noise + Time Warp + Scaling")
print("=" * 80)

# ==================== LOAD DATA ====================
print("\n📂 Loading data...")
train_segments = np.load(DATA_PATH / 'train' / 'train_segments.npy')
train_labels = np.load(DATA_PATH / 'train' / 'train_labels.npy')
test_segments = np.load(DATA_PATH / 'test' / 'test_segments.npy')
test_labels = np.load(DATA_PATH / 'test' / 'test_labels.npy')

print(f"Train: {train_segments.shape}, Labels: {train_labels.shape}")
print(f"Test:  {test_segments.shape}, Labels: {test_labels.shape}")

# ==================== PREPROCESSING ====================
print("\n🔧 Preprocessing...")

# Split train into train/validation
X_train, X_val, y_train, y_val = train_test_split(
    train_segments, train_labels,
    test_size=VALIDATION_SPLIT,
    random_state=42,
    stratify=train_labels
)

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {test_segments.shape}")

# Normalize using StandardScaler (per-sample normalization for time-series)
print("Normalizing signals (z-score per sample)...")
X_train_norm = np.zeros_like(X_train)
X_val_norm = np.zeros_like(X_val)
X_test_norm = np.zeros_like(test_segments)

for i in range(len(X_train)):
    scaler = StandardScaler()
    X_train_norm[i] = scaler.fit_transform(X_train[i].reshape(-1, 1)).flatten()

for i in range(len(X_val)):
    scaler = StandardScaler()
    X_val_norm[i] = scaler.fit_transform(X_val[i].reshape(-1, 1)).flatten()

for i in range(len(test_segments)):
    scaler = StandardScaler()
    X_test_norm[i] = scaler.fit_transform(test_segments[i].reshape(-1, 1)).flatten()

print("✅ Normalization complete")

# Apply data augmentation to training set only
print("Applying data augmentation to training set...")
X_train_aug = X_train_norm.copy()
for i in range(len(X_train_aug)):
    if np.random.rand() < 0.5:  # 50% chance to augment
        X_train_aug[i] = augment_signal(X_train_aug[i])
print(f"✅ Augmentation complete (augmented ~{len(X_train_aug)//2} samples)")

# ==================== DATASET CLASS ====================
class PPGDataset(Dataset):
    def __init__(self, signals, labels, augment=False):
        self.signals = signals
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        signal = self.signals[idx].copy()
        # Online augmentation during training
        if self.augment and np.random.rand() < 0.3:
            signal = augment_signal(signal, prob=0.5)
        signal = torch.FloatTensor(signal).unsqueeze(0)  # (1, 1000)
        label = torch.LongTensor([self.labels[idx]])[0]
        return signal, label

# Create datasets
train_dataset = PPGDataset(X_train_aug, y_train, augment=True)  # With online augmentation
val_dataset = PPGDataset(X_val_norm, y_val, augment=False)
test_dataset = PPGDataset(X_test_norm, test_labels, augment=False)

# ==================== HANDLE CLASS IMBALANCE ====================
print("\n⚖️  Handling class imbalance...")
class_counts = np.bincount(y_train)
class_weights = 1.0 / class_counts
sample_weights = class_weights[y_train]

# Weighted sampler for balanced batches
sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

# DataLoaders
loader_kwargs = dict(batch_size=BATCH_SIZE, pin_memory=PIN_MEMORY)
train_loader = DataLoader(train_dataset, sampler=sampler, **loader_kwargs)
val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

print(f"Class 0 (Healthy): {class_counts[0]:,} samples, weight: {class_weights[0]:.4f}")
print(f"Class 1 (Arrhythmic): {class_counts[1]:,} samples, weight: {class_weights[1]:.4f}")

# Initialize model
model = CNNBiLSTM().to(DEVICE)
print(f"\n🧠 Model initialized: {sum(p.numel() for p in model.parameters()):,} parameters")

# Loss and optimizer (with class weights)
criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor(class_weights).to(DEVICE))
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

# SWA (Stochastic Weight Averaging)
swa_model = optim.swa_utils.AveragedModel(model)
swa_scheduler = optim.swa_utils.SWALR(optimizer, swa_lr=SWA_LR)

# ==================== TRAINING LOOP ====================
print("\n🚀 Starting training...\n")

history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}
best_val_f1 = 0.0
patience_counter = 0

for epoch in range(EPOCHS):
    start_time = time.time()

    # Training
    model.train()
    train_loss = 0.0
    for signals, labels in train_loader:
        signals = signals.to(DEVICE, non_blocking=PIN_MEMORY)
        labels = labels.to(DEVICE, non_blocking=PIN_MEMORY)

        # Apply Mixup augmentation
        if np.random.rand() < 0.5:  # 50% chance
            signals, labels_a, labels_b, lam = mixup_data(signals, labels, alpha=MIXUP_ALPHA)

            optimizer.zero_grad()
            outputs = model(signals)
            loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
        else:
            optimizer.zero_grad()
            outputs = model(signals)
            loss = criterion(outputs, labels)

        loss.backward()

        # Gradient Clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)

        optimizer.step()
        train_loss += loss.item()

    train_loss /= len(train_loader)

    # Validation
    model.eval()
    val_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for signals, labels in val_loader:
            signals = signals.to(DEVICE, non_blocking=PIN_MEMORY)
            labels = labels.to(DEVICE, non_blocking=PIN_MEMORY)
            outputs = model(signals)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_loss /= len(val_loader)
    val_acc = accuracy_score(all_labels, all_preds)
    val_f1 = f1_score(all_labels, all_preds, average='weighted')

    # Update history
    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    history['val_f1'].append(val_f1)

    # SWA: Update averaged model after SWA_START epoch
    if epoch >= SWA_START:
        swa_model.update_parameters(model)
        swa_scheduler.step()
    else:
        # Learning rate scheduling
        scheduler.step(val_f1)

    # Save best model + Early Stopping
    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        patience_counter = 0
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_f1': val_f1,
        }, DEEP_MODEL_DIR / 'best_model.pth')
    else:
        patience_counter += 1

    epoch_time = time.time() - start_time
    swa_status = f", SWA: ON" if epoch >= SWA_START else ""
    print(f"Epoch [{epoch+1}/{EPOCHS}] ({epoch_time:.1f}s) - "
          f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
          f"Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}{swa_status} "
          f"(Patience: {patience_counter}/{EARLY_STOP_PATIENCE})")

    # Early Stopping
    if patience_counter >= EARLY_STOP_PATIENCE:
        print(f"\n⚠️  Early stopping triggered at epoch {epoch+1}")
        break

print(f"\n✅ Training complete! Best Val F1: {best_val_f1:.4f}")

# Update BN statistics for SWA model
print("\n🔄 Updating SWA model batch norm statistics...")
torch.optim.swa_utils.update_bn(train_loader, swa_model, device=DEVICE)
torch.save(swa_model.state_dict(), DEEP_MODEL_DIR / 'swa_model.pth')
print("✅ SWA model saved")

# ==================== LOAD BEST MODEL AND EVALUATE ON TEST SET ====================
print("\n🧪 Evaluating on test set...")
checkpoint = safe_load_checkpoint(DEEP_MODEL_DIR / 'best_model.pth', DEVICE)
if "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint['model_state_dict'])
else:
    model.load_state_dict(checkpoint)
model.eval()

all_preds, all_labels, all_probs = [], [], []

with torch.no_grad():
    for signals, labels in test_loader:
        signals = signals.to(DEVICE, non_blocking=PIN_MEMORY)
        labels = labels.to(DEVICE, non_blocking=PIN_MEMORY)
        outputs = model(signals)
        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy()[:, 1])

# Metrics
test_acc = accuracy_score(all_labels, all_preds)
test_precision = precision_score(all_labels, all_preds, average='weighted')
test_recall = recall_score(all_labels, all_preds, average='weighted')
test_f1 = f1_score(all_labels, all_preds, average='weighted')
test_auc = roc_auc_score(all_labels, all_probs)

print("\n" + "=" * 80)
print("📊 TEST SET RESULTS")
print("=" * 80)
print(f"Accuracy:  {test_acc:.4f}")
print(f"Precision: {test_precision:.4f}")
print(f"Recall:    {test_recall:.4f}")
print(f"F1-Score:  {test_f1:.4f}")
print(f"AUC-ROC:   {test_auc:.4f}")
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=['Healthy', 'Arrhythmic']))

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Healthy', 'Arrhythmic'],
            yticklabels=['Healthy', 'Arrhythmic'])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig(DEEP_MODEL_DIR / 'confusion_matrix.png', dpi=150)
print(f"\n✅ Confusion matrix saved to: {DEEP_MODEL_DIR / 'confusion_matrix.png'}")

# Save results
results = {
    'test_accuracy': float(test_acc),
    'test_precision': float(test_precision),
    'test_recall': float(test_recall),
    'test_f1': float(test_f1),
    'test_auc': float(test_auc),
    'best_val_f1': float(best_val_f1),
}

with open(DEEP_MODEL_DIR / 'results.json', 'w') as f:
    json.dump(results, f, indent=4)

print(f"✅ Results saved to: {DEEP_MODEL_DIR / 'results.json'}")
print("\n" + "=" * 80)
print("🎉 TRAINING COMPLETE!")
print("=" * 80)
