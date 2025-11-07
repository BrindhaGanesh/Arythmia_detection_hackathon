"""
Fine-tune the pre-trained model on webcam rPPG data for domain adaptation.

This script:
1. Loads the pre-trained model (trained on clinical PPG)
2. Freezes early layers (keep learned features)
3. Fine-tunes later layers on webcam rPPG data
4. Uses domain adaptation techniques
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from deep_models import CNNBiLSTM, CNNTCN

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "models"


class WebcamRPPGDataset(Dataset):
    """Dataset for webcam rPPG segments."""

    def __init__(self, segments, labels):
        self.segments = torch.from_numpy(segments).float().unsqueeze(1)
        self.labels = torch.from_numpy(labels).long()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.segments[idx], self.labels[idx]


def load_pretrained_model(model_class, checkpoint_path, device):
    """Load pre-trained model."""
    model = model_class().to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state['model_state_dict'] if 'model_state_dict' in state else state)
    return model


def freeze_early_layers(model, freeze_layers=['conv', 'lstm']):
    """
    Freeze early layers to preserve learned features.
    Only fine-tune the classification head.
    """
    for name, param in model.named_parameters():
        # Freeze convolutional and LSTM layers
        if any(layer_name in name.lower() for layer_name in freeze_layers):
            param.requires_grad = False
        else:
            param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,} ({trainable/total:.1%})")


def create_synthetic_webcam_dataset(clinical_data, clinical_labels, num_augmented=1000):
    """
    Create synthetic webcam-like data from clinical data.

    This is a placeholder - in reality, you'd collect real webcam rPPG data.
    For demonstration, we'll add noise and simulate webcam characteristics.
    """
    print("Creating synthetic webcam-like dataset...")
    print("NOTE: For best results, collect real webcam rPPG data with known labels!")

    np.random.seed(42)

    # Take a subset of clinical data
    indices = np.random.choice(len(clinical_data), num_augmented, replace=True)
    synthetic_data = clinical_data[indices].copy()
    synthetic_labels = clinical_labels[indices].copy()

    # Simulate webcam rPPG characteristics:
    # 1. Add more noise
    # 2. Lower SNR
    # 3. Different frequency characteristics
    # 4. Motion artifacts

    for i in range(len(synthetic_data)):
        signal = synthetic_data[i]

        # Add Gaussian noise (webcams are noisier)
        noise = np.random.normal(0, 0.05, len(signal))
        signal = signal + noise

        # Add random baseline wander (motion artifacts)
        if np.random.random() < 0.3:
            wander_freq = np.random.uniform(0.1, 0.5)
            wander = 0.1 * np.sin(2 * np.pi * wander_freq * np.linspace(0, 10, len(signal)))
            signal = signal + wander

        # Add random spikes (illumination changes)
        if np.random.random() < 0.2:
            spike_idx = np.random.randint(0, len(signal))
            spike_width = np.random.randint(5, 20)
            end_idx = min(spike_idx + spike_width, len(signal))
            signal[spike_idx:end_idx] += np.random.uniform(-0.2, 0.2)

        # Rescale to [0, 1] like training data
        signal = (signal - signal.min()) / (signal.max() - signal.min() + 1e-8)

        synthetic_data[i] = signal

    return synthetic_data.astype(np.float32), synthetic_labels


def finetune_model(
    model,
    train_loader,
    val_loader,
    device,
    epochs=10,
    learning_rate=1e-4,
    output_dir=None
):
    """Fine-tune model on webcam data."""

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    best_val_loss = float('inf')
    best_model_state = None

    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.1f}%'})

        train_loss /= len(train_loader)
        train_acc = train_correct / train_total

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_loss /= len(val_loader)
        val_acc = val_correct / val_total

        print(f"\nEpoch {epoch+1}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.1%}, "
              f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.1%}")

        scheduler.step(val_loss)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            print(f"New best model! Val Loss: {val_loss:.4f}")

    # Load best model
    if best_model_state:
        model.load_state_dict(best_model_state)

    # Save fine-tuned model
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        save_path = output_dir / "finetuned_webcam_model.pth"
        torch.save({
            'model_state_dict': model.state_dict(),
            'val_loss': best_val_loss,
            'val_acc': val_acc,
        }, save_path)
        print(f"\nFine-tuned model saved to: {save_path}")

    return model


def main():
    parser = argparse.ArgumentParser(description="Fine-tune model on webcam rPPG data")
    parser.add_argument("--model", choices=["1dcbl", "tcn"], default="1dcbl")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--freeze-early", action="store_true", help="Freeze early layers")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load pre-trained model
    model_configs = {
        "1dcbl": (MODEL_DIR / "model_1dcbl" / "best_model.pth", CNNBiLSTM),
        "tcn": (MODEL_DIR / "model_tcn" / "best_model.pth", CNNTCN),
    }
    checkpoint_path, model_class = model_configs[args.model]

    print(f"\nLoading pre-trained {args.model.upper()} model...")
    model = load_pretrained_model(model_class, checkpoint_path, device)

    # Freeze early layers if requested
    if args.freeze_early:
        print("\nFreezing early layers for transfer learning...")
        freeze_early_layers(model, freeze_layers=['conv', 'lstm', 'tcn'])

    # Create synthetic webcam dataset
    # TODO: Replace this with real webcam rPPG data collection!
    print("\nLoading clinical training data...")
    clinical_data = np.load(ROOT_DIR / "data" / "train" / "train_segments.npy")
    clinical_labels = np.load(ROOT_DIR / "data" / "train" / "train_labels.npy")

    webcam_data, webcam_labels = create_synthetic_webcam_dataset(
        clinical_data, clinical_labels, num_augmented=2000
    )

    # Split into train/val
    X_train, X_val, y_train, y_val = train_test_split(
        webcam_data, webcam_labels, test_size=0.2, random_state=42, stratify=webcam_labels
    )

    print(f"\nDataset sizes:")
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val: {len(X_val)} samples")

    # Create data loaders
    train_dataset = WebcamRPPGDataset(X_train, y_train)
    val_dataset = WebcamRPPGDataset(X_val, y_val)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Fine-tune
    print(f"\nFine-tuning for {args.epochs} epochs...")
    output_dir = MODEL_DIR / f"model_{args.model}_webcam"
    model = finetune_model(
        model, train_loader, val_loader, device,
        epochs=args.epochs, learning_rate=args.lr, output_dir=output_dir
    )

    print("\n" + "="*50)
    print("Fine-tuning complete!")
    print(f"To use the fine-tuned model, update:")
    print(f"  checkpoint='finetuned_webcam_model.pth'")
    print("="*50)


if __name__ == "__main__":
    main()
