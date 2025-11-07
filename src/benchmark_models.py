"""
Benchmark saved arrhythmia detection models on the official dataset splits.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from deep_models import CNNBiLSTM
from feature_engineering import extract_features

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
CLASSICAL_MODEL_DIR = MODEL_DIR / "model_rfxg"
DEEP_MODEL_DIR = MODEL_DIR / "model_1dcbl"


def find_model_file(preferred_dir: Path, filename: str) -> Path:
    preferred = preferred_dir / filename
    if preferred.exists():
        return preferred
    legacy = MODEL_DIR / filename
    if legacy.exists():
        return legacy
    return preferred


def load_split(split: str) -> Tuple[np.ndarray, np.ndarray]:
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    base = DATA_PATH / split
    segments = np.load(base / f"{split}_segments.npy")
    labels = np.load(base / f"{split}_labels.npy")
    return segments, labels


def sanitize_features(df):
    return df.replace([np.inf, -np.inf], np.nan).fillna(0)


def compute_metrics(y_true, y_pred, y_proba=None) -> Dict[str, float]:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average='weighted', zero_division=0),
        "recall": recall_score(y_true, y_pred, average='weighted', zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }
    if y_proba is not None:
        try:
            metrics["auc_roc"] = roc_auc_score(y_true, y_proba)
        except ValueError:
            metrics["auc_roc"] = float("nan")
    return {k: float(v) for k, v in metrics.items()}


def benchmark_classical(signals, labels) -> Dict[str, Dict[str, float]]:
    scaler_path = find_model_file(CLASSICAL_MODEL_DIR, "feature_scaler.pkl")
    if not scaler_path.exists():
        print("⚠️  feature_scaler.pkl not found; skipping RandomForest/XGBoost benchmarks.")
        return {}

    print("\n[Classical] Extracting features...")
    feature_df = sanitize_features(extract_features(signals))
    scaler = joblib.load(scaler_path)
    X = scaler.transform(feature_df)

    results = {}
    for name, filename in [("Random Forest", "random_forest.pkl"), ("XGBoost", "xgboost.pkl")]:
        model_path = find_model_file(CLASSICAL_MODEL_DIR, filename)
        if not model_path.exists():
            print(f"⚠️  {filename} missing; skipping {name}.")
            continue

        model = joblib.load(model_path)
        print(f"\n[Classical] Evaluating {name}...")
        start = time.perf_counter()
        y_pred = model.predict(X)
        elapsed = time.perf_counter() - start
        y_proba = model.predict_proba(X)[:, 1]

        metrics = compute_metrics(labels, y_pred, y_proba)
        metrics["latency_ms_per_sample"] = (elapsed / len(labels)) * 1e3
        metrics["samples_per_sec"] = len(labels) / elapsed if elapsed > 0 else float("inf")
        results[name] = metrics
        print(json.dumps(metrics, indent=2))

    return results


def normalize_signals(signals: np.ndarray) -> np.ndarray:
    normalized = np.zeros_like(signals)
    for i, sig in enumerate(signals):
        scaler = StandardScaler()
        normalized[i] = scaler.fit_transform(sig.reshape(-1, 1)).flatten()
    return normalized


def safe_load_checkpoint(path: Path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def benchmark_deep(signals, labels, batch_size: int, device: torch.device,
                   checkpoint_name: str) -> Dict[str, float]:
    checkpoint_path = find_model_file(DEEP_MODEL_DIR, checkpoint_name)
    if not checkpoint_path.exists():
        print(f"⚠️  {checkpoint_name} not found; skipping CNN-BiLSTM benchmark.")
        return {}

    print("\n[Deep] Preparing tensors...")
    normalized = normalize_signals(signals)
    tensor_dataset = TensorDataset(
        torch.from_numpy(normalized).float().unsqueeze(1),
        torch.from_numpy(labels).long()
    )
    loader = DataLoader(tensor_dataset, batch_size=batch_size, shuffle=False, pin_memory=device.type == 'cuda')

    model = CNNBiLSTM().to(device)
    state_dict = safe_load_checkpoint(checkpoint_path, map_location=device)
    if "model_state_dict" in state_dict:
        model.load_state_dict(state_dict["model_state_dict"])
    else:
        model.load_state_dict(state_dict)
    model.eval()

    print(f"[Deep] Evaluating {checkpoint_name} on {device}...")
    all_preds: List[int] = []
    all_probs: List[float] = []
    start = time.perf_counter()
    with torch.no_grad():
        for batch_x, _ in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            logits = model(batch_x)
            probs = F.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())
    elapsed = time.perf_counter() - start

    metrics = compute_metrics(labels, np.array(all_preds), np.array(all_probs))
    metrics["latency_ms_per_sample"] = (elapsed / len(labels)) * 1e3
    metrics["samples_per_sec"] = len(labels) / elapsed if elapsed > 0 else float("inf")
    print(json.dumps(metrics, indent=2))

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Benchmark saved PPG arrhythmia models.")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size for deep model evaluation.")
    parser.add_argument("--checkpoint", default="best_model.pth", help="Checkpoint file for deep model.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU for deep model benchmarking.")
    parser.add_argument("--report", type=Path, help="Optional JSON file to save aggregated metrics.")
    args = parser.parse_args()

    signals, labels = load_split(args.split)
    all_results = {
        "split": args.split,
        "num_samples": int(len(labels)),
    }

    classical_results = benchmark_classical(signals, labels)
    if classical_results:
        all_results["classical_models"] = classical_results

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    deep_results = benchmark_deep(signals, labels, args.batch_size, device, args.checkpoint)
    if deep_results:
        all_results["deep_model"] = deep_results

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(all_results, indent=2))
        print(f"\n📁 Metrics report saved to {args.report}")


if __name__ == "__main__":
    main()
