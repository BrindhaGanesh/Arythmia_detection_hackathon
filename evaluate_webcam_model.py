"""
Evaluate Model on Manually Labeled Webcam rPPG Data

This script:
1. Loads the manually labeled webcam rPPG segments
2. Runs model predictions on them
3. Compares predictions vs manual labels (ground truth)
4. Generates detailed metrics and analysis

This tells us if the model works correctly on webcam rPPG data!
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Paths
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"

sys.path.insert(0, str(SRC_DIR))

from deep_models import CNNBiLSTM, CNNTCN


def load_model(model_name="1dcbl"):
    """Load trained model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model_configs = {
        "1dcbl": (MODEL_DIR / "model_1dcbl" / "best_model.pth", CNNBiLSTM),
        "tcn": (MODEL_DIR / "model_tcn" / "best_model.pth", CNNTCN),
    }

    checkpoint_path, model_class = model_configs[model_name]

    model = model_class().to(device)

    try:
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        state = torch.load(checkpoint_path, map_location=device)

    if 'model_state_dict' in state:
        model.load_state_dict(state['model_state_dict'])
    else:
        model.load_state_dict(state)

    model.eval()
    return model, device


def predict_segments(model, segments, device):
    """Run model predictions on segments."""
    # Convert to tensor
    X = torch.from_numpy(segments).float().unsqueeze(1).to(device)

    predictions = []
    probabilities = []

    with torch.no_grad():
        # Process in batches
        batch_size = 32
        for i in range(0, len(X), batch_size):
            batch = X[i:i + batch_size]
            logits = model(batch)
            probs = F.softmax(logits, dim=1)

            # Get predictions (class 1 = arrhythmia)
            preds = (probs[:, 1] >= 0.5).cpu().numpy()
            prob_arrhythmia = probs[:, 1].cpu().numpy()

            predictions.extend(preds.astype(int))
            probabilities.extend(prob_arrhythmia)

    return np.array(predictions), np.array(probabilities)


def evaluate_model(y_true, y_pred, y_probs):
    """Calculate evaluation metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred),
    }

    # AUC only if we have both classes
    if len(np.unique(y_true)) > 1:
        metrics['auc'] = roc_auc_score(y_true, y_probs)
    else:
        metrics['auc'] = None

    return metrics


def print_results(metrics, y_true, y_pred, model_name):
    """Print detailed results."""
    print("\n" + "="*70)
    print(f"MODEL EVALUATION ON MANUALLY LABELED WEBCAM rPPG DATA")
    print("="*70)
    print(f"\nModel: {model_name.upper()}")
    print(f"Total samples: {len(y_true)}")
    print(f"\nGround Truth (Your Manual Labels):")
    print(f"  Normal (0):     {np.sum(y_true == 0)} samples ({np.sum(y_true == 0)/len(y_true)*100:.1f}%)")
    print(f"  Arrhythmia (1): {np.sum(y_true == 1)} samples ({np.sum(y_true == 1)/len(y_true)*100:.1f}%)")

    print(f"\nModel Predictions:")
    print(f"  Normal (0):     {np.sum(y_pred == 0)} samples ({np.sum(y_pred == 0)/len(y_pred)*100:.1f}%)")
    print(f"  Arrhythmia (1): {np.sum(y_pred == 1)} samples ({np.sum(y_pred == 1)/len(y_pred)*100:.1f}%)")

    print("\n" + "-"*70)
    print("METRICS:")
    print("-"*70)
    print(f"Accuracy:  {metrics['accuracy']:.1%}")
    print(f"Precision: {metrics['precision']:.1%}")
    print(f"Recall:    {metrics['recall']:.1%}")
    print(f"F1-Score:  {metrics['f1']:.1%}")
    if metrics['auc'] is not None:
        print(f"AUC:       {metrics['auc']:.4f}")

    print("\n" + "-"*70)
    print("CONFUSION MATRIX:")
    print("-"*70)
    cm = metrics['confusion_matrix']
    print("                Predicted")
    print("              Normal  Arrhythmia")
    print(f"Actual Normal     {cm[0,0]:3d}      {cm[0,1]:3d}")
    print(f"     Arrhythmia   {cm[1,0]:3d}      {cm[1,1]:3d}")

    print("\n" + "-"*70)
    print("CLASSIFICATION REPORT:")
    print("-"*70)
    print(classification_report(y_true, y_pred, target_names=['Normal', 'Arrhythmia'], zero_division=0))

    print("="*70)


def analyze_errors(y_true, y_pred, y_probs, segments):
    """Analyze where the model makes errors."""
    print("\nERROR ANALYSIS:")
    print("-"*70)

    errors = y_true != y_pred
    num_errors = np.sum(errors)

    if num_errors == 0:
        print("No errors! Model is 100% accurate on this data.")
        return

    print(f"Total errors: {num_errors}/{len(y_true)} ({num_errors/len(y_true)*100:.1f}%)")

    # False positives (predicted arrhythmia, actually normal)
    fp = (y_pred == 1) & (y_true == 0)
    num_fp = np.sum(fp)
    if num_fp > 0:
        print(f"\nFalse Positives: {num_fp}")
        print("  Model predicted ARRHYTHMIA but you labeled as NORMAL")
        fp_probs = y_probs[fp]
        print(f"  Average confidence: {fp_probs.mean():.1%} (range: {fp_probs.min():.1%} - {fp_probs.max():.1%})")

    # False negatives (predicted normal, actually arrhythmia)
    fn = (y_pred == 0) & (y_true == 1)
    num_fn = np.sum(fn)
    if num_fn > 0:
        print(f"\nFalse Negatives: {num_fn}")
        print("  Model predicted NORMAL but you labeled as ARRHYTHMIA")
        fn_probs = y_probs[fn]
        print(f"  Average confidence: {(1-fn_probs).mean():.1%} (range: {(1-fn_probs).min():.1%} - {(1-fn_probs).max():.1%})")

    print()


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate model on labeled webcam data")
    parser.add_argument("--model", choices=["1dcbl", "tcn"], default="1dcbl",
                       help="Model to evaluate")
    args = parser.parse_args()

    # Load labeled data
    labeled_file = DATA_DIR / "labeled_webcam_data.npz"

    if not labeled_file.exists():
        print("="*70)
        print("ERROR: No labeled data found!")
        print("="*70)
        print(f"\nExpected file: {labeled_file}")
        print("\nYou need to run data_collector.py first to create labeled data!")
        print("\nSteps:")
        print("  1. Run: python data_collector.py")
        print("  2. Capture webcam rPPG segments")
        print("  3. Manually label each as Normal or Arrhythmia")
        print("  4. Save the data")
        print("  5. Then run this script again")
        print("="*70)
        return 1

    print(f"Loading labeled data from: {labeled_file}")
    data = np.load(labeled_file)
    segments = data['segments']
    labels = data['labels']

    print(f"Loaded {len(labels)} labeled segments")

    if len(labels) < 5:
        print("\n" + "="*70)
        print("WARNING: Very few samples!")
        print("="*70)
        print("You should label at least 10-20 segments for reliable evaluation.")
        print("Run data_collector.py to add more labeled samples.")
        print("="*70)
        response = input("\nContinue anyway? (y/n): ")
        if response.lower() != 'y':
            return 0

    # Load model
    print(f"\nLoading {args.model.upper()} model...")
    model, device = load_model(args.model)
    print(f"Model loaded on: {device}")

    # Run predictions
    print("\nRunning model predictions...")
    predictions, probabilities = predict_segments(model, segments, device)

    # Evaluate
    metrics = evaluate_model(labels, predictions, probabilities)

    # Print results
    print_results(metrics, labels, predictions, args.model)

    # Error analysis
    analyze_errors(labels, predictions, probabilities, segments)

    # Interpretation
    print("\nINTERPRETATION:")
    print("-"*70)
    acc = metrics['accuracy']

    if acc >= 0.9:
        print("Excellent! The model works very well on webcam rPPG data.")
        print("Your manual labels match the model's predictions closely.")
    elif acc >= 0.7:
        print("Good! The model performs reasonably on webcam rPPG data.")
        print("There are some differences between model predictions and your labels.")
    elif acc >= 0.5:
        print("Fair performance. Model predictions differ significantly from your labels.")
        print("This could mean:")
        print("  - Domain mismatch between clinical PPG (training) and webcam rPPG")
        print("  - Different interpretation of arrhythmia patterns")
        print("  - Signal quality issues")
    else:
        print("Poor performance. Model predictions are very different from your labels.")
        print("Possible causes:")
        print("  - Severe domain mismatch")
        print("  - Preprocessing issues")
        print("  - Model may need fine-tuning for webcam rPPG")

    # Check if model predicts all arrhythmia
    if np.sum(predictions == 1) / len(predictions) > 0.9:
        print("\nWARNING: Model predicts ARRHYTHMIA for >90% of segments!")
        print("This confirms the domain mismatch issue we saw earlier.")
        print("\nPossible solutions:")
        print("  1. Fine-tune the model on labeled webcam data")
        print("  2. Collect more diverse webcam samples")
        print("  3. Adjust decision threshold (currently 0.5)")

    print("="*70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
