"""
ML PIPELINE - Random Forest + XGBoost (needs xgboost_gpu wheel building, otherwise cpu: traintime: 7 hours approx!:: intel-i7_1300K)
With comprehensive feature engineering for PPG signals
Best practices: feature extraction, hyperparameter tuning, cross-validation
"""

import json
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import signal, stats
from scipy.fft import fft, fftfreq
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler
from xgboost import XGBClassifier
import xgboost as xgb
import warnings
from feature_engineering import extract_features
warnings.filterwarnings('ignore')

# Configuration
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)
CLASSICAL_MODEL_DIR = MODEL_DIR / "model_rfxg"
CLASSICAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
FORCE_GPU = os.environ.get("FORCE_GPU", "0") == "1"


def _xgb_has_cuda_support() -> bool:
    """Return True if the current XGBoost build includes CUDA support."""
    try:
        info = str(xgb.build_info()).upper()
    except Exception:
        return False
    return any(flag in info for flag in ("USE_CUDA=ON", "USE_CUDA=1", "USE_CUDA=TRUE"))


XGB_GPU_AVAILABLE = _xgb_has_cuda_support()
HAS_DEVICE_PARAM = 'device' in XGBClassifier().get_params()

print("=" * 80)
print("🌲 PROFESSIONAL CLASSICAL ML - Random Forest + XGBoost")
print("=" * 80)
print("ℹ️  Random Forest relies on scikit-learn and will always run on CPU.")
if XGB_GPU_AVAILABLE:
    print("⚡️  Detected CUDA-enabled XGBoost build. gpu_hist/predictor will run on the GPU.")
elif FORCE_GPU:
    raise RuntimeError(
        "XGBoost was installed without CUDA support, so GPU acceleration is unavailable.\n"
        "Reinstall a GPU-enabled build (e.g., via `conda install -c rapidsai -c nvidia -c conda-forge xgboost`) "
        "or set FORCE_GPU=0 in the environment to allow a CPU fallback."
    )
else:
    print("⚠️  XGBoost build lacks CUDA support. Training will fall back to CPU. "
          "Export FORCE_GPU=1 to require a GPU build.")

# ==================== LOAD DATA ====================
print("\n📂 Loading data...")
train_segments = np.load(DATA_PATH / 'train' / 'train_segments.npy')
train_labels = np.load(DATA_PATH / 'train' / 'train_labels.npy')
test_segments = np.load(DATA_PATH / 'test' / 'test_segments.npy')
test_labels = np.load(DATA_PATH / 'test' / 'test_labels.npy')

print(f"Train: {train_segments.shape}, Labels: {train_labels.shape}")
print(f"Test:  {test_segments.shape}, Labels: {test_labels.shape}")

# ==================== FEATURE ENGINEERING ====================
# Extract features
print("\n🔍 Extracting training features...")
X_train_features = extract_features(train_segments)

print("🔍 Extracting test features...")
X_test_features = extract_features(test_segments)

print(f"\n✅ Feature extraction complete!")
print(f"Feature shape: {X_train_features.shape}")
print(f"Feature names: {X_train_features.columns.tolist()[:10]}... ({len(X_train_features.columns)} total)")

# ==================== PREPROCESSING ====================
print("\n🔧 Preprocessing features...")

# Split train into train/val
X_train, X_val, y_train, y_val = train_test_split(
    X_train_features, train_labels,
    test_size=0.15,
    random_state=42,
    stratify=train_labels
)

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test_features.shape}")

# Handle any NaN/Inf values
X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
X_val = X_val.replace([np.inf, -np.inf], np.nan).fillna(0)
X_test_features = X_test_features.replace([np.inf, -np.inf], np.nan).fillna(0)

# Robust Scaling (better for outliers than StandardScaler)
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test_features)

print("✅ Preprocessing complete")

# ==================== CLASS IMBALANCE ====================
print("\n⚖️  Handling class imbalance...")
from sklearn.utils.class_weight import compute_class_weight
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = {i: w for i, w in enumerate(class_weights)}
print(f"Class weights: {class_weight_dict}")

# ==================== RANDOM FOREST ====================
print("\n🌲" + "=" * 79)
print("TRAINING RANDOM FOREST")
print("=" * 80)

print("\n🔍 Hyperparameter tuning with GridSearchCV...")

rf_param_grid = {
    'n_estimators': [200, 300, 500],
    'max_depth': [20, 30, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'max_features': ['sqrt', 'log2'],
    'class_weight': ['balanced', class_weight_dict]
}

rf_base = RandomForestClassifier(random_state=42, n_jobs=-1, verbose=0)

# Stratified K-Fold CV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rf_grid = GridSearchCV(
    rf_base,
    rf_param_grid,
    cv=cv,
    scoring='f1_weighted',
    n_jobs=-1,
    verbose=2
)

print("Training Random Forest (this may take 10-20 minutes)...")
rf_grid.fit(X_train_scaled, y_train)

print(f"\n✅ Best RF parameters: {rf_grid.best_params_}")
print(f"✅ Best CV F1 score: {rf_grid.best_score_:.4f}")

# Best RF model
rf_best = rf_grid.best_estimator_

# Evaluate on validation
rf_val_pred = rf_best.predict(X_val_scaled)
rf_val_acc = accuracy_score(y_val, rf_val_pred)
rf_val_f1 = f1_score(y_val, rf_val_pred, average='weighted')

print(f"\nValidation Results:")
print(f"Accuracy: {rf_val_acc:.4f}")
print(f"F1-Score: {rf_val_f1:.4f}")

# Save model
joblib.dump(rf_best, CLASSICAL_MODEL_DIR / 'random_forest.pkl')
joblib.dump(scaler, CLASSICAL_MODEL_DIR / 'feature_scaler.pkl')
print(f"✅ Random Forest saved to: {CLASSICAL_MODEL_DIR / 'random_forest.pkl'}")

# ==================== XGBOOST ====================
print("\n🚀" + "=" * 79)
print("TRAINING XGBOOST")
print("=" * 80)

print("\n🔍 Hyperparameter tuning with GridSearchCV...")

# Calculate scale_pos_weight for class imbalance
scale_pos_weight = class_weights[1] / class_weights[0]

xgb_param_grid = {
    'n_estimators': [200, 300, 500],
    'max_depth': [6, 8, 10],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
    'scale_pos_weight': [scale_pos_weight],
    'gamma': [0, 0.1, 0.2],
    'reg_alpha': [0, 0.1],  # L1
    'reg_lambda': [1, 1.5]  # L2
}

if XGB_GPU_AVAILABLE:
    xgb_device_params = {'tree_method': 'gpu_hist', 'predictor': 'gpu_predictor'}
    if HAS_DEVICE_PARAM:
        xgb_device_params['device'] = 'cuda'
else:
    xgb_device_params = {'tree_method': 'hist'}
    if HAS_DEVICE_PARAM:
        xgb_device_params['device'] = 'cpu'

xgb_base = XGBClassifier(
    random_state=42,
    n_jobs=1 if XGB_GPU_AVAILABLE else -1,
    eval_metric='logloss',
    use_label_encoder=False,
    **xgb_device_params
)

xgb_grid = GridSearchCV(
    xgb_base,
    xgb_param_grid,
    cv=cv,
    scoring='f1_weighted',
    n_jobs=-1,
    verbose=2
)

print("Training XGBoost (this may take 10-20 minutes)...")
xgb_grid.fit(X_train_scaled, y_train)

print(f"\n✅ Best XGB parameters: {xgb_grid.best_params_}")
print(f"✅ Best CV F1 score: {xgb_grid.best_score_:.4f}")

# Best XGB model
xgb_best = xgb_grid.best_estimator_

# Evaluate on validation
xgb_val_pred = xgb_best.predict(X_val_scaled)
xgb_val_acc = accuracy_score(y_val, xgb_val_pred)
xgb_val_f1 = f1_score(y_val, xgb_val_pred, average='weighted')

print(f"\nValidation Results:")
print(f"Accuracy: {xgb_val_acc:.4f}")
print(f"F1-Score: {xgb_val_f1:.4f}")

# Save model
joblib.dump(xgb_best, CLASSICAL_MODEL_DIR / 'xgboost.pkl')
print(f"✅ XGBoost saved to: {CLASSICAL_MODEL_DIR / 'xgboost.pkl'}")

# ==================== TEST SET EVALUATION ====================
print("\n🧪" + "=" * 79)
print("TEST SET EVALUATION")
print("=" * 80)

results = {}

for name, model in [('Random Forest', rf_best), ('XGBoost', xgb_best)]:
    print(f"\n{name}:")
    print("-" * 40)

    # Predictions
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    # Metrics
    acc = accuracy_score(test_labels, y_pred)
    prec = precision_score(test_labels, y_pred, average='weighted')
    rec = recall_score(test_labels, y_pred, average='weighted')
    f1 = f1_score(test_labels, y_pred, average='weighted')
    auc = roc_auc_score(test_labels, y_proba)

    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"AUC-ROC:   {auc:.4f}")

    results[name] = {
        'accuracy': float(acc),
        'precision': float(prec),
        'recall': float(rec),
        'f1_score': float(f1),
        'auc_roc': float(auc)
    }

    # Confusion Matrix
    cm = confusion_matrix(test_labels, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Healthy', 'Arrhythmic'],
                yticklabels=['Healthy', 'Arrhythmic'])
    plt.title(f'{name} - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(CLASSICAL_MODEL_DIR / f'{name.lower().replace(" ", "_")}_confusion_matrix.png', dpi=150)
    print(f"✅ Confusion matrix saved")

# ==================== FEATURE IMPORTANCE ====================
print("\n📊" + "=" * 79)
print("FEATURE IMPORTANCE (Top 20)")
print("=" * 80)

# RF Feature Importance
rf_importances = pd.DataFrame({
    'feature': X_train_features.columns,
    'importance': rf_best.feature_importances_
}).sort_values('importance', ascending=False)

print("\nRandom Forest Top 20 Features:")
print(rf_importances.head(20).to_string(index=False))

# XGB Feature Importance
xgb_importances = pd.DataFrame({
    'feature': X_train_features.columns,
    'importance': xgb_best.feature_importances_
}).sort_values('importance', ascending=False)

print("\nXGBoost Top 20 Features:")
print(xgb_importances.head(20).to_string(index=False))

# Save feature importances
rf_importances.to_csv(CLASSICAL_MODEL_DIR / 'rf_feature_importance.csv', index=False)
xgb_importances.to_csv(CLASSICAL_MODEL_DIR / 'xgb_feature_importance.csv', index=False)

# Save results
with open(CLASSICAL_MODEL_DIR / 'classical_ml_results.json', 'w') as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 80)
print("🎉 CLASSICAL ML TRAINING COMPLETE!")
print("=" * 80)
print(f"✅ Models saved in: {CLASSICAL_MODEL_DIR}")
print(f"✅ Random Forest Test F1: {results['Random Forest']['f1_score']:.4f}")
print(f"✅ XGBoost Test F1: {results['XGBoost']['f1_score']:.4f}")
print("=" * 80)
