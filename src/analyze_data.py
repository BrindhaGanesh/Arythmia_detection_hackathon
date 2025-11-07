"""
DATA ANALYSIS sccript for PPG Arrhythmia Dataset
Check for: missing values, outliers, distribution, normalization needs, class balance
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats

# Configuration
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data"
TRAIN_DIR = DATA_PATH / "train"
TEST_DIR = DATA_PATH / "test"

print("=" * 80)
print("🔬 COMPREHENSIVE DATA ANALYSIS - PPG ARRHYTHMIA DATASET")
print("=" * 80)

# ==================== LOAD DATA ====================
print("\n📂 Loading dataset...")
train_segments = np.load(TRAIN_DIR / 'train_segments.npy')
train_labels = np.load(TRAIN_DIR / 'train_labels.npy')
test_segments = np.load(TEST_DIR / 'test_segments.npy')
test_labels = np.load(TEST_DIR / 'test_labels.npy')

# Load metadata if available
try:
    train_metadata = pd.read_csv(TRAIN_DIR / 'train_metadata.csv')
    test_metadata = pd.read_csv(TEST_DIR / 'test_metadata.csv')
    print("✅ Metadata loaded")
except:
    train_metadata = None
    test_metadata = None
    print("⚠️  No metadata found")

print(f"✅ Train: {train_segments.shape}, Labels: {train_labels.shape}")
print(f"✅ Test:  {test_segments.shape}, Labels: {test_labels.shape}")

# ==================== 1. CHECK FOR MISSING VALUES ====================
print("\n" + "=" * 80)
print("1️⃣  MISSING VALUES CHECK")
print("=" * 80)

train_nan = np.isnan(train_segments).sum()
train_inf = np.isinf(train_segments).sum()
test_nan = np.isnan(test_segments).sum()
test_inf = np.isinf(test_segments).sum()

print(f"Training NaN values:    {train_nan:,} ({train_nan/train_segments.size*100:.4f}%)")
print(f"Training Inf values:    {train_inf:,} ({train_inf/train_segments.size*100:.4f}%)")
print(f"Test NaN values:        {test_nan:,} ({test_nan/test_segments.size*100:.4f}%)")
print(f"Test Inf values:        {test_inf:,} ({test_inf/test_segments.size*100:.4f}%)")

label_check_train = np.all(np.isin(train_labels, [0, 1]))
label_check_test = np.all(np.isin(test_labels, [0, 1]))
print(f"\n✅ Training labels valid (only 0,1): {label_check_train}")
print(f"✅ Test labels valid (only 0,1):     {label_check_test}")

# ==================== 2. DATA DISTRIBUTION ANALYSIS ====================
print("\n" + "=" * 80)
print("2️⃣  DATA DISTRIBUTION ANALYSIS")
print("=" * 80)

print("\nTRAINING SET STATISTICS:")
print(f"  Min:     {train_segments.min():.6f}")
print(f"  Max:     {train_segments.max():.6f}")
print(f"  Mean:    {train_segments.mean():.6f}")
print(f"  Median:  {np.median(train_segments):.6f}")
print(f"  Std:     {train_segments.std():.6f}")
print(f"  Q1:      {np.percentile(train_segments, 25):.6f}")
print(f"  Q3:      {np.percentile(train_segments, 75):.6f}")

print("\nTEST SET STATISTICS:")
print(f"  Min:     {test_segments.min():.6f}")
print(f"  Max:     {test_segments.max():.6f}")
print(f"  Mean:    {test_segments.mean():.6f}")
print(f"  Median:  {np.median(test_segments):.6f}")
print(f"  Std:     {test_segments.std():.6f}")

# ==================== 3. CLASS BALANCE ====================
print("\n" + "=" * 80)
print("3️⃣  CLASS BALANCE")
print("=" * 80)

train_unique, train_counts = np.unique(train_labels, return_counts=True)
test_unique, test_counts = np.unique(test_labels, return_counts=True)

print("\nTRAINING SET:")
for cls, cnt in zip(train_unique, train_counts):
    print(f"  Class {cls} ({'Healthy' if cls==0 else 'Arrhythmic'}): {cnt:,} ({cnt/len(train_labels)*100:.2f}%)")

print("\nTEST SET:")
for cls, cnt in zip(test_unique, test_counts):
    print(f"  Class {cls} ({'Healthy' if cls==0 else 'Arrhythmic'}): {cnt:,} ({cnt/len(test_labels)*100:.2f}%)")

imbalance_ratio = train_counts[1] / train_counts[0]
print(f"\n⚠️  Imbalance Ratio (Arrhythmic/Healthy): {imbalance_ratio:.2f}x")
if imbalance_ratio > 2:
    print("   🔴 SEVERE IMBALANCE - Use class weights or SMOTE!")
elif imbalance_ratio > 1.5:
    print("   🟡 MODERATE IMBALANCE - Consider class weights")
else:
    print("   🟢 BALANCED DATASET")

# ==================== 4. OUTLIER DETECTION ====================
print("\n" + "=" * 80)
print("4️⃣  OUTLIER DETECTION")
print("=" * 80)

# Z-score method (values beyond 3 std devs)
z_scores = np.abs(stats.zscore(train_segments, axis=None))
outliers = (z_scores > 3).sum()
print(f"Outliers (|z| > 3):  {outliers:,} ({outliers/train_segments.size*100:.4f}%)")

# IQR method
Q1 = np.percentile(train_segments, 25)
Q3 = np.percentile(train_segments, 75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
iqr_outliers = ((train_segments < lower_bound) | (train_segments > upper_bound)).sum()
print(f"Outliers (IQR):      {iqr_outliers:,} ({iqr_outliers/train_segments.size*100:.4f}%)")

# ==================== 5. NORMALIZATION NEEDS ====================
print("\n" + "=" * 80)
print("5️⃣  NORMALIZATION ASSESSMENT")
print("=" * 80)

# Check if data is already normalized
is_zero_centered = abs(train_segments.mean()) < 0.1
is_unit_variance = 0.8 < train_segments.std() < 1.2
is_scaled_0_1 = (train_segments.min() >= 0) and (train_segments.max() <= 1)

print(f"Zero-centered (mean ≈ 0):      {is_zero_centered} (mean = {train_segments.mean():.4f})")
print(f"Unit variance (std ≈ 1):       {is_unit_variance} (std = {train_segments.std():.4f})")
print(f"Scaled to [0,1]:               {is_scaled_0_1} (min={train_segments.min():.4f}, max={train_segments.max():.4f})")

print("\n📊 RECOMMENDATION:")
if not is_zero_centered and not is_unit_variance:
    print("   🔴 DATA NEEDS NORMALIZATION!")
    print("   ➡️  Recommended: StandardScaler (z-score normalization)")
    print("   ➡️  Alternative: MinMaxScaler or RobustScaler")
else:
    print("   🟢 Data appears normalized already")

# ==================== 6. SIGNAL QUALITY CHECK ====================
print("\n" + "=" * 80)
print("6️⃣  SIGNAL QUALITY CHECK")
print("=" * 80)

# Check for flat/dead signals (std = 0)
flat_signals_train = (train_segments.std(axis=1) == 0).sum()
flat_signals_test = (test_segments.std(axis=1) == 0).sum()

print(f"Flat signals (std=0) in train: {flat_signals_train}")
print(f"Flat signals (std=0) in test:  {flat_signals_test}")

# Check variance distribution
low_variance_train = (train_segments.std(axis=1) < 0.01).sum()
high_variance_train = (train_segments.std(axis=1) > 10).sum()

print(f"Low variance signals (std<0.01):  {low_variance_train}")
print(f"High variance signals (std>10):   {high_variance_train}")

# ==================== 7. SAMPLE SIGNALS PER CLASS ====================
print("\n" + "=" * 80)
print("7️⃣  PER-CLASS STATISTICS")
print("=" * 80)

for cls in [0, 1]:
    cls_data = train_segments[train_labels == cls]
    print(f"\nClass {cls} ({'Healthy' if cls==0 else 'Arrhythmic'}):")
    print(f"  Samples:  {len(cls_data):,}")
    print(f"  Mean:     {cls_data.mean():.6f}")
    print(f"  Std:      {cls_data.std():.6f}")
    print(f"  Min:      {cls_data.min():.6f}")
    print(f"  Max:      {cls_data.max():.6f}")

# ==================== 8. METADATA ANALYSIS ====================
if train_metadata is not None:
    print("\n" + "=" * 80)
    print("8️⃣  METADATA ANALYSIS")
    print("=" * 80)
    print("\nColumns:", train_metadata.columns.tolist())
    print("\nFirst few rows:")
    print(train_metadata.head())
    print("\nMissing values in metadata:")
    print(train_metadata.isnull().sum())

# ==================== FINAL SUMMARY ====================
print("\n" + "=" * 80)
print("📋 ANALYSIS SUMMARY & RECOMMENDATIONS")
print("=" * 80)

print("\n✅ DATA QUALITY:")
issues = []
if train_nan > 0 or test_nan > 0:
    issues.append("NaN values present")
if train_inf > 0 or test_inf > 0:
    issues.append("Inf values present")
if flat_signals_train > 0 or flat_signals_test > 0:
    issues.append("Flat signals detected")

if issues:
    print(f"   🔴 Issues found: {', '.join(issues)}")
    print("   ➡️  Need preprocessing to handle these")
else:
    print("   🟢 No major data quality issues")

print("\n✅ PREPROCESSING STEPS NEEDED:")
steps = []
if not is_zero_centered and not is_unit_variance:
    steps.append("1. Normalize data (StandardScaler or per-sample z-score)")
if imbalance_ratio > 2:
    steps.append("2. Handle class imbalance (use class_weight or SMOTE)")
if outliers > 0:
    steps.append("3. Consider outlier handling (clipping or robust scaling)")

if steps:
    for step in steps:
        print(f"   {step}")
else:
    print("   🟢 Data ready for training!")

print("\n✅ RECOMMENDED MODEL:")
print("   🎯 1D CNN-BiLSTM (best for time-series physiological signals)")
print("   🎯 Alternative: 1D ResNet or Transformer")
print("   🎯 Baseline: Random Forest with engineered features (HRV, peaks, etc.)")

print("\n" + "=" * 80)
print("Analysis complete! Ready to build the model.")
print("=" * 80)
