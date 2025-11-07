# Hackathon - PPG Arrhythmia Detection

## PPG Arrhythmia Toolkit

This folder ships as a complete toolkit for PPG-based arrhythmia detection, combining classical machine learning, deep learning, and real-time webcam monitoring via remote photoplethysmography (rPPG).

**What We Built:**

- **Multi-model training pipeline**: RandomForest/XGBoost, CNN-BiLSTM, and CNN-TCN architectures
- **Real-time webcam rPPG monitoring**: Extract heart signals from webcam video using WebSocket API
- **Signal processing pipeline**: Kalman filtering, bandpass filtering, and distribution matching for noisy real-world signals
- **Live dashboard**: PyQt6 GUI showing real-time waveforms and arrhythmia predictions

All Python sources live under `src/` and share the same `data/` and `models/` directories so that every workflow reads the same inputs and produces compatible outputs.

### Folder layout

```text
ppg_arrhythmia_notebook/
├── data/                     # Provided numpy segments/labels (not included in repo)
├── models/
│   ├── model_rfxg/           # RandomForest/XGBoost artifacts (scaler, pickled models, reports)
│   ├── model_1dcbl/          # CNN-BiLSTM checkpoints, SWA weights, confusion matrices, metrics
│   └── model_tcn/            # CNN+TCN checkpoints & reports
├── src/                      # All Python sources (analysis, training, benchmarking, dashboard, utils)
├── main.py                   # Interactive launcher
└── README.md                 # This file
```

Key modules inside `src/`:

| File | Purpose |
| ---- | ------- |
| `analyze_data.py` | Exploratory stats/plots over train & test signals. Checks NaNs, distributions, outliers, class balance, etc. |
| `train_rf_xgb.py` | Complete classical ML pipeline: heavy feature extraction → Robust scaling → RF + XGBoost tuning (GridSearchCV). Saves `random_forest.pkl`, `xgboost.pkl`, and `feature_scaler.pkl` into `models/model_rfxg/`. |
| `train_1dcbl.py` | Deep-learning workflow (1D CNN-BiLSTM with augmentation, mixup, SWA). Outputs checkpoints + reports under `models/model_1dcbl/`. |
| `train_tcn.py` | Alternative deep workflow using a CNN front-end + Temporal Convolutional Network head (dilated causal convs). Shares the same regularization stack and stores artifacts in `models/model_tcn/`. |
| `benchmark_models.py` | Reloads the saved artifacts, recomputes metrics+latency on train/test splits, optionally writes a JSON report. |
| `live_monitor.py` | PyQt6 dashboard that replays synthetic or dataset snippets, runs the CNN-BiLSTM in real time, and fires visual alerts when arrhythmias are detected. |
| `feature_engineering.py`, `deep_models.py` | Shared utilities for feature extraction and neural model definitions. |

The training scripts automatically drop their checkpoints into architecture-specific subfolders (`model_rfxg`, `model_1dcbl`, `model_tcn`). Benchmarking and the live dashboard look in those directories first, but still understand older flat layouts for backward compatibility.

---

## Technical Deep Dive

### Models Trained

We trained three types of models on clinical PPG sensor data:

#### 1. Classical ML: RandomForest + XGBoost
**Why:** Classical models provide interpretable baseline with strong performance on handcrafted features.

**How:**
- Extract 100+ time-domain, frequency-domain, and statistical features per segment
- Features include: mean, std, skewness, kurtosis, entropy, spectral energy, peak detection, zero-crossing rate
- RobustScaler normalization to handle outliers
- 5-fold GridSearchCV hyperparameter tuning
- Ensemble both models for final prediction

**Results:** ~85-90% accuracy on test set with fast inference (<10ms per segment)

#### 2. Deep Learning: CNN-BiLSTM
**Why:** Automatically learns temporal patterns and long-range dependencies in PPG waveforms.

**Architecture:**
```
Input (1000 samples) → 1D CNN (3 layers, kernel=7,5,3) → BiLSTM (128 units) → Dropout → Dense(2)
```

**Training:**
- Data augmentation: Gaussian noise, time warping, amplitude scaling
- Mixup regularization (α=0.2)
- Stochastic Weight Averaging (SWA) for better generalization
- AdamW optimizer with cosine annealing
- Class weights to handle imbalance

**Results:** ~99% accuracy on test set, captures subtle arrhythmia patterns

#### 3. Deep Learning: CNN-TCN
**Why:** Temporal Convolutional Networks use dilated causal convolutions for efficient long-range modeling.

**Architecture:**
```
Input → 1D CNN → TCN (4 residual blocks, dilation=[1,2,4,8]) → Global pooling → Dense(2)
```

**Results:** ~98% accuracy, faster inference than BiLSTM

---

### Real-Time Webcam rPPG Integration

**The Challenge:** Models trained on clean clinical PPG sensor data struggle with noisy webcam-extracted rPPG signals.

#### Domain Mismatch Problem

**Clinical PPG (Training Data):**
- Contact sensor on fingertip/wrist
- High SNR (signal-to-noise ratio)
- Stable baseline, clean waveform morphology
- Normalized to [0,1] range with z-score preprocessing

**Webcam rPPG (Real-Time Inference):**
- Non-contact facial video analysis via CAIRE WebSocket API
- Low SNR, motion artifacts, lighting variations
- Noisy baseline, irregular peaks
- Different amplitude distribution and frequency characteristics

#### Signal Processing Pipeline

To bridge the domain gap, we apply aggressive signal cleaning:

**1. Bandpass Filtering**
```python
butterworth_filter(0.5-4.0 Hz)  # Remove DC drift and high-freq noise
```
**Why:** Isolates heart rate frequencies (30-240 bpm), removes breathing artifacts and sensor noise.

**2. Kalman Filtering**
```python
process_variance = 1e-5
measurement_variance = 0.01
```
**Why:** Optimal recursive filter that estimates true signal state from noisy observations.
- Process variance: How much we trust the signal model
- Measurement variance: How much noise we expect in observations
- Smooths out motion artifacts and sudden spikes

**How it works:**
- Predicts next signal value based on previous state
- Corrects prediction using actual measurement
- Balances model prediction vs noisy data using Kalman gain
- Result: Smoother waveform preserving temporal dynamics

**3. Detrending**
```python
scipy.signal.detrend()
```
**Why:** Removes polynomial trends caused by lighting changes or subject movement.

**4. Z-Score Normalization**
```python
signal = (signal - mean) / std  # Mean=0, Std=1
```
**Why:** Matches training data preprocessing exactly - critical for model performance!

**5. Distribution Matching & KL Divergence**

**Kullback-Leibler Divergence:** Measures how different the webcam signal distribution is from training data.

```python
KL(P||Q) = log(σ_train/σ_signal) + (σ_signal² + (μ_signal - μ_train)²)/(2σ_train²) - 0.5
```

Where:
- μ_train = 0.5314, σ_train = 0.2588 (training data statistics)
- μ_signal, σ_signal = webcam signal statistics after preprocessing

**Interpretation:**
- KL < 0.5: Excellent match (high confidence)
- KL 0.5-2.0: Good match (moderate confidence)
- KL > 2.0: Poor match (low confidence - signal quality issues)

**Why it matters:**
- High KL divergence → signal distribution very different from training data
- Model may produce unreliable predictions
- Acts as quality gate for inference

---

### The Reality: Noisy Signals vs Clean Training Data

**What We Observed:**

Even with all signal processing, webcam rPPG remains challenging:

1. **Initial Predictions:** Model predicted 99%+ arrhythmia for all webcam segments
2. **Root Cause:** Not preprocessing error - fundamental domain shift
3. **KL Divergence:** Often >2.0 indicating severe distribution mismatch

**Why This Happens:**

| Aspect | Clinical PPG Sensor | Webcam rPPG |
|--------|-------------------|-------------|
| Contact | Direct skin contact | Non-contact (2-3 feet away) |
| SNR | 20-30 dB | 5-10 dB |
| Sampling | Dedicated hardware | Facial color changes |
| Artifacts | Minimal | Motion, lighting, compression |
| Morphology | Clear systolic/diastolic peaks | Blurred, irregular peaks |
| Baseline | Stable | Wandering |

**The Kalman Filter Helps But Isn't Enough:**
- Reduces noise but can't recover lost signal fidelity
- Smooths artifacts but can't add missing morphological details
- Models trained on "perfect" data struggle with "imperfect" real signals

**Potential Solutions:**
1. **Fine-tuning:** Train on labeled webcam rPPG data (domain adaptation)
2. **Data augmentation:** Add synthetic noise to training data
3. **Ensemble:** Combine clinical-trained model with noise-robust features
4. **Threshold tuning:** Adjust decision boundary for webcam domain
5. **Signal quality rejection:** Only predict on high-quality segments (KL < 1.0)

---

### Current Implementation: Tackling Signal Noise

**Our Multi-Stage Noise Reduction Pipeline:**

When raw rPPG data arrives from the CAIRE WebSocket API, it goes through the following processing chain in `src/signal_processor.py`:

#### Stage 1: Raw Signal Cleaning
```python
# Input: Noisy rPPG from API (baseline drift, motion artifacts, outliers)
raw_signal = api_response['advanced']['rppg']
```

**Problem:** API returns raw facial color fluctuations with:
- Low-frequency baseline wander (subject movement, lighting drift)
- High-frequency noise (video compression, quantization)
- Motion artifacts (head movement, facial expressions)
- Outliers (sudden lighting changes, frame drops)

#### Stage 2: Bandpass Filtering (0.5-4.0 Hz)
```python
filtered = butter_bandpass_filter(signal, lowcut=0.5, highcut=4.0, fs=30, order=4)
```

**What it does:**
- **Removes DC offset and trends** below 0.5 Hz (breathing, posture shifts)
- **Removes high-frequency noise** above 4.0 Hz (video artifacts, electrical noise)
- **Preserves heart rate band** 0.5-4.0 Hz = 30-240 bpm

**Why 4th order Butterworth:**
- Flat passband (no ripples in heart rate frequencies)
- Steep rolloff (aggressive noise rejection)
- Zero-phase filtering (no temporal distortion)

#### Stage 3: Kalman Filtering
```python
kalman_filtered = apply_kalman_filter(
    signal,
    process_variance=1e-5,    # Trust signal model (low variance)
    measurement_variance=0.01  # Expect 1% noise in observations
)
```

**What it does:**
- **State estimation:** Predicts "true" signal value at time t
- **Measurement update:** Corrects prediction using noisy observation
- **Optimal smoothing:** Balances model vs data using Kalman gain

**How the recursive algorithm works:**
```
1. Predict: x̂_pred = x̂_est (assume constant signal)
2. Update uncertainty: P_pred = P_est + process_variance
3. Kalman gain: K = P_pred / (P_pred + measurement_variance)
4. Correct: x̂_est = x̂_pred + K * (measurement - x̂_pred)
5. Update uncertainty: P_est = (1 - K) * P_pred
```

**Effect:**
- Smooths sudden spikes from motion artifacts
- Preserves underlying waveform morphology
- Reduces noise by ~50-60% while maintaining peak structure

**Parameter tuning:**
- **Low process_variance (1e-5):** "Signal shouldn't change much between samples"
- **Moderate measurement_variance (0.01):** "Observations are ~1% noisy"
- These values optimized empirically for webcam rPPG characteristics

#### Stage 4: Detrending
```python
detrended = scipy.signal.detrend(signal, type='linear')
```

**What it does:**
- Removes linear trends from baseline drift
- Centers signal around zero mean
- Prepares for normalization

**Why needed after bandpass:**
- Some residual drift may remain
- Ensures zero mean for z-score normalization

#### Stage 5: Segmentation (1000 samples ≈ 33 seconds @ 30 Hz)
```python
segments = [signal[i:i+1000] for i in range(0, len(signal)-1000+1, step=250)]
```

**Why overlap:**
- 75% overlap (250-sample steps) catches arrhythmia at segment boundaries
- Provides multiple predictions per time window for confidence estimation

#### Stage 6: Z-Score Normalization
```python
normalized = (segment - segment.mean()) / segment.std()
```

**Critical:** Matches training data preprocessing exactly!
- Training data: z-scored clinical PPG
- Inference: must apply identical transform
- **Early mistake:** We tried [0,1] normalization → 99% false positives

#### Stage 7: Quality Assessment (KL Divergence)
```python
kl_div = compute_kl_divergence(normalized_segment, ref_mean=0.5314, ref_std=0.2588)

if kl_div > 2.0:
    quality = "Poor - Low Confidence"
elif kl_div > 0.5:
    quality = "Good - Moderate Confidence"
else:
    quality = "Excellent - High Confidence"
```

**Purpose:** Quantify distribution shift from training data
- Acts as quality gate for predictions
- High KL → warn user about low confidence

---

### Current Results

**On Clinical PPG Test Data:**
- CNN-BiLSTM: 99.2% accuracy
- CNN-TCN: 98.8% accuracy
- KL divergence: ~0.1-0.3 (excellent match)

**On Webcam rPPG (After All Processing):**
- Heart rate detection: Works reliably when face visible
- KL divergence: 1.5-3.5 (moderate to poor match)
- Arrhythmia predictions: 80-99% arrhythmia (high false positive rate)

**Why the gap persists:**
- Kalman filter reduces noise but can't recover signal fidelity lost at capture
- Bandpass removes artifacts but can't restore blurred peak morphology
- Fundamental SNR difference: sensor 20-30dB vs webcam 5-10dB
- Model has never seen this type of degradation during training

---

### Future Improvements

**Short-term (Implementable Now):**

1. **Adaptive Kalman Parameters**
   ```python
   # Adjust variance based on signal quality
   if hr_confidence < 0.7:
       measurement_variance *= 2  # Trust observations less
   ```

2. **Multi-stage Filtering**
   ```python
   # Cascaded filtering for heavy noise
   signal = bandpass(signal)
   signal = kalman_filter(signal)
   signal = savitzky_golay_filter(signal)  # Polynomial smoothing
   ```

3. **Peak Enhancement**
   ```python
   # Sharpen peaks before model inference
   from scipy.ndimage import gaussian_laplace
   enhanced = signal - 0.3 * gaussian_laplace(signal, sigma=2)
   ```

4. **Ensemble with Quality Weights**
   ```python
   # Weight predictions by KL divergence
   confidence = 1.0 / (1.0 + kl_divergence)
   final_pred = weighted_ensemble([model1, model2], weights=[confidence, 1-confidence])
   ```

**Medium-term (Requires Data Collection):**

5. **Domain Adaptation via Fine-tuning**
   - Collect 100-200 labeled webcam rPPG segments
   - Freeze CNN layers, fine-tune only BiLSTM and classifier
   - Use `src/finetune_webcam.py` (already implemented)

6. **Adversarial Domain Adaptation**
   ```python
   # Train domain discriminator: clinical vs webcam
   # Add gradient reversal to confuse discriminator
   # Forces model to learn domain-invariant features
   ```

7. **Noise-Augmented Training**
   - Add synthetic noise to clinical PPG during training
   - Match webcam noise characteristics (Gaussian + motion artifacts)
   - Model learns to be robust to degradation

**Long-term (Research Directions):**

8. **Signal Quality Index (SQI) Model**
   - Separate CNN to predict signal quality score
   - Only run arrhythmia model if SQI > threshold
   - Rejects unreliable segments automatically

9. **Wavelet Denoising**
   ```python
   # Multi-resolution decomposition
   coeffs = pywt.wavedec(signal, 'db4', level=5)
   # Threshold small coefficients (noise)
   # Reconstruct cleaner signal
   ```

10. **Physiologically-Constrained Models**
    - Add loss terms enforcing heart rate consistency
    - Penalize predictions inconsistent with detected HR
    - Incorporate cardiac cycle constraints

11. **Transfer Learning from Related Domains**
    - Pre-train on PPG + ECG data
    - Pre-train on video HR estimation datasets
    - Transfer knowledge to arrhythmia detection

**The Fundamental Tradeoff:**
- More aggressive filtering → cleaner signal, but risk removing real arrhythmia patterns
- Less filtering → preserve patterns, but model confused by noise
- Current implementation: Conservative filtering + quality warnings

---

### Interactive launcher

Run everything from a single menu:

```powershell
conda activate hackenv
python main.py
```

Menu options:

1. **Analyze dataset** – runs `src/analyze_data.py`.
2. **Train RandomForest + XGBoost** – full classical pipeline (CPU by default; export `FORCE_GPU=1` to require CUDA-enabled XGBoost).
3. **Train CNN-BiLSTM** – deep pipeline (automatically uses CUDA if available).
4. **Train CNN+TCN** – lightweight Temporal Convolutional variant with dilated residual blocks.
5. **Benchmark saved models** – evaluates both classical and deep models on any split.
6. **Launch live dashboard** – select between synthetic signals or looping through the provided dataset; a small PyQt6 window streams waveforms and flags anomalies.
7. **Launch integrated webcam monitor** – captures real webcam video via WebSocket API, extracts rPPG, and runs model inference in real-time.

Each menu item simply invokes the corresponding script under `src/`, so you can also run them manually:

```powershell
python src/train_rf_xgb.py
python src/train_1dcbl.py
python src/train_tcn.py
python src/benchmark_models.py --split test --report models/test_metrics.json
python src/live_monitor.py --source dataset --dataset-split test --interval 900
```

### Notes & requirements

- The repository includes `environment.yml`, an exact export of the `hackenv` conda environment used here (CUDA-enabled PyTorch/XGBoost, PyQt6, etc.). Recreate it with:

  ```powershell
  conda env create -f environment.yml
  conda activate hackenv
  ```

- Install the Python dependencies listed in the competition starter (NumPy, SciPy, pandas, matplotlib, seaborn, scikit-learn, PyTorch, XGBoost, PyQt6, tqdm, joblib).
- Classical training extracts thousands of features and runs 5-fold GridSearchCV over 144 combinations, so expect several CPU-hours unless you shrink the grid.
- Deep training writes checkpoints to `models/`. The benchmark and dashboard scripts expect these files, so train at least once before running them.
- `live_monitor.py` defaults to synthetic signals with occasional arrhythmic spikes. Launch it with `--source dataset` to visualize "real" weird beats straight from the provided splits.

Happy experimenting!
