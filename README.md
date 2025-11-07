# Hackathon - PPG Arrhythmia Detection

## PPG Arrhythmia Toolkit

This folder now ships as a miniature toolkit for the CAIRE arrhythmia competition.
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
