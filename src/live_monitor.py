"""
PyQt6 app that replays synthetic PPG signals and runs the trained
CNN-BiLSTM model continuously, flagging anomalies in real time.

Usage:
    python live_monitor.py --checkpoint best_model.pth
"""

from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path
from typing import Tuple

import os
import ctypes
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

_QT_DLL_HANDLES: list[object] = []
_QT_PRELOADS: list[ctypes.WinDLL] = []


def ensure_qt_plugin_path() -> str | None:
    """
    Point Qt to the bundled platform plugins (e.g., the Windows plugin) inside PyQt6.
    Conda installs often omit this path, which leads to the "plugin 'windows' not found" crash.
    """
    spec = importlib.util.find_spec("PyQt6")
    if not spec or not spec.origin:
        return None
    base_dir = Path(spec.origin).resolve().parent / "Qt6"
    plugin_dir = base_dir / "plugins"
    if not plugin_dir.exists():
        return None
    platforms_dir = plugin_dir / "platforms"
    effective_dir = platforms_dir if platforms_dir.exists() else plugin_dir
    bin_dir = base_dir / "bin"
    if bin_dir.exists():
        for candidate in ("Qt6Core.dll", "Qt6Gui.dll", "Qt6Widgets.dll"):
            dll_path = bin_dir / candidate
            if dll_path.exists():
                try:
                    _QT_PRELOADS.append(ctypes.WinDLL(str(dll_path)))
                except OSError:
                    pass
        if hasattr(os, "add_dll_directory"):
            try:
                handle = os.add_dll_directory(str(bin_dir))
                _QT_DLL_HANDLES.append(handle)
            except FileNotFoundError:
                pass
        raw_path = os.environ.get("PATH", "")
        path_entries = [entry for entry in raw_path.split(os.pathsep) if entry] if raw_path else []
        filtered_entries = [entry for entry in path_entries if "miktex" not in entry.lower()]
        if str(bin_dir) not in filtered_entries:
            filtered_entries.insert(0, str(bin_dir))
        else:
            filtered_entries.remove(str(bin_dir))
            filtered_entries.insert(0, str(bin_dir))
        os.environ["PATH"] = os.pathsep.join(filtered_entries)
    current = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")
    if current:
        paths = current.split(os.pathsep)
        if str(effective_dir) not in paths:
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = os.pathsep.join([str(effective_dir), *paths])
    else:
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(effective_dir)
    return str(effective_dir)


QT_PLUGIN_DIR = ensure_qt_plugin_path()

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6 import QtCore, QtGui, QtWidgets

if QT_PLUGIN_DIR:
    QtCore.QCoreApplication.addLibraryPath(QT_PLUGIN_DIR)

from deep_models import CNNBiLSTM, CNNTCN

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "models"
DATA_PATH = ROOT_DIR / "data"
MODEL_1DCBL_DIR = MODEL_DIR / "model_1dcbl"


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    signal = signal.astype(np.float32)
    mean = signal.mean()
    std = signal.std() + 1e-8
    return (signal - mean) / std


def generate_ppg(length: int = 1000, anomaly_prob: float = 0.25, severity: float = 2.5,
                 rng: np.random.Generator | None = None) -> Tuple[np.ndarray, bool]:
    """
    Create a synthetic PPG waveform with optional arrhythmic perturbations.
    """
    rng = rng or np.random.default_rng()
    t = np.linspace(0, 10, length, dtype=np.float32)
    base = np.sin(2 * np.pi * 1.1 * t) + 0.35 * np.sin(2 * np.pi * 2.6 * t + 0.7)
    noise = rng.normal(0, 0.08, length)
    signal = base + noise
    is_arr = rng.random() < anomaly_prob

    if is_arr:
        glitch_start = rng.integers(length // 6, length - length // 6)
        glitch_len = rng.integers(50, 150)
        glitch_end = min(glitch_start + glitch_len, length)

        # inject high-amplitude ectopic beats
        signal[glitch_start:glitch_end] += rng.uniform(-severity, severity, glitch_end - glitch_start)

        # add baseline wander + skipped beats
        wander = 0.3 * np.sin(2 * np.pi * 0.2 * t)
        dropout_indices = rng.choice(length, size=length // 10, replace=False)
        signal[dropout_indices] *= rng.uniform(0.1, 0.4)
        signal += wander
        signal += rng.normal(0, 0.25, length)

    return signal.astype(np.float32), is_arr


def safe_load_checkpoint(path: Path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


class SyntheticStream:
    def __init__(self, length: int, anomaly_prob: float, severity: float):
        self.length = length
        self.anomaly_prob = anomaly_prob
        self.severity = severity
        self.rng = np.random.default_rng()

    def next_signal(self) -> Tuple[np.ndarray, bool, str]:
        signal, label = generate_ppg(self.length, self.anomaly_prob, self.severity, self.rng)
        return signal, label, "synthetic"


class DatasetStream:
    def __init__(self, split: str = "test", shuffle: bool = True):
        base = DATA_PATH / split
        segments = np.load(base / f"{split}_segments.npy")
        labels = np.load(base / f"{split}_labels.npy")
        self.signals = segments.astype(np.float32)
        self.labels = labels.astype(int)
        self.split = split
        self.indices = np.arange(len(labels))
        if shuffle:
            np.random.shuffle(self.indices)
        self.ptr = 0
        self.shuffle = shuffle

    def next_signal(self) -> Tuple[np.ndarray, bool, str]:
        if self.ptr >= len(self.indices):
            if self.shuffle:
                np.random.shuffle(self.indices)
            self.ptr = 0
        idx = self.indices[self.ptr]
        self.ptr += 1
        signal = self.signals[idx]
        label = bool(self.labels[idx])
        meta = f"{self.split}#{idx}"
        return signal, label, meta


class LiveMonitorWindow(QtWidgets.QMainWindow):
    def __init__(self, model: CNNBiLSTM, device: torch.device, interval_ms: int, threshold: float,
                 stream):
        super().__init__()
        self.model = model
        self.device = device
        self.threshold = threshold
        self.stream = stream
        self.setWindowTitle("PPG Arrhythmia Live Monitor")
        self.resize(900, 520)

        central = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(central)

        # Matplotlib canvas for waveform display
        self.figure = Figure(figsize=(8, 3), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.ax = self.figure.add_subplot(111)
        layout.addWidget(self.canvas, stretch=4)

        info_layout = QtWidgets.QHBoxLayout()
        layout.addLayout(info_layout)

        self.status_label = QtWidgets.QLabel("Status: Waiting for signal...")
        self.status_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #555;")
        info_layout.addWidget(self.status_label)

        self.gt_label = QtWidgets.QLabel("Ground Truth: --")
        info_layout.addWidget(self.gt_label)

        self.prob_label = QtWidgets.QLabel("Arrhythmia probability: --")
        info_layout.addWidget(self.prob_label)

        self.meta_label = QtWidgets.QLabel("Source: --")
        info_layout.addWidget(self.meta_label)

        self.log = QtWidgets.QTextEdit()
        self.log.setReadOnly(True)
        self.log.setAcceptRichText(True)
        layout.addWidget(self.log, stretch=2)

        self.setCentralWidget(central)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.step)
        self.timer.start(interval_ms)

        self._last_signal = None

    def append_log(self, message: str, alert: bool):
        timestamp = time.strftime("%H:%M:%S")
        color = "#ff5252" if alert else "#4caf50"
        self.log.append(f"<span style='color:{color}'>[{timestamp}] {message}</span>")

    def step(self):
        signal, ground_truth_arr, meta = self.stream.next_signal()
        normalized = normalize_signal(signal)
        tensor = torch.from_numpy(normalized).float().unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            probs = F.softmax(self.model(tensor), dim=1)
            arr_prob = probs[0, 1].item()

        predicted_arr = arr_prob >= self.threshold
        self.update_plot(signal, predicted_arr)
        self.update_status(ground_truth_arr, predicted_arr, arr_prob, meta)
        if predicted_arr:
            self.append_log(f"Arrhythmia detected! Probability={arr_prob:.2%}", alert=True)
        else:
            self.append_log(f"Normal rhythm ({arr_prob:.2%})", alert=False)

    def update_plot(self, signal: np.ndarray, alert: bool):
        self.ax.clear()
        color = "#ff7043" if alert else "#03a9f4"
        self.ax.plot(signal, color=color, linewidth=2)
        self.ax.set_ylim(signal.min() - 1, signal.max() + 1)
        self.ax.set_xlabel("Sample")
        self.ax.set_ylabel("Amplitude")
        self.ax.grid(True, alpha=0.3)
        self.canvas.draw()

    def update_status(self, ground_truth: bool, prediction: bool, prob: float, meta: str):
        gt_text = "Arrhythmic" if ground_truth else "Healthy"
        self.gt_label.setText(f"Ground Truth: {gt_text}")

        prob_text = f"Arrhythmia probability: {prob:.2%}"
        self.prob_label.setText(prob_text)
        self.meta_label.setText(f"Source: {meta}")

        if prediction:
            self.status_label.setText("Status: ALERT")
            self.status_label.setStyleSheet("font-size:16px; font-weight:bold; color:#ff1744;")
        else:
            self.status_label.setText("Status: Stable")
            self.status_label.setStyleSheet("font-size:16px; font-weight:bold; color:#00c853;")


def load_model(checkpoint: str, device: torch.device, model_class, base_dir: Path | None = None):
    base = base_dir or MODEL_1DCBL_DIR
    path = base / checkpoint
    if not path.exists():
        legacy = MODEL_DIR / checkpoint
        if legacy.exists():
            path = legacy
        else:
            raise FileNotFoundError(f"Checkpoint {path} not found.")
    model = model_class().to(device)
    state = safe_load_checkpoint(path, device)
    if "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="Live PyQt6 monitor for arrhythmia detection model.")
    parser.add_argument("--checkpoint", default="best_model.pth", help="Model checkpoint filename.")
    parser.add_argument("--interval", type=int, default=1500, help="Update interval in milliseconds.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Arrhythmia probability threshold.")
    parser.add_argument("--source", choices=["synthetic", "dataset"], default="synthetic",
                        help="Signal source for visualization.")
    parser.add_argument("--dataset-split", choices=["train", "test"], default="test",
                        help="Dataset split when --source=dataset.")
    parser.add_argument("--anomaly-prob", type=float, default=0.35,
                        help="Probability of anomalies in synthetic mode.")
    parser.add_argument("--severity", type=float, default=3.0, help="Severity of anomalies in synthetic mode.")
    parser.add_argument("--length", type=int, default=1000, help="Signal length for synthetic mode.")
    parser.add_argument("--model", choices=["1dcbl", "tcn"], default="1dcbl",
                        help="Which trained model folder to load from.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    args = parser.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model_configs = {
        "1dcbl": (MODEL_1DCBL_DIR, CNNBiLSTM),
        "tcn": (MODEL_DIR / "model_tcn", CNNTCN),
    }
    selected_dir, model_cls = model_configs[args.model]
    model = load_model(args.checkpoint, device, model_class=model_cls, base_dir=selected_dir)

    if args.source == "dataset":
        stream = DatasetStream(split=args.dataset_split)
    else:
        stream = SyntheticStream(length=args.length, anomaly_prob=args.anomaly_prob, severity=args.severity)

    app = QtWidgets.QApplication([])
    window = LiveMonitorWindow(model, device, args.interval, args.threshold, stream)
    window.show()
    app.exec()


if __name__ == "__main__":
    main()
