"""
Integrated PyQt6 Live Monitor with JavaScript WebSocket Capture

This application:
1. Launches Node.js script to capture webcam frames and stream to CAIRE API
2. Receives rPPG signal data in real-time
3. Processes and cleans the signal
4. Runs arrhythmia classification using trained models
5. Displays results in a modern, real-time dashboard

Usage:
    python live_monitor_integrated.py --model 1dcbl
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Tuple
from queue import Queue

import os
import ctypes
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

_QT_DLL_HANDLES: list[object] = []
_QT_PRELOADS: list[ctypes.WinDLL] = []


def ensure_qt_plugin_path() -> str | None:
    """Point Qt to bundled platform plugins."""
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
from signal_processor import process_rppg_for_model, get_latest_rppg_data

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
SRC_DIR = ROOT_DIR / "src"


def safe_load_checkpoint(path: Path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def load_model(checkpoint: str, device: torch.device, model_class, base_dir: Path | None = None):
    """Load trained model from checkpoint."""
    base = base_dir or (MODEL_DIR / "model_1dcbl")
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


class CaptureThread(threading.Thread):
    """Thread to run Python webcam capture script."""

    def __init__(self, output_queue: Queue, fps: int = 30, num_frames: int = 300):
        super().__init__(daemon=True)
        self.output_queue = output_queue
        self.fps = fps
        self.num_frames = num_frames
        self.process = None
        self.running = True

    def run(self):
        try:
            import sys

            capture_script = SRC_DIR / "webcam_capture_with_preview.py"
            if not capture_script.exists():
                self.output_queue.put({"type": "error", "message": f"webcam_capture_with_preview.py not found at {capture_script}"})
                return

            self.output_queue.put({"type": "status", "message": "Starting webcam capture with live preview..."})

            # Run Python capture script with preview
            self.process = subprocess.Popen(
                [sys.executable, str(capture_script), "--fps", str(self.fps), "--num-frames", str(self.num_frames)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )

            # Stream output
            for line in iter(self.process.stdout.readline, ''):
                if not self.running:
                    break
                line = line.strip()
                if line:
                    self.output_queue.put({"type": "capture_log", "message": line})

            self.process.wait()

            if self.process.returncode == 0:
                self.output_queue.put({"type": "capture_complete", "message": "Capture completed successfully"})
            else:
                self.output_queue.put({"type": "error", "message": f"Capture failed with code {self.process.returncode}"})

        except Exception as e:
            self.output_queue.put({"type": "error", "message": f"Capture error: {str(e)}"})

    def stop(self):
        self.running = False
        if self.process:
            self.process.terminate()


class IntegratedMonitorWindow(QtWidgets.QMainWindow):
    """Modern PyQt6 dashboard for integrated rPPG arrhythmia detection."""

    def __init__(self, model, device: torch.device, threshold: float, fps: int, num_frames: int):
        super().__init__()
        self.model = model
        self.device = device
        self.threshold = threshold
        self.fps = fps
        self.num_frames = num_frames

        self.capture_thread = None
        self.message_queue = Queue()
        self.current_segments = []
        self.current_segment_idx = 0
        self.metadata = {}

        self.setup_ui()
        self.setup_timer()

    def setup_ui(self):
        """Setup modern UI layout."""
        self.setWindowTitle("PPG Arrhythmia Detection - Live Webcam Monitor")
        self.resize(1100, 720)

        # Apply modern styling
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e1e;
            }
            QLabel {
                color: #e0e0e0;
                font-size: 13px;
            }
            QPushButton {
                background-color: #0d7377;
                color: white;
                border: none;
                padding: 10px 20px;
                font-size: 14px;
                font-weight: bold;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #14a085;
            }
            QPushButton:disabled {
                background-color: #555;
                color: #888;
            }
            QTextEdit {
                background-color: #2b2b2b;
                color: #00ff00;
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 11px;
                border: 1px solid #444;
                border-radius: 4px;
            }
            QGroupBox {
                color: #e0e0e0;
                border: 2px solid #444;
                border-radius: 6px;
                margin-top: 12px;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 4px 8px;
                background-color: #323232;
            }
        """)

        central = QtWidgets.QWidget()
        main_layout = QtWidgets.QVBoxLayout(central)
        main_layout.setSpacing(12)
        main_layout.setContentsMargins(16, 16, 16, 16)

        # Header
        header = QtWidgets.QLabel("PPG Arrhythmia Detection System")
        header.setStyleSheet("font-size: 24px; font-weight: bold; color: #00d9ff; padding: 10px;")
        header.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(header)

        # Main content area
        content_layout = QtWidgets.QHBoxLayout()

        # Left panel - Waveform and controls
        left_panel = QtWidgets.QVBoxLayout()

        # Waveform display
        waveform_group = QtWidgets.QGroupBox("Real-time PPG Signal")
        waveform_layout = QtWidgets.QVBoxLayout()
        self.figure = Figure(figsize=(8, 4), facecolor='#2b2b2b')
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.ax = self.figure.add_subplot(111, facecolor='#1e1e1e')
        self.ax.tick_params(colors='#e0e0e0')
        self.ax.spines['bottom'].set_color('#555')
        self.ax.spines['top'].set_color('#555')
        self.ax.spines['left'].set_color('#555')
        self.ax.spines['right'].set_color('#555')
        waveform_layout.addWidget(self.canvas)
        waveform_group.setLayout(waveform_layout)
        left_panel.addWidget(waveform_group, stretch=3)

        # Control buttons
        controls_layout = QtWidgets.QHBoxLayout()
        self.start_btn = QtWidgets.QPushButton("Start Capture")
        self.start_btn.clicked.connect(self.start_capture)
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_capture)
        self.stop_btn.setEnabled(False)
        controls_layout.addWidget(self.start_btn)
        controls_layout.addWidget(self.stop_btn)
        left_panel.addLayout(controls_layout)

        content_layout.addLayout(left_panel, stretch=2)

        # Right panel - Status and logs
        right_panel = QtWidgets.QVBoxLayout()

        # Status display
        status_group = QtWidgets.QGroupBox("Detection Status")
        status_layout = QtWidgets.QVBoxLayout()

        self.status_label = QtWidgets.QLabel("Ready to start")
        self.status_label.setStyleSheet("font-size: 18px; font-weight: bold; color: #4caf50; padding: 10px;")
        self.status_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        status_layout.addWidget(self.status_label)

        self.prob_label = QtWidgets.QLabel("Arrhythmia Probability: --")
        self.prob_label.setStyleSheet("font-size: 16px; padding: 5px;")
        status_layout.addWidget(self.prob_label)

        self.hr_label = QtWidgets.QLabel("Heart Rate: -- bpm")
        self.hr_label.setStyleSheet("font-size: 16px; padding: 5px;")
        status_layout.addWidget(self.hr_label)

        self.segment_label = QtWidgets.QLabel("Segment: 0/0")
        self.segment_label.setStyleSheet("font-size: 14px; padding: 5px;")
        status_layout.addWidget(self.segment_label)

        status_group.setLayout(status_layout)
        right_panel.addWidget(status_group)

        # Log display
        log_group = QtWidgets.QGroupBox("System Log")
        log_layout = QtWidgets.QVBoxLayout()
        self.log_text = QtWidgets.QTextEdit()
        self.log_text.setReadOnly(True)
        log_layout.addWidget(self.log_text)
        log_group.setLayout(log_layout)
        right_panel.addWidget(log_group, stretch=2)

        content_layout.addLayout(right_panel, stretch=1)
        main_layout.addLayout(content_layout)

        self.setCentralWidget(central)

        # Initial plot
        self.ax.text(0.5, 0.5, 'Waiting for signal...',
                    horizontalalignment='center', verticalalignment='center',
                    transform=self.ax.transAxes, color='#888', fontsize=14)
        self.canvas.draw()

    def setup_timer(self):
        """Setup timer for checking messages and updating display."""
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.check_messages)
        self.timer.start(100)  # Check every 100ms

    def append_log(self, message: str, color: str = "#00ff00"):
        """Append message to log with timestamp."""
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.append(f"<span style='color:{color}'>[{timestamp}] {message}</span>")

    def start_capture(self):
        """Start webcam capture and processing."""
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.current_segments = []
        self.current_segment_idx = 0

        self.append_log("Initializing capture system...", "#00d9ff")
        self.status_label.setText("Capturing...")
        self.status_label.setStyleSheet("font-size:18px; font-weight:bold; color:#ff9800;")

        # Start capture thread
        self.capture_thread = CaptureThread(self.message_queue, self.fps, self.num_frames)
        self.capture_thread.start()

    def stop_capture(self):
        """Stop capture."""
        if self.capture_thread:
            self.capture_thread.stop()
        self.stop_btn.setEnabled(False)
        self.append_log("Capture stopped by user", "#ff9800")

    def check_messages(self):
        """Check message queue for updates from capture thread."""
        while not self.message_queue.empty():
            msg = self.message_queue.get()
            msg_type = msg.get("type")
            message = msg.get("message", "")

            if msg_type == "capture_log":
                self.append_log(message, "#aaa")
            elif msg_type == "status":
                self.append_log(message, "#00d9ff")
            elif msg_type == "error":
                self.append_log(f"ERROR: {message}", "#ff5252")
                self.status_label.setText("Error")
                self.status_label.setStyleSheet("font-size:18px; font-weight:bold; color:#ff5252;")
                self.start_btn.setEnabled(True)
                self.stop_btn.setEnabled(False)
            elif msg_type == "capture_complete":
                self.append_log(message, "#4caf50")
                self.process_captured_data()

    def process_captured_data(self):
        """Process captured rPPG data and run classification."""
        self.append_log("Processing rPPG signal...", "#00d9ff")

        try:
            # Find latest data file
            data_file = get_latest_rppg_data(DATA_DIR)
            if data_file is None:
                self.append_log("No rPPG data file found", "#ff5252")
                self.start_btn.setEnabled(True)
                return

            self.append_log(f"Loading data from: {data_file.name}", "#aaa")

            # Process signal
            segments, metadata = process_rppg_for_model(data_file, segment_length=1000)
            self.current_segments = segments
            self.metadata = metadata
            self.current_segment_idx = 0

            self.append_log(f"Processed {len(segments)} segments", "#4caf50")

            # Display KL divergence (domain similarity metric)
            kl_div = metadata.get('kl_divergence', None)
            if kl_div is not None:
                quality = "Excellent" if kl_div < 0.1 else "Good" if kl_div < 0.5 else "Fair" if kl_div < 1.0 else "Poor"
                self.append_log(f"Signal quality (KL div): {kl_div:.4f} ({quality})", "#00d9ff")

            # Display heart rate info
            if metadata.get('heart_rates'):
                hrs = [hr['hr'] for hr in metadata['heart_rates'] if hr['hr'] > 0]
                if hrs:
                    avg_hr = np.mean(hrs)
                    self.hr_label.setText(f"Heart Rate: {avg_hr:.1f} bpm")
                    self.append_log(f"Average HR: {avg_hr:.1f} bpm", "#4caf50")

            # Start classification
            self.classify_segments()

        except Exception as e:
            self.append_log(f"Processing error: {str(e)}", "#ff5252")
            import traceback
            traceback.print_exc()
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)

    def classify_segments(self):
        """Run arrhythmia classification on all segments."""
        if not self.current_segments:
            return

        self.append_log(f"Classifying {len(self.current_segments)} segments...", "#00d9ff")

        predictions = []
        probabilities = []

        for i, segment in enumerate(self.current_segments):
            # Prepare input tensor
            tensor = torch.from_numpy(segment).float().unsqueeze(0).unsqueeze(0).to(self.device)

            # Run inference
            with torch.no_grad():
                probs = F.softmax(self.model(tensor), dim=1)
                arr_prob = probs[0, 1].item()

            predicted = arr_prob >= self.threshold
            predictions.append(predicted)
            probabilities.append(arr_prob)

            # Update display for each segment
            self.update_display(segment, predicted, arr_prob, i + 1, len(self.current_segments))

        # Final summary
        num_arr = sum(predictions)
        avg_prob = np.mean(probabilities)

        self.append_log(f"\\nClassification complete:", "#4caf50")
        self.append_log(f"  Arrhythmic segments: {num_arr}/{len(predictions)}", "#4caf50")
        self.append_log(f"  Average probability: {avg_prob:.2%}", "#4caf50")

        if num_arr > len(predictions) * 0.3:
            self.append_log("\\nWARNING: High arrhythmia burden detected!", "#ff5252")
            self.status_label.setText("ALERT: Arrhythmia Detected")
            self.status_label.setStyleSheet("font-size:18px; font-weight:bold; color:#ff1744;")
        else:
            self.append_log("\\nNormal rhythm detected", "#4caf50")
            self.status_label.setText("Normal Rhythm")
            self.status_label.setStyleSheet("font-size:18px; font-weight:bold; color:#00c853;")

        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def update_display(self, signal: np.ndarray, is_arrhythmic: bool, probability: float,
                      segment_num: int, total_segments: int):
        """Update plot and status displays."""
        # Update plot
        self.ax.clear()
        color = "#ff7043" if is_arrhythmic else "#03a9f4"
        self.ax.plot(signal, color=color, linewidth=1.5, alpha=0.9)
        self.ax.set_ylim(signal.min() - 0.5, signal.max() + 0.5)
        self.ax.set_xlabel("Sample", color='#e0e0e0')
        self.ax.set_ylabel("Normalized Amplitude", color='#e0e0e0')
        self.ax.grid(True, alpha=0.2, color='#555')
        self.ax.set_title(f"Segment {segment_num}/{total_segments}", color='#e0e0e0')
        self.canvas.draw()

        # Update status
        self.prob_label.setText(f"Arrhythmia Probability: {probability:.1%}")
        self.segment_label.setText(f"Segment: {segment_num}/{total_segments}")

        if is_arrhythmic:
            self.append_log(f"Segment {segment_num}: ARRHYTHMIA ({probability:.1%})", "#ff5252")
        else:
            self.append_log(f"Segment {segment_num}: Normal ({probability:.1%})", "#4caf50")

        QtWidgets.QApplication.processEvents()


def main():
    parser = argparse.ArgumentParser(description="Integrated live monitor with webcam capture")
    parser.add_argument("--checkpoint", default="best_model.pth", help="Model checkpoint filename")
    parser.add_argument("--threshold", type=float, default=0.5, help="Arrhythmia probability threshold")
    parser.add_argument("--fps", type=int, default=30, help="Capture FPS")
    parser.add_argument("--num-frames", type=int, default=300, help="Number of frames to capture")
    parser.add_argument("--model", choices=["1dcbl", "tcn"], default="1dcbl", help="Model type")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    args = parser.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    model_configs = {
        "1dcbl": (MODEL_DIR / "model_1dcbl", CNNBiLSTM),
        "tcn": (MODEL_DIR / "model_tcn", CNNTCN),
    }
    selected_dir, model_cls = model_configs[args.model]

    print(f"Loading model from {selected_dir}...")
    model = load_model(args.checkpoint, device, model_class=model_cls, base_dir=selected_dir)
    print(f"Model loaded successfully on {device}")

    app = QtWidgets.QApplication([])
    window = IntegratedMonitorWindow(model, device, args.threshold, args.fps, args.num_frames)
    window.show()
    app.exec()


if __name__ == "__main__":
    main()
