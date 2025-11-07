"""
Data Collector for Manual Labeling of Webcam rPPG Segments

This tool allows you to:
1. Capture webcam rPPG segments one at a time
2. Manually label each segment as Normal (0) or Arrhythmia (1)
3. Save labeled data for model evaluation

The labels are YOUR assessment - not automatic predictions!
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QThread, Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

# Paths
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
DATA_DIR = ROOT_DIR / "data"
LABELED_DATA_FILE = DATA_DIR / "labeled_webcam_data.npz"

sys.path.insert(0, str(SRC_DIR))

from signal_processor import process_rppg_for_model


class CaptureWorker(QThread):
    """Background worker to capture webcam rPPG data."""

    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    output = pyqtSignal(str)

    def __init__(self, fps=30, num_frames=300):
        super().__init__()
        self.fps = fps
        self.num_frames = num_frames

    def run(self):
        try:
            # Run webcam capture WITH PREVIEW
            capture_script = SRC_DIR / "webcam_capture_with_preview.py"

            # Clear old data first
            rppg_file = DATA_DIR / "rppg_live_data.json"
            if rppg_file.exists():
                rppg_file.unlink()

            result = subprocess.run(
                [sys.executable, str(capture_script),
                 "--fps", str(self.fps),
                 "--num-frames", str(self.num_frames)],
                capture_output=True,
                text=True,
                timeout=120
            )

            if result.returncode != 0:
                self.error.emit(f"Capture failed: {result.stderr}")
                return

            # Load captured data
            if not rppg_file.exists():
                self.error.emit("No rPPG data file found!")
                return

            with open(rppg_file, 'r') as f:
                data = json.load(f)

            # Validate that we got actual rPPG data
            rppg_signal = data.get('rppg_signal', [])
            if len(rppg_signal) == 0:
                self.error.emit("No rPPG signal captured! Make sure your face was visible during capture.")
                return

            # Check heart rate
            heart_rates = data.get('heart_rates', [])
            if heart_rates and all(h.get('hr', -1) == -1 for h in heart_rates):
                self.error.emit("Face not detected (HR = -1). Position your face clearly in the webcam!")
                return

            self.finished.emit(data)

        except subprocess.TimeoutExpired:
            self.error.emit("Capture timeout - took too long!")
        except Exception as e:
            self.error.emit(f"Error: {str(e)}")


class DataCollectorWindow(QMainWindow):
    """Main window for data collection and manual labeling."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("rPPG Data Collector - Manual Labeling")
        self.setGeometry(100, 100, 1000, 700)

        # Load existing data if available
        self.labeled_segments = []
        self.labeled_labels = []
        self.load_existing_data()

        # Current segment data
        self.current_segments = None
        self.current_segment_idx = 0

        # Setup UI
        self.setup_ui()

    def setup_ui(self):
        """Create the UI layout."""
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setSpacing(15)

        # Title
        title = QLabel("Manual rPPG Labeling Tool")
        title.setFont(QFont("Arial", 18, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        # Instructions
        instructions = QLabel(
            "IMPORTANT: Position your face clearly in the webcam!\n"
            "1. Click 'Capture New Segment' - a preview window will open\n"
            "2. Make sure your face is visible and well-lit (HR should be >0)\n"
            "3. After capture, label the segment as NORMAL or ARRHYTHMIA\n"
            "4. Repeat to build labeled dataset (aim for 10-20 segments)"
        )
        instructions.setStyleSheet("background: #2C3E50; color: white; padding: 10px; border-radius: 5px;")
        layout.addWidget(instructions)

        # Statistics
        self.stats_label = QLabel(self.get_stats_text())
        self.stats_label.setStyleSheet("background: #34495E; color: #ECF0F1; padding: 10px; border-radius: 5px; font-size: 13px;")
        layout.addWidget(self.stats_label)

        # Capture button
        self.capture_btn = QPushButton("Capture New Segment")
        self.capture_btn.setStyleSheet("""
            QPushButton {
                background: #3498DB;
                color: white;
                padding: 12px;
                font-size: 14px;
                font-weight: bold;
                border-radius: 5px;
            }
            QPushButton:hover {
                background: #2980B9;
            }
            QPushButton:disabled {
                background: #7F8C8D;
            }
        """)
        self.capture_btn.clicked.connect(self.start_capture)
        layout.addWidget(self.capture_btn)

        # Segment info
        self.segment_info = QLabel("No segment captured yet")
        self.segment_info.setStyleSheet("background: #34495E; color: #ECF0F1; padding: 8px; border-radius: 5px;")
        layout.addWidget(self.segment_info)

        # Labeling buttons
        label_layout = QHBoxLayout()

        self.normal_btn = QPushButton("NORMAL (No Arrhythmia)")
        self.normal_btn.setStyleSheet("""
            QPushButton {
                background: #27AE60;
                color: white;
                padding: 15px;
                font-size: 15px;
                font-weight: bold;
                border-radius: 5px;
            }
            QPushButton:hover {
                background: #229954;
            }
            QPushButton:disabled {
                background: #7F8C8D;
            }
        """)
        self.normal_btn.clicked.connect(lambda: self.label_segment(0))
        self.normal_btn.setEnabled(False)
        label_layout.addWidget(self.normal_btn)

        self.arrhythmia_btn = QPushButton("ARRHYTHMIA Detected")
        self.arrhythmia_btn.setStyleSheet("""
            QPushButton {
                background: #E74C3C;
                color: white;
                padding: 15px;
                font-size: 15px;
                font-weight: bold;
                border-radius: 5px;
            }
            QPushButton:hover {
                background: #C0392B;
            }
            QPushButton:disabled {
                background: #7F8C8D;
            }
        """)
        self.arrhythmia_btn.clicked.connect(lambda: self.label_segment(1))
        self.arrhythmia_btn.setEnabled(False)
        label_layout.addWidget(self.arrhythmia_btn)

        layout.addLayout(label_layout)

        # Log output
        log_label = QLabel("Activity Log:")
        log_label.setStyleSheet("font-weight: bold; margin-top: 10px;")
        layout.addWidget(log_label)

        self.log_output = QTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setStyleSheet("""
            QTextEdit {
                background: #1E1E1E;
                color: #D4D4D4;
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 11px;
                border: 1px solid #3E3E3E;
                border-radius: 5px;
            }
        """)
        self.log_output.setMaximumHeight(200)
        layout.addWidget(self.log_output)

        # Save button
        self.save_btn = QPushButton("Save All Labeled Data")
        self.save_btn.setStyleSheet("""
            QPushButton {
                background: #8E44AD;
                color: white;
                padding: 10px;
                font-size: 13px;
                font-weight: bold;
                border-radius: 5px;
            }
            QPushButton:hover {
                background: #7D3C98;
            }
        """)
        self.save_btn.clicked.connect(self.save_data)
        layout.addWidget(self.save_btn)

        self.log("Ready to collect labeled data!")
        self.log("Click 'Capture New Segment' to start")

    def get_stats_text(self):
        """Get statistics text."""
        total = len(self.labeled_labels)
        if total == 0:
            return "No labeled segments yet"

        normal = np.sum(np.array(self.labeled_labels) == 0)
        arrhythmia = np.sum(np.array(self.labeled_labels) == 1)

        return (f"Labeled Segments: {total} total | "
                f"{normal} Normal ({normal/total*100:.1f}%) | "
                f"{arrhythmia} Arrhythmia ({arrhythmia/total*100:.1f}%)")

    def log(self, message):
        """Add message to log."""
        self.log_output.append(message)

    def load_existing_data(self):
        """Load existing labeled data if available."""
        if LABELED_DATA_FILE.exists():
            try:
                data = np.load(LABELED_DATA_FILE)
                self.labeled_segments = list(data['segments'])
                self.labeled_labels = list(data['labels'])
                print(f"Loaded {len(self.labeled_labels)} existing labeled segments")
            except Exception as e:
                print(f"Could not load existing data: {e}")

    def start_capture(self):
        """Start capturing webcam rPPG."""
        self.log("\n" + "="*60)
        self.log("Starting webcam capture...")
        self.log("A preview window will open - position your face and stay still!")

        self.capture_btn.setEnabled(False)
        self.capture_btn.setText("Capturing... (10 seconds)")

        # Start capture worker
        self.worker = CaptureWorker(fps=30, num_frames=300)
        self.worker.finished.connect(self.on_capture_finished)
        self.worker.error.connect(self.on_capture_error)
        self.worker.start()

    def on_capture_finished(self, data):
        """Handle capture completion."""
        self.log("Capture complete!")

        # Process rPPG data into segments
        try:
            rppg_file = DATA_DIR / "rppg_live_data.json"
            segments, metadata = process_rppg_for_model(rppg_file, segment_length=1000)

            if len(segments) == 0:
                self.log("ERROR: No valid segments extracted!")
                self.log("Make sure your face was visible during capture")
                self.capture_btn.setEnabled(True)
                self.capture_btn.setText("Capture New Segment")
                return

            self.current_segments = segments
            self.current_segment_idx = 0

            self.log(f"Extracted {len(segments)} segments from rPPG data")
            self.log(f"KL divergence: {metadata.get('kl_divergence', 'N/A')}")
            self.log(f"Quality: {metadata.get('quality_assessment', 'N/A')}")

            # Show first segment
            self.show_segment(0)

            # Enable labeling buttons
            self.normal_btn.setEnabled(True)
            self.arrhythmia_btn.setEnabled(True)

        except Exception as e:
            self.log(f"ERROR processing rPPG: {str(e)}")
            import traceback
            self.log(traceback.format_exc())

        self.capture_btn.setEnabled(True)
        self.capture_btn.setText("Capture New Segment")

    def on_capture_error(self, error_msg):
        """Handle capture error."""
        self.log(f"ERROR: {error_msg}")
        self.capture_btn.setEnabled(True)
        self.capture_btn.setText("Capture New Segment")

    def show_segment(self, idx):
        """Show segment info."""
        if self.current_segments is None or idx >= len(self.current_segments):
            return

        segment = self.current_segments[idx]

        info_text = (f"Segment {idx + 1} of {len(self.current_segments)} | "
                    f"Length: {len(segment)} samples | "
                    f"Mean: {segment.mean():.3f}, Std: {segment.std():.3f}")

        self.segment_info.setText(info_text)
        self.log(f"\n>>> Showing segment {idx + 1}/{len(self.current_segments)}")
        self.log("Review the waveform in the capture window and label it!")

    def label_segment(self, label):
        """Label current segment."""
        if self.current_segments is None or self.current_segment_idx >= len(self.current_segments):
            return

        segment = self.current_segments[self.current_segment_idx]
        label_text = "NORMAL" if label == 0 else "ARRHYTHMIA"

        # Add to labeled data
        self.labeled_segments.append(segment)
        self.labeled_labels.append(label)

        self.log(f"Labeled segment {self.current_segment_idx + 1} as: {label_text}")

        # Update stats
        self.stats_label.setText(self.get_stats_text())

        # Move to next segment or finish
        self.current_segment_idx += 1

        if self.current_segment_idx < len(self.current_segments):
            self.show_segment(self.current_segment_idx)
        else:
            self.log(f"\nAll {len(self.current_segments)} segments from this capture are labeled!")
            self.log("You can capture more or save the data")
            self.normal_btn.setEnabled(False)
            self.arrhythmia_btn.setEnabled(False)
            self.current_segments = None
            self.current_segment_idx = 0

    def save_data(self):
        """Save all labeled data."""
        if len(self.labeled_labels) == 0:
            self.log("No data to save!")
            return

        try:
            DATA_DIR.mkdir(exist_ok=True)

            np.savez(
                LABELED_DATA_FILE,
                segments=np.array(self.labeled_segments),
                labels=np.array(self.labeled_labels)
            )

            self.log("\n" + "="*60)
            self.log(f"SAVED: {len(self.labeled_labels)} labeled segments")
            self.log(f"File: {LABELED_DATA_FILE}")
            self.log("="*60)

            # Show stats
            normal = np.sum(np.array(self.labeled_labels) == 0)
            arrhythmia = np.sum(np.array(self.labeled_labels) == 1)
            self.log(f"Normal: {normal}, Arrhythmia: {arrhythmia}")
            self.log("\nYou can now run evaluate_webcam_model.py to test the model!")

        except Exception as e:
            self.log(f"ERROR saving: {str(e)}")


def main():
    app = QApplication(sys.argv)

    # Modern dark theme
    app.setStyle("Fusion")

    window = DataCollectorWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
