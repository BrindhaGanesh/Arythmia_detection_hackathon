"""
Console launcher for the arrhythmia notebook toolkit.

Presents a simple numbered menu that can:
1. Run exploratory data analysis
2. Train the classical RandomForest/XGBoost pipeline
3. Train the 1D CNN-BiLSTM deep model
4. Train the CNN+TCN model
5. Benchmark saved models
6. Launch the PyQt6 live dashboard (synthetic/dataset)
7. Launch integrated webcam monitor (captures real webcam via WebSocket API)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"

MENU = {
    "1": ("Analyze dataset", ["analyze_data.py"]),
    "2": ("Train RandomForest + XGBoost", ["train_rf_xgb.py"]),
    "3": ("Train CNN-BiLSTM", ["train_1dcbl.py"]),
    "4": ("Train CNN+TCN", ["train_tcn.py"]),
    "5": ("Benchmark saved models", ["benchmark_models.py"]),
    "6": ("Launch live dashboard", ["live_monitor.py"]),
    "7": ("Launch integrated webcam monitor", ["live_monitor_integrated.py"]),
    "0": ("Exit", None),
}


def run_script(script_name: str, extra_args: list[str] | None = None) -> None:
    # Try SRC_DIR first, then ROOT_DIR
    script_path = SRC_DIR / script_name
    if not script_path.exists():
        script_path = ROOT_DIR / script_name

    if not script_path.exists():
        print(f"⚠️  Script {script_name} not found.")
        return

    cmd = [sys.executable, str(script_path)]
    if extra_args:
        cmd.extend(extra_args)
    print(f"\n➡️  Running: {' '.join(cmd)}\n")
    try:
        subprocess.run(cmd, cwd=str(ROOT_DIR), check=True)
    except subprocess.CalledProcessError as exc:
        print(f"\n❌ Script exited with error code {exc.returncode}")


def main():
    while True:
        print("\n=== PPG Arrhythmia Toolkit ===")
        for key, (label, _) in MENU.items():
            print(f"{key}. {label}")
        choice = input("\nSelect an option: ").strip()

        if choice == "0":
            print("Goodbye!")
            break

        entry = MENU.get(choice)
        if not entry:
            print("Invalid selection, try again.")
            continue

        _, script_info = entry
        if script_info is None:
            continue

        if choice == "6":
            model_choice = input("Model to load (1dcbl/tcn) [1dcbl]: ").strip().lower() or "1dcbl"
            if model_choice not in {"1dcbl", "tcn"}:
                print("Invalid model selection.")
                continue
            stream_choice = input("Use dataset stream? (y/N): ").strip().lower()
            extra = ["--model", model_choice]
            if stream_choice == "y":
                split = input("Dataset split (train/test) [test]: ").strip().lower() or "test"
                extra = ["--source", "dataset", "--dataset-split", split]
                extra.extend(["--model", model_choice])
            run_script(script_info[0], extra)
        elif choice == "7":
            model_choice = input("Model to load (1dcbl/tcn) [1dcbl]: ").strip().lower() or "1dcbl"
            if model_choice not in {"1dcbl", "tcn"}:
                print("Invalid model selection.")
                continue
            fps = input("Capture FPS [30]: ").strip() or "30"
            num_frames = input("Number of frames [300]: ").strip() or "300"
            extra = ["--model", model_choice, "--fps", fps, "--num-frames", num_frames]
            run_script(script_info[0], extra)
        else:
            run_script(script_info[0])


if __name__ == "__main__":
    main()
