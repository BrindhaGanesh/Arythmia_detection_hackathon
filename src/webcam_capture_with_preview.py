"""
Enhanced webcam capture with live preview, recording indicator, and rPPG waveform display.

This version shows:
- Live webcam feed
- Recording indicator (red dot animation)
- Real-time rPPG waveform as data arrives from API
- Face detection feedback
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import threading
import uuid
from collections import deque
from pathlib import Path
from time import perf_counter
from typing import Dict, Optional

import cv2
import numpy as np
import websockets

# Configuration
BACKEND_WS_BASE = os.getenv("BACKEND_WS_BASE", "ws://3.67.186.245:8003/ws/")
API_KEY = os.getenv("API_KEY", "hsXGRQoQsYPwM63fFdg67Krss_7QeRcWI_TkVR7r7KU")
DEFAULT_FPS = 30
DEFAULT_NUM_FRAMES = 300
DEFAULT_CAMERA_INDEX = 0
JPEG_QUALITY = 75

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUTPUT_FILE = DATA_DIR / "rppg_live_data.json"


class LiveDisplay:
    """Manages live video display with recording indicator and waveform."""

    def __init__(self, window_name="PPG Capture"):
        self.window_name = window_name
        self.recording = False
        self.frame_count = 0
        self.total_frames = 0
        self.rppg_buffer = deque(maxlen=300)  # Last 10 seconds at 30Hz
        self.hr_value = None
        self.recording_blink = False
        self.blink_counter = 0

        # Create window
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1200, 600)

    def add_rppg_sample(self, sample: float):
        """Add new rPPG sample to buffer."""
        self.rppg_buffer.append(sample)

    def update_hr(self, hr: float):
        """Update heart rate display."""
        self.hr_value = hr

    def draw_frame(self, frame: np.ndarray):
        """Draw frame with overlays and waveform."""
        h, w = frame.shape[:2]

        # Create display canvas (frame on left, waveform on right)
        display_width = w + 400  # Extra space for waveform
        canvas = np.zeros((h, display_width, 3), dtype=np.uint8)

        # Place video frame
        canvas[:h, :w] = frame

        # Draw recording indicator (top-left)
        if self.recording:
            self.blink_counter += 1
            if self.blink_counter % 15 < 8:  # Blink animation
                cv2.circle(canvas, (30, 30), 15, (0, 0, 255), -1)
                cv2.putText(canvas, "REC", (55, 40), cv2.FONT_HERSHEY_SIMPLEX,
                           0.7, (0, 0, 255), 2)

        # Draw frame counter
        counter_text = f"Frame: {self.frame_count}/{self.total_frames}"
        cv2.putText(canvas, counter_text, (w - 250, 40), cv2.FONT_HERSHEY_SIMPLEX,
                   0.7, (255, 255, 255), 2)

        # Draw heart rate
        if self.hr_value is not None and self.hr_value > 0:
            hr_text = f"HR: {self.hr_value:.0f} bpm"
            cv2.putText(canvas, hr_text, (w - 250, 80), cv2.FONT_HERSHEY_SIMPLEX,
                       0.8, (0, 255, 0), 2)

        # Draw rPPG waveform on right panel
        if len(self.rppg_buffer) > 1:
            panel_x = w + 10
            panel_w = 380
            panel_h = h - 40
            panel_y = 20

            # Background for waveform
            cv2.rectangle(canvas, (panel_x, panel_y),
                         (panel_x + panel_w, panel_y + panel_h), (40, 40, 40), -1)
            cv2.rectangle(canvas, (panel_x, panel_y),
                         (panel_x + panel_w, panel_y + panel_h), (100, 100, 100), 2)

            # Title
            cv2.putText(canvas, "rPPG Signal", (panel_x + 10, panel_y + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # Plot waveform
            signal = np.array(self.rppg_buffer)
            if len(signal) > 0:
                # Normalize for display
                sig_min, sig_max = signal.min(), signal.max()
                if sig_max > sig_min:
                    normalized = (signal - sig_min) / (sig_max - sig_min)
                else:
                    normalized = signal * 0 + 0.5

                # Scale to panel
                plot_h = panel_h - 60
                plot_y_start = panel_y + 50
                points = []
                for i, val in enumerate(normalized):
                    x = panel_x + 10 + int((i / len(signal)) * (panel_w - 20))
                    y = plot_y_start + int((1 - val) * plot_h)
                    points.append((x, y))

                # Draw waveform line
                for i in range(len(points) - 1):
                    cv2.line(canvas, points[i], points[i+1], (0, 255, 128), 2)

                # Draw sample count
                cv2.putText(canvas, f"Samples: {len(signal)}",
                           (panel_x + 10, panel_y + panel_h - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        else:
            # No data yet
            panel_x = w + 10
            cv2.putText(canvas, "Waiting for rPPG data...", (panel_x + 50, h // 2),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)

        # Show instruction at bottom
        inst_text = "Position your face in frame | Ensure good lighting | Stay still"
        cv2.putText(canvas, inst_text, (20, h - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow(self.window_name, canvas)
        cv2.waitKey(1)

    def start_recording(self, total_frames: int):
        """Start recording mode."""
        self.recording = True
        self.frame_count = 0
        self.total_frames = total_frames
        self.blink_counter = 0

    def stop_recording(self):
        """Stop recording mode."""
        self.recording = False

    def close(self):
        """Close display window."""
        cv2.destroyWindow(self.window_name)


def build_ws_url(api_key: str) -> str:
    """Build WebSocket URL with API key."""
    from urllib.parse import urlencode
    params = {"api_key": api_key}
    return f"{BACKEND_WS_BASE.rstrip('/')}/?{urlencode(params)}"


def encode_frame_to_base64(frame, quality: int = JPEG_QUALITY) -> str:
    """Encode OpenCV frame to base64 JPEG without data URL prefix."""
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, buffer = cv2.imencode('.jpg', frame, encode_param)
    return base64.b64encode(buffer).decode('ascii')


def build_payload(datapt_id: str, state: str, frame_b64: str, timestamp: float, advanced: bool = True) -> Dict:
    """Build payload for WebSocket message."""
    return {
        "datapt_id": datapt_id,
        "state": state,
        "frame_data": frame_b64,
        "timestamp": str(timestamp),
        "advanced": advanced
    }


async def capture_and_stream_with_preview(fps: int = DEFAULT_FPS, num_frames: int = DEFAULT_NUM_FRAMES,
                                         camera_index: int = DEFAULT_CAMERA_INDEX) -> Dict:
    """
    Capture webcam frames with live preview and stream to CAIRE API.
    """
    print(f"Initializing webcam (camera {camera_index})...")

    # Open webcam
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera {camera_index}")

    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, fps)

    # Create live display
    display = LiveDisplay("PPG Arrhythmia Capture")
    display.start_recording(num_frames)

    # Generate session ID
    session_id = str(uuid.uuid4())
    print(f"Session ID: {session_id}")
    print(f"Camera: 640x480 @ {fps} FPS")
    print("\nEnsure your face is visible and well-lit!")
    print("The API needs to detect your face to extract PPG signal.\n")

    # Build WebSocket URL
    ws_url = build_ws_url(API_KEY)

    # Storage for rPPG data
    rppg_data = {
        "session_id": session_id,
        "rppg_signal": [],
        "rppg_timestamps": [],
        "heart_rates": [],
        "frames_sent": 0,
        "state": "streaming",
        "metadata": {
            "fps": fps,
            "num_frames": num_frames,
            "start_time": perf_counter()
        }
    }

    try:
        async with websockets.connect(ws_url, max_size=2**22, compression=None) as ws:
            print("WebSocket connected. Starting capture...\n")

            # Server listener
            async def server_listener():
                try:
                    async for message in ws:
                        try:
                            response = json.loads(message)

                            if response.get("state") == "ok":
                                # Update heart rate
                                if response.get("inference") and response["inference"].get("hr"):
                                    hr = response["inference"]["hr"]
                                    rppg_data["heart_rates"].append({"hr": hr, "timestamp": perf_counter()})
                                    display.update_hr(hr)

                                # Accumulate rPPG and update display
                                if response.get("advanced") and response["advanced"].get("rppg"):
                                    new_samples = response["advanced"]["rppg"]
                                    rppg_data["rppg_signal"].extend(new_samples)

                                    # Add to live display
                                    for sample in new_samples:
                                        display.add_rppg_sample(sample)

                                    if response["advanced"].get("rppg_timestamps"):
                                        rppg_data["rppg_timestamps"].extend(response["advanced"]["rppg_timestamps"])

                                rppg_count = len(response.get("advanced", {}).get("rppg", []))
                                hr_val = response.get("inference", {}).get("hr", "N/A")
                                print(f"<< HR: {hr_val}, +{rppg_count} samples (total: {len(rppg_data['rppg_signal'])})")

                            elif response.get("state") == "finished":
                                print("\n=== Final Response ===")
                                print(f"Final HR: {response.get('inference', {}).get('hr', 'N/A')}")

                                if response.get("advanced") and response["advanced"].get("rppg"):
                                    new_samples = response["advanced"]["rppg"]
                                    rppg_data["rppg_signal"].extend(new_samples)
                                    for sample in new_samples:
                                        display.add_rppg_sample(sample)
                                    if response["advanced"].get("rppg_timestamps"):
                                        rppg_data["rppg_timestamps"].extend(response["advanced"]["rppg_timestamps"])

                                rppg_data["state"] = "finished"
                                rppg_data["metadata"]["end_time"] = perf_counter()
                                rppg_data["metadata"]["duration"] = (
                                    rppg_data["metadata"]["end_time"] - rppg_data["metadata"]["start_time"]
                                )

                                print(f"Total rPPG samples: {len(rppg_data['rppg_signal'])}")
                                break

                        except json.JSONDecodeError:
                            pass
                        except Exception as e:
                            print(f"Error: {e}")

                except websockets.exceptions.ConnectionClosed:
                    pass

            # Start listener
            listener_task = asyncio.create_task(server_listener())

            # Capture loop
            frame_count = 0
            start_time = perf_counter()
            interval = 1.0 / fps

            while frame_count < num_frames:
                ret, frame = cap.read()

                if not ret:
                    print(f"Warning: Failed to capture frame {frame_count}")
                    await asyncio.sleep(interval)
                    continue

                # Update display
                display.frame_count = frame_count + 1
                display.draw_frame(frame)

                # Encode and send
                frame_b64 = encode_frame_to_base64(frame, JPEG_QUALITY)
                timestamp = perf_counter()
                state = "end" if frame_count >= num_frames - 1 else "stream"
                payload = build_payload(session_id, state, frame_b64, timestamp, advanced=True)
                await ws.send(json.dumps(payload))

                frame_count += 1
                rppg_data["frames_sent"] = frame_count

                if frame_count % 60 == 0:
                    elapsed = perf_counter() - start_time
                    actual_fps = frame_count / elapsed if elapsed > 0 else 0
                    print(f">> {frame_count}/{num_frames} frames ({actual_fps:.1f} fps)")

                # Pace to FPS
                next_time = start_time + frame_count * interval
                delay = next_time - perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)

            print(f"\n>> All frames sent. Waiting for final response...")
            display.stop_recording()

            # Wait for listener
            try:
                await asyncio.wait_for(listener_task, timeout=30.0)
            except asyncio.TimeoutError:
                print("Warning: Timeout waiting for final response")
                listener_task.cancel()

    finally:
        cap.release()
        print("\nPress any key in the video window to close...")
        cv2.waitKey(3000)
        display.close()

    # Save data
    DATA_DIR.mkdir(exist_ok=True)
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(rppg_data, f, indent=2)

    print(f"\nData saved to: {OUTPUT_FILE}")
    return rppg_data


async def main():
    import argparse

    parser = argparse.ArgumentParser(description="Capture webcam with live preview")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--num-frames", type=int, default=DEFAULT_NUM_FRAMES)
    parser.add_argument("--camera", type=int, default=DEFAULT_CAMERA_INDEX)
    args = parser.parse_args()

    try:
        result = await capture_and_stream_with_preview(args.fps, args.num_frames, args.camera)
        print("\n[SUCCESS] Capture completed!")
        print(f"  Frames: {result['frames_sent']}")
        print(f"  rPPG samples: {len(result['rppg_signal'])}")
        if result['heart_rates']:
            hrs = [h['hr'] for h in result['heart_rates'] if h['hr'] > 0]
            if hrs:
                print(f"  Avg HR: {sum(hrs)/len(hrs):.1f} bpm")

        if len(result['rppg_signal']) == 0:
            print("\n[WARNING] No rPPG data received!")
            print("  Tips: Ensure face is visible, well-lit, and camera is stable")

        return 0

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        return 1
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    exit(exit_code)
