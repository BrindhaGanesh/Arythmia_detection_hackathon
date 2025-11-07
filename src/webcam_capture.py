"""
Pure Python webcam capture with WebSocket streaming to CAIRE API.

This replaces the Node.js solution with a fully Python-based approach using:
- cv2 (OpenCV) for webcam capture
- websockets for WebSocket communication
- No external dependencies or native compilation needed

Usage:
    python webcam_capture.py --fps 30 --num-frames 300
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import uuid
from pathlib import Path
from time import perf_counter
from typing import Dict

import cv2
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
        "state": state,  # "stream" or "end"
        "frame_data": frame_b64,
        "timestamp": str(timestamp),
        "advanced": advanced
    }


async def capture_and_stream(fps: int = DEFAULT_FPS, num_frames: int = DEFAULT_NUM_FRAMES,
                             camera_index: int = DEFAULT_CAMERA_INDEX) -> Dict:
    """
    Main function to capture webcam frames and stream to CAIRE API.

    Returns:
        Dict containing accumulated rPPG data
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

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera initialized: {actual_width}x{actual_height} @ {fps} FPS")

    # Generate session ID
    session_id = str(uuid.uuid4())
    print(f"Session ID: {session_id}")

    # Build WebSocket URL
    ws_url = build_ws_url(API_KEY)
    print(f"Connecting to WebSocket...")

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

            # Start listener task
            async def server_listener():
                """Listen for server responses."""
                try:
                    async for message in ws:
                        try:
                            response = json.loads(message)

                            if response.get("state") == "ok":
                                # Intermediate response
                                if response.get("inference") and response["inference"].get("hr"):
                                    hr = response["inference"]["hr"]
                                    rppg_data["heart_rates"].append({
                                        "hr": hr,
                                        "timestamp": perf_counter()
                                    })

                                # Accumulate rPPG data
                                if response.get("advanced") and response["advanced"].get("rppg"):
                                    rppg_data["rppg_signal"].extend(response["advanced"]["rppg"])
                                    if response["advanced"].get("rppg_timestamps"):
                                        rppg_data["rppg_timestamps"].extend(response["advanced"]["rppg_timestamps"])

                                rppg_samples = len(response.get("advanced", {}).get("rppg", []))
                                hr_val = response.get("inference", {}).get("hr", "N/A")
                                print(f"<< OK - HR: {hr_val}, rPPG samples: {rppg_samples}")

                            elif response.get("state") == "finished":
                                # Final response
                                print("\n=== Final Response Received ===")
                                print(f"Final HR: {response.get('inference', {}).get('hr', 'N/A')}")

                                if response.get("advanced") and response["advanced"].get("rppg"):
                                    rppg_data["rppg_signal"].extend(response["advanced"]["rppg"])
                                    if response["advanced"].get("rppg_timestamps"):
                                        rppg_data["rppg_timestamps"].extend(response["advanced"]["rppg_timestamps"])

                                rppg_data["state"] = "finished"
                                rppg_data["metadata"]["end_time"] = perf_counter()
                                rppg_data["metadata"]["duration"] = (
                                    rppg_data["metadata"]["end_time"] - rppg_data["metadata"]["start_time"]
                                )

                                print(f"Total rPPG samples: {len(rppg_data['rppg_signal'])}")
                                print(f"Total timestamps: {len(rppg_data['rppg_timestamps'])}")

                                break

                        except json.JSONDecodeError:
                            print(f"<< Non-JSON message: {message[:100]}")
                        except Exception as e:
                            print(f"Error processing message: {e}")

                except websockets.exceptions.ConnectionClosed:
                    pass

            # Start listener
            listener_task = asyncio.create_task(server_listener())

            # Capture and send frames
            frame_count = 0
            start_time = perf_counter()
            interval = 1.0 / fps

            while frame_count < num_frames:
                # Capture frame
                ret, frame = cap.read()

                if not ret:
                    print(f"Warning: Failed to capture frame {frame_count}")
                    await asyncio.sleep(interval)
                    continue

                # Encode to base64
                frame_b64 = encode_frame_to_base64(frame, JPEG_QUALITY)
                timestamp = perf_counter()

                # Determine state
                state = "end" if frame_count >= num_frames - 1 else "stream"

                # Build and send payload
                payload = build_payload(session_id, state, frame_b64, timestamp, advanced=True)
                await ws.send(json.dumps(payload))

                frame_count += 1
                rppg_data["frames_sent"] = frame_count

                if frame_count % 30 == 0:
                    elapsed = perf_counter() - start_time
                    actual_fps = frame_count / elapsed if elapsed > 0 else 0
                    print(f">> Sent {frame_count}/{num_frames} frames ({actual_fps:.1f} fps)")

                # Pace to target FPS
                next_time = start_time + frame_count * interval
                delay = next_time - perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)

            print(f"\n>> All {num_frames} frames sent. Waiting for final response...")

            # Wait for listener to finish
            try:
                await asyncio.wait_for(listener_task, timeout=30.0)
            except asyncio.TimeoutError:
                print("Warning: Timed out waiting for final response")
                listener_task.cancel()

    finally:
        # Release camera
        cap.release()
        print("Camera released")

    # Save to file
    DATA_DIR.mkdir(exist_ok=True)
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(rppg_data, f, indent=2)

    print(f"\nrPPG data saved to: {OUTPUT_FILE}")

    return rppg_data


async def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Capture webcam and stream to CAIRE API")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Capture FPS")
    parser.add_argument("--num-frames", type=int, default=DEFAULT_NUM_FRAMES, help="Number of frames to capture")
    parser.add_argument("--camera", type=int, default=DEFAULT_CAMERA_INDEX, help="Camera index")
    args = parser.parse_args()

    try:
        result = await capture_and_stream(args.fps, args.num_frames, args.camera)
        print("\n[SUCCESS] Capture completed successfully!")
        print(f"  Frames sent: {result['frames_sent']}")
        print(f"  rPPG samples: {len(result['rppg_signal'])}")
        if result['heart_rates']:
            hrs = [h['hr'] for h in result['heart_rates']]
            print(f"  Avg heart rate: {sum(hrs)/len(hrs):.1f} bpm")
        return 0

    except KeyboardInterrupt:
        print("\n\nCapture interrupted by user")
        return 1

    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    exit(exit_code)
