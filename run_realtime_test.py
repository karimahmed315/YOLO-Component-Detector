"""Real-time webcam object detection using a local YOLO model.

This script captures frames from a webcam, performs YOLO inference, and displays
annotated frames live. Clean structure for portfolio demonstration.

Usage examples:
    python run_realtime_test.py                # default webcam, default model best.pt
    python run_realtime_test.py --model best.pt --device 0
    python run_realtime_test.py --source 1     # use external camera index 1

Press 'q' to quit the stream window.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Union

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run real-time YOLO detection from a webcam/video.")
    parser.add_argument(
        "--source",
        default=0,
        help="Webcam index or path to a video file (default: 0).",
    )
    parser.add_argument(
        "--model",
        "--weights",
        dest="weights",
        default="best.pt",
        help="Path to YOLO weights file (default: best.pt).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Computation device: integer GPU index, 'cpu', or omit for auto.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25).",
    )
    return parser.parse_args()


def load_model(model_path: Union[str, Path]) -> YOLO:
    return YOLO(str(model_path))


def open_source(source: Union[str, int]) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    return cap


def main() -> None:
    args = parse_args()

    # If source is a digit string, treat as webcam index
    source: Union[int, str]
    if isinstance(args.source, str) and args.source.isdigit():
        source = int(args.source)
    else:
        source = args.source

    if isinstance(source, str) and Path(source).is_file() is False and source.isdigit() is False:
        raise FileNotFoundError(f"Video file not found: {source}")

    model = load_model(args.weights)
    cap = open_source(source)

    window_name = "YOLO Real-Time Detection"
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Warning: Empty frame received; terminating stream.")
            break

        results = model(frame, device=args.device, conf=args.conf)
        annotated = results[0].plot()

        cv2.imshow(window_name, annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":  # pragma: no cover
    main()
