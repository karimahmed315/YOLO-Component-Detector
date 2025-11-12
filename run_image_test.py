"""Single-image object detection using a local YOLO model.

Loads a YOLO model (default: `best.pt`) and runs inference on a single image
provided via a local file path or URL. Results are displayed in an OpenCV
window. Designed for portfolio use: clean, minimal, and easy to extend.

Usage examples:
    python run_image_test.py --weights best.pt --source path\\to\\image.jpg
    python run_image_test.py --weights best.pt --source https://ultralytics.com/images/bus.jpg
    python run_image_test.py --weights best.pt --source path/to/image.jpg --device 0

Press any key while the window is focused to close it.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Union

import cv2
from ultralytics import YOLO


def load_model(model_path: Union[str, Path], device: Union[int, str, None] = None) -> YOLO:
	"""Load a YOLO model from a local `.pt` file.

	Args:
		model_path: Path to the model weights file (e.g., 'best.pt').
		device: GPU index (int), 'cpu', or None to let Ultralytics decide.

	Returns:
		Instantiated YOLO model ready for inference.
	"""
	return YOLO(str(model_path)) if device is None else YOLO(str(model_path))


def infer_image(model: YOLO, image_source: str, device: Union[int, str, None]) -> cv2.Mat:
	"""Run inference on an image source and return an annotated frame.

	Args:
		model: Loaded YOLO model.
		image_source: Local path or URL to the image.
		device: Device to use for inference.

	Returns:
		Annotated image array (numpy ndarray compatible with OpenCV).
	"""
	results = model(image_source, device=device)
	annotated = results[0].plot()
	return annotated


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Run YOLO inference on a single image.")
	parser.add_argument(
		"--image",
		"--source",
		dest="source",
		required=True,
		help="Path or URL to input image.",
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
	return parser.parse_args()


def main() -> None:
	args = parse_args()

	# Validate local image path if not a URL
	if not (args.source.startswith("http://") or args.source.startswith("https://")):
		img_path = Path(args.source)
		if not img_path.is_file():
			raise FileNotFoundError(f"Input image not found: {img_path}")

	model = load_model(args.weights, device=args.device)
	annotated = infer_image(model, args.source, device=args.device)

	cv2.imshow("Detections", annotated)
	cv2.waitKey(0)
	cv2.destroyAllWindows()


if __name__ == "__main__":  # pragma: no cover
	main()
