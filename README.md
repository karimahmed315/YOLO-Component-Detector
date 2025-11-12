# YOLOv5 Electronic Component Detector

This project is a custom-trained YOLOv5 object detection model designed to identify and locate common electronic components (Resistors, Capacitors, LEDs, and Transistors) from an image or a real-time video feed.

The final model achieved >90% mean Average Precision (mAP) across all classes after training on a custom dataset.

## Technical Stack

- Model: YOLOv5
- Framework: PyTorch
- Core Libraries: OpenCV, NumPy, Pandas
- Tools: Roboflow (for annotation), Google Colab (for GPU training)

## Project Overview

The goal was to train a computer vision model to assist in electronic engineering by automatically identifying components.

- Data Collection: Acquired and manually annotated a custom dataset of resistors, transistors, capacitors, and LEDs.
- Training: Trained a YOLOv5s model on this dataset, fine-tuning the hyperparameters to achieve high accuracy.
- Inference: Wrote Python scripts (`run_image_test.py`, `run_realtime_test.py`) using OpenCV to run the trained model (`best.pt`) on new images or a live webcam feed.

## Results

The model performs with high accuracy, capable of distinguishing between multiple component types in a single frame. Results folder displays Precision-Recall Curve, Confusion Matrix and Validation Example images.

## How to Run

Ensure you have a Python environment with torch, opencv-python, and numpy installed. You can also install dependencies with:

```cmd
pip install -r requirements.txt
```

To run on a static image:

```cmd
python run_image_test.py --weights best.pt --source path\to\your\image.jpg
```

To run on a live webcam (device 0):

```cmd
python run_realtime_test.py --weights best.pt --source 0
```

Notes:
- Press any key to close the image window and 'q' to quit the real-time window.
- Ensure `best.pt` is present in the repository root or provide a custom path via `--weights`.
