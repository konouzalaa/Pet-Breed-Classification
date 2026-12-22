"""
Live pet segmentation and breed classification.

Place next to your single-image inference script and run from the project root:

    python -m src.<your_folder>.video_app                      # webcam 0
    python -m src.<your_folder>.video_app --source clip.mp4    # video file
    python -m src.<your_folder>.video_app --save out.mp4       # record output

Press q or Esc to quit.
"""

import argparse
import json
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms import InterpolationMode

from src.instance_segmentation.model import build_model
from src.models.classifiers import build_convnext_tiny


ROOT_DIR = Path(__file__).resolve().parents[2]
SEGMENTATION_CHECKPOINT = ROOT_DIR / "results/instance_segmentation/maskrcnn_best_pet_only.pth"
CLASSIFICATION_CHECKPOINT = ROOT_DIR / "results/classification/convnext_tiny_tuned_best.pth"
CONFIG_PATH = ROOT_DIR / "results/classification/convnext_tuning/best_config.json"
TRAIN_SPLIT = ROOT_DIR / "data/splits/train.txt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEGMENTATION_SIZE = 256
NUM_CLASSES = 37
SEGMENTATION_THRESHOLD = 0.5
WINDOW_NAME = "Pet breed - live"

classifier_transform = T.Compose([
    T.Resize((224, 224), interpolation=InterpolationMode.BILINEAR),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_class_names():
    data = pd.read_csv(TRAIN_SPLIT, sep=r"\s+", header=None)
    class_names = {}

    for _, row in data.iterrows():
        label = int(row.iloc[1]) - 1
        breed = row.iloc[0].rsplit("_", 1)[0]

        if class_names.setdefault(label, breed) != breed:
            raise ValueError(f"Inconsistent breed mapping for class {label}")

    if len(class_names) != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} classes, found {len(class_names)}.")

    return [class_names[i] for i in range(NUM_CLASSES)]


def load_models():
    with open(CONFIG_PATH, "r") as f:
        print("Using best ConvNeXt configuration:")
        print(json.dumps(json.load(f), indent=4))

    segmenter = build_model(pretrained=False)
    checkpoint = torch.load(
        SEGMENTATION_CHECKPOINT, map_location=DEVICE, weights_only=False
    )
    segmenter.load_state_dict(checkpoint["model_state_dict"])
    segmenter.to(DEVICE).eval()

    classifier = build_convnext_tiny(num_classes=NUM_CLASSES, pretrained=False)
    classifier.load_state_dict(
        torch.load(CLASSIFICATION_CHECKPOINT, map_location=DEVICE, weights_only=True)
    )
    classifier.to(DEVICE).eval()

    return segmenter, classifier


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (
        (a[2] - a[0]) * (a[3] - a[1])
        + (b[2] - b[0]) * (b[3] - b[1])
        - inter
    )
    return inter / union if union > 0 else 0.0


class PetPipeline:
    """Segmentation + classification with temporal smoothing."""

    def __init__(self, segmenter, classifier, class_names, smooth=8):
        self.segmenter = segmenter
        self.classifier = classifier
        self.class_names = class_names
        self.history = deque(maxlen=smooth)
        self.last_box = None

    def reset(self):
        self.history.clear()
        self.last_box = None

    @torch.inference_mode()
    def segment(self, image):
        width, height = image.size
        resized = image.resize(
            (SEGMENTATION_SIZE, SEGMENTATION_SIZE), Image.Resampling.BILINEAR
        )
        prediction = self.segmenter([T.ToTensor()(resized).to(DEVICE)])[0]

        scores = prediction["scores"]
        valid = torch.where(
            (scores >= SEGMENTATION_THRESHOLD) & (prediction["labels"] == 1)
        )[0]

        if len(valid) == 0:
            return None

        best = valid[torch.argmax(scores[valid])]

        box = prediction["boxes"][best].cpu().numpy()
        box[[0, 2]] *= width / SEGMENTATION_SIZE
        box[[1, 3]] *= height / SEGMENTATION_SIZE
        box = np.round(box).astype(int)
        box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, height)

        if box[2] <= box[0] or box[3] <= box[1]:
            return None

        small_mask = (prediction["masks"][best, 0].cpu().numpy() >= 0.5)
        mask_image = Image.fromarray(small_mask.astype(np.uint8) * 255)
        mask = np.array(
            mask_image.resize((width, height), Image.Resampling.NEAREST)
        ) > 127

        return box, mask, scores[best].item()

    @torch.inference_mode()
    def __call__(self, frame_bgr):
        image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        segmentation = self.segment(image)

        if segmentation is None:
            self.reset()
            return None

        box, mask, score = segmentation
        x1, y1, x2, y2 = box

        # A large jump probably means a different animal or a scene cut.
        if self.last_box is not None and box_iou(box, self.last_box) < 0.3:
            self.history.clear()
        self.last_box = box

        # White background outside the mask, as in the image pipeline.
        crop = np.array(image.crop((x1, y1, x2, y2)))
        crop[~mask[y1:y2, x1:x2]] = 255

        tensor = classifier_transform(Image.fromarray(crop))
        logits = self.classifier(tensor.unsqueeze(0).to(DEVICE))
        self.history.append(torch.softmax(logits, dim=1)[0].cpu())

        probabilities = torch.stack(tuple(self.history)).mean(dim=0)
        confidence, index = torch.max(probabilities, dim=0)

        return {
            "box": box,
            "mask": mask,
            "breed": self.class_names[index.item()],
            "confidence": confidence.item(),
            "seg_score": score,
        }


class AsyncPredictor:
    """Run inference in the background, always on the newest frame."""

    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.frame = None
        self.result = None
        self.error = None
        self.fps = 0.0
        self.running = True
        self.condition = threading.Condition()
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def submit(self, frame):
        with self.condition:
            self.frame = frame.copy()
            self.condition.notify()

    def latest(self):
        with self.condition:
            if self.error is not None:
                raise RuntimeError("Inference failed") from self.error
            return self.result, self.fps

    def stop(self):
        with self.condition:
            self.running = False
            self.condition.notify()
        self.thread.join()

    def _work(self):
        while True:
            with self.condition:
                while self.running and self.frame is None:
                    self.condition.wait()
                if not self.running:
                    return
                frame, self.frame = self.frame, None

            try:
                start = time.perf_counter()
                result = self.pipeline(frame)
                elapsed = time.perf_counter() - start
            except Exception as error:
                with self.condition:
                    self.error = error
                return

            with self.condition:
                self.result = result
                self.fps = 1.0 / elapsed


def draw_overlay(frame, result):
    """Draw the mask and box (text is added separately, after resizing)."""
    output = frame.copy()

    if result is not None:
        mask = result["mask"]
        green = np.array([0, 255, 0])
        output[mask] = (0.7 * output[mask] + 0.3 * green).astype(np.uint8)

        x1, y1, x2, y2 = (int(v) for v in result["box"])
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)

    return output


def draw_labels(image, result, fps, min_confidence, scale=1.0):
    """Write fixed-size text; scale only moves the label to follow the box."""
    output = image.copy()

    if result is None:
        label = "No pet detected"
        position = (10, 60)
    else:
        name = result["breed"]
        if result["confidence"] < min_confidence:
            name = "Uncertain"
        label = f"{name} ({result['confidence']:.1%})"

        x1, y1 = (int(v * scale) for v in result["box"][:2])
        position = (x1, max(y1 - 10, 60))

    for text, origin in ((label, position), (f"Model FPS: {fps:.1f}", (10, 25))):
        # Keep long labels from running off the right edge.
        text_width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
        x = max(0, min(origin[0], output.shape[1] - text_width - 5))

        for color, thickness in (((0, 0, 0), 4), ((255, 255, 255), 2)):
            cv2.putText(
                output, text, (x, origin[1]), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, thickness, cv2.LINE_AA
            )

    return output


def fit_to_screen(frame, max_width, max_height):
    """Shrink (never enlarge) a frame, keeping its aspect ratio."""
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)

    if scale == 1.0:
        return frame

    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser(description="Live pet breed recognition.")
    parser.add_argument("--source", default="0",
                        help="Camera index, video path or stream URL.")
    parser.add_argument("--save", type=Path, help="Save annotated video (.mp4).")
    parser.add_argument("--smooth", type=int, default=8,
                        help="Predictions to average (1 disables).")
    parser.add_argument("--min-confidence", type=float, default=0.4,
                        help="Below this, show 'Uncertain'.")
    parser.add_argument("--max-width", type=int, default=1280,
                        help="Largest preview width in pixels.")
    parser.add_argument("--max-height", type=int, default=720,
                        help="Largest preview height in pixels.")
    args = parser.parse_args()

    if args.smooth < 1:
        parser.error("--smooth must be at least 1")

    source = int(args.source) if args.source.isdigit() else args.source
    is_live = isinstance(source, int) or "://" in source

    segmenter, classifier = load_models()
    pipeline = PetPipeline(segmenter, classifier, load_class_names(), args.smooth)

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        parser.error(f"Could not open video source: {args.source}")

    # Live sources: background thread. Files: process every frame.
    predictor = AsyncPredictor(pipeline) if is_live else None
    writer = None

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if predictor:
                predictor.submit(frame)
                result, fps = predictor.latest()
            else:
                start = time.perf_counter()
                result = pipeline(frame)
                fps = 1.0 / (time.perf_counter() - start)

            overlay = draw_overlay(frame, result)

            if args.save:
                output = draw_labels(overlay, result, fps, args.min_confidence)
                if writer is None:
                    height, width = output.shape[:2]
                    writer = cv2.VideoWriter(
                        str(args.save),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        capture.get(cv2.CAP_PROP_FPS) or 30.0,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not write to {args.save}")
                writer.write(output)

            preview = fit_to_screen(overlay, args.max_width, args.max_height)
            scale = preview.shape[1] / overlay.shape[1]
            cv2.imshow(
                WINDOW_NAME,
                draw_labels(preview, result, fps, args.min_confidence, scale),
            )
            key = cv2.waitKey(1) & 0xFF
            closed = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
            if key in (ord("q"), 27) or closed:
                break
    finally:
        if predictor:
            predictor.stop()
        capture.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()