"""OpenCV Haar Cascade face detection & preprocessing for real-world photos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .dataset import DEFAULT_IMAGE_SHAPE


@dataclass
class DetectionOutput:
    """Result of preprocessing an input photo for the PCA model."""

    flattened: np.ndarray
    cropped_gray: np.ndarray
    annotated_bgr: np.ndarray
    face_detected: bool
    bbox: Optional[Tuple[int, int, int, int]]  # (x, y, w, h)
    all_bboxes: List[Tuple[int, int, int, int]]


class FaceDetector:
    """Detect, crop, and preprocess faces to match the PCA training format."""

    def __init__(
        self,
        image_shape: Tuple[int, int] = DEFAULT_IMAGE_SHAPE,
        margin: float = 0.12,
        min_size: Tuple[int, int] = (40, 40),
    ) -> None:
        self.image_shape = image_shape  # (height, width)
        self.margin = margin
        self.min_size = min_size

        self.cascade = None
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if cascade_path.is_file():
                clf = cv2.CascadeClassifier(str(cascade_path))
                if not clf.empty():
                    self.cascade = clf
        if self.cascade is None:
            print(
                "[WARNING] OpenCV Haar Cascade face detector is unavailable in this OpenCV build "
                f"(cv2 {getattr(cv2, '__version__', 'unknown')}). Falling back to full-image resize. "
                "Install OpenCV 4.x (`pip install \"opencv-python<5\"`) to enable automatic face cropping."
            )

    @property
    def is_available(self) -> bool:
        """Return True when the Haar Cascade classifier is loaded."""
        return self.cascade is not None

    def detect_faces(self, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Return detected face bounding boxes ``[(x, y, w, h), ...]`` sorted largest first."""
        if self.cascade is None:
            return []
        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=self.min_size,
        )
        if len(faces) == 0:
            return []
        boxes = [tuple(int(v) for v in f) for f in faces]
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes

    def preprocess_array(
        self,
        img_bgr_or_gray: np.ndarray,
        detect: bool = True,
        equalize: bool = False,
        label_text: Optional[str] = None,
        is_unknown: bool = False,
    ) -> DetectionOutput:
        """Convert a loaded image array into a normalized ``(H*W,)`` face vector."""
        if img_bgr_or_gray is None or img_bgr_or_gray.size == 0:
            raise ValueError("Input image is empty or invalid.")

        # Normalize non-uint8 images (e.g. 16-bit PNG/TIFF) safely to 8-bit
        if img_bgr_or_gray.dtype != np.uint8:
            max_val = float(np.max(img_bgr_or_gray))
            if max_val > 255.0:
                img_bgr_or_gray = (img_bgr_or_gray.astype(np.float32) * (255.0 / max_val)).astype(np.uint8)
            else:
                img_bgr_or_gray = np.clip(img_bgr_or_gray, 0, 255).astype(np.uint8)

        if img_bgr_or_gray.ndim == 2:
            gray = img_bgr_or_gray.copy()
            annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        elif img_bgr_or_gray.ndim == 3:
            if img_bgr_or_gray.shape[2] == 4:
                bgr = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGRA2BGR)
            else:
                bgr = img_bgr_or_gray.copy()
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            annotated = bgr
        else:
            raise ValueError(f"Unsupported image dimensions: {img_bgr_or_gray.shape}")

        height, width = self.image_shape
        img_h, img_w = gray.shape

        boxes: List[Tuple[int, int, int, int]] = []
        chosen_box: Optional[Tuple[int, int, int, int]] = None
        face_detected = False

        # Skip detection automatically if caller disabled it or image is already AT&T/ORL size
        if detect and (img_w > width or img_h > height):
            boxes = self.detect_faces(gray)
            if boxes:
                chosen_box = boxes[0]
                face_detected = True

        if chosen_box is not None:
            x, y, w, h = chosen_box
            pad_x = int(w * self.margin)
            pad_y = int(h * self.margin)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(img_w, x + w + pad_x)
            y2 = min(img_h, y + h + pad_y)
            roi = gray[y1:y2, x1:x2]

            color = (60, 76, 231) if is_unknown else (76, 175, 80)  # BGR
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, max(2, img_w // 250))
            if label_text:
                self._draw_label(annotated, label_text, x, y, color)
        else:
            roi = gray
            if label_text:
                color = (60, 76, 231) if is_unknown else (76, 175, 80)
                self._draw_label(annotated, label_text, 6, 28, color)

        if equalize:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
            roi = clahe.apply(roi)

        resized = cv2.resize(roi, (width, height), interpolation=cv2.INTER_AREA)
        return DetectionOutput(
            flattened=resized.astype(np.float64).flatten(),
            cropped_gray=resized,
            annotated_bgr=annotated,
            face_detected=face_detected,
            bbox=chosen_box,
            all_bboxes=boxes,
        )

    def preprocess_path(
        self,
        image_path: str | Path,
        detect: bool = True,
        equalize: bool = False,
    ) -> DetectionOutput:
        """Read an image from disk and preprocess it."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: '{path}'")
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Could not decode image file: '{path}'")
        return self.preprocess_array(img, detect=detect, equalize=equalize)

    def preprocess_bytes(
        self,
        raw_bytes: bytes,
        detect: bool = True,
        equalize: bool = False,
    ) -> DetectionOutput:
        """Decode image bytes in memory (safe for web uploads) and preprocess."""
        if not raw_bytes:
            raise ValueError("Uploaded image data is empty.")
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError("Uploaded file is not a valid image.")
        return self.preprocess_array(img, detect=detect, equalize=equalize)

    @staticmethod
    def _draw_label(
        canvas: np.ndarray,
        text: str,
        x: int,
        y: int,
        color: Tuple[int, int, int],
    ) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.5, min(1.0, canvas.shape[1] / 600.0))
        thickness = max(1, int(round(scale * 2)))
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        top = max(0, y - th - baseline - 8)
        cv2.rectangle(canvas, (x, top), (min(canvas.shape[1], x + tw + 10), top + th + baseline + 8), color, -1)
        cv2.putText(
            canvas,
            text,
            (x + 5, top + th + 3),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
