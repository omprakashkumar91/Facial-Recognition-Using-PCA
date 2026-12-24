"""Core package for Facial Recognition using PCA (Eigenfaces) from scratch."""

from .dataset import (
    download_orl_dataset,
    generate_synthetic_faces,
    load_face_dataset,
    resolve_dataset,
    stratified_kfold_indices,
    stratified_train_test_split,
)
from .face_detector import FaceDetector
from .pca_model import PCAFaceRecognizer, PredictionResult

__all__ = [
    "FaceDetector",
    "PCAFaceRecognizer",
    "PredictionResult",
    "download_orl_dataset",
    "generate_synthetic_faces",
    "load_face_dataset",
    "resolve_dataset",
    "stratified_kfold_indices",
    "stratified_train_test_split",
]
