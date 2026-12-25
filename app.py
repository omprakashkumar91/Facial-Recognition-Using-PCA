"""Flask web application for PCA (Eigenfaces) facial recognition & enrollment."""

from __future__ import annotations

import base64
import json
import os
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from src.face_detector import FaceDetector
from src.pca_model import PCAFaceRecognizer

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = Path(os.environ.get("PCA_ARTIFACTS_DIR", BASE_DIR / "artifacts"))
MODEL_PATH = Path(os.environ.get("PCA_MODEL_PATH", ARTIFACTS_DIR / "pca_face_model.npz"))
METRICS_PATH = ARTIFACTS_DIR / "metrics_summary.json"

ALLOWED_PLOTS = {
    "mean_and_eigenfaces.png": "Mean Face & Top Eigenfaces",
    "explained_variance.png": "Explained Variance (Scree & Cumulative)",
    "reconstruction.png": "Face Reconstruction Across k",
    "accuracy_vs_k.png": "Accuracy vs. Eigenfaces (k)",
    "confusion_matrix.png": "Test Set Confusion Matrix",
    "predictions_grid.png": "Sample Test Predictions",
    "threshold_analysis.png": "Unknown Threshold (FAR vs. FRR)",
}

LABEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,39}$")


def create_app(
    model_path: Optional[Path] = None,
    artifacts_dir: Optional[Path] = None,
) -> Flask:
    """Application factory so tests can inject temporary model paths cleanly."""
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB upload limit (handles phone photos & batch enroll)

    @app.errorhandler(RequestEntityTooLarge)
    def handle_too_large(_exc):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Image upload is too large (max 32 MB). Please choose a smaller image."}), 413
        return "Uploaded file is too large (max 32 MB).", 413

    @app.errorhandler(HTTPException)
    def handle_http_exception(exc: HTTPException):
        if request.path.startswith("/api/"):
            return jsonify({"error": exc.description or exc.name}), exc.code or 500
        return exc

    @app.errorhandler(Exception)
    def handle_unexpected_exception(exc: Exception):
        if request.path.startswith("/api/"):
            app.logger.exception("Unhandled API error on %s", request.path)
            return jsonify({"error": f"Server error: {exc}"}), 500
        raise exc

    active_artifacts = Path(artifacts_dir) if artifacts_dir is not None else ARTIFACTS_DIR
    active_model_path = Path(model_path) if model_path is not None else (
        active_artifacts / "pca_face_model.npz" if artifacts_dir is not None else MODEL_PATH
    )
    active_metrics_path = active_artifacts / "metrics_summary.json"
    allow_enroll = os.environ.get("ALLOW_PUBLIC_ENROLL", "true").strip().lower() not in ("0", "false", "no")

    state_lock = threading.Lock()
    state: Dict[str, object] = {
        "model": None,
        "detector": None,
        "mtime": None,
    }

    def get_model_and_detector() -> tuple[Optional[PCAFaceRecognizer], Optional[FaceDetector]]:
        with state_lock:
            if not active_model_path.is_file():
                state["model"] = None
                state["detector"] = None
                state["mtime"] = None
                return None, None
            current_mtime = active_model_path.stat().st_mtime
            if state["model"] is None or state["mtime"] != current_mtime:
                loaded = PCAFaceRecognizer.load(active_model_path)
                state["model"] = loaded
                state["detector"] = FaceDetector(image_shape=loaded.image_shape)
                state["mtime"] = current_mtime
            return state["model"], state["detector"]  # type: ignore[return-value]

    def downscale_preview(img: np.ndarray, max_dim: int = 960) -> np.ndarray:
        h, w = img.shape[:2]
        largest = max(h, w)
        if largest <= max_dim:
            return img
        scale = max_dim / float(largest)
        return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    def encode_png_data_url(img: np.ndarray) -> str:
        arr = img
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".png", arr)
        if not ok:
            raise ValueError("Failed to encode image preview.")
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    def resize_for_preview(gray: np.ndarray, scale: int = 2) -> np.ndarray:
        h, w = gray.shape[:2]
        return cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

    def read_metrics_summary() -> Optional[Dict[str, object]]:
        if not active_metrics_path.is_file():
            return None
        try:
            return json.loads(active_metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/healthz")
    def healthz():
        return jsonify({"status": "ok"})

    @app.get("/api/status")
    def api_status():
        model, _ = get_model_and_detector()
        if model is None:
            return jsonify(
                {
                    "ready": False,
                    "message": (
                        "No trained model found. Run `python train.py --download` (real AT&T/ORL dataset) "
                        "or `python train.py --demo` (offline synthetic demo), then refresh this page."
                    ),
                }
            )

        summary = read_metrics_summary()
        subjects = model.subject_names()
        cum_var = (
            float(model.cumulative_variance_ratio()[model.n_components - 1] * 100.0)
            if model.explained_variance_ratio_ is not None
            else None
        )
        plots = [
            {"filename": name, "title": title, "url": f"/artifacts/{name}"}
            for name, title in ALLOWED_PLOTS.items()
            if (active_artifacts / name).is_file()
        ]
        return jsonify(
            {
                "ready": True,
                "n_components": model.n_components,
                "metric": model.metric,
                "k_neighbors": model.k_neighbors,
                "image_shape": list(model.image_shape),
                "distance_threshold": round(model.distance_threshold, 4)
                if model.distance_threshold is not None
                else None,
                "n_samples": int(len(model.train_labels_)) if model.train_labels_ is not None else 0,
                "n_subjects": len(subjects),
                "subjects": subjects,
                "explained_variance_pct": round(cum_var, 2) if cum_var is not None else None,
                "dataset_type": model.metadata_.get("dataset_type", "unknown"),
                "fit_scope": model.metadata_.get("fit_scope", "unknown"),
                "allow_enroll": allow_enroll,
                "summary": summary,
                "plots": plots,
            }
        )

    @app.get("/api/insights")
    def api_insights():
        model, _ = get_model_and_detector()
        if model is None:
            return jsonify({"error": "Model not trained yet."}), 503

        assert model.mean_face_ is not None and model.components_ is not None
        h, w = model.image_shape

        def normalize_u8(vec: np.ndarray) -> np.ndarray:
            lo, hi = float(np.min(vec)), float(np.max(vec))
            if hi - lo < 1e-9:
                return np.zeros((h, w), dtype=np.uint8)
            norm = (vec - lo) / (hi - lo) * 255.0
            return np.clip(norm, 0, 255).astype(np.uint8).reshape(h, w)

        mean_url = encode_png_data_url(resize_for_preview(np.clip(model.mean_face_, 0, 255).astype(np.uint8).reshape(h, w), 2))
        eigenfaces = []
        limit = min(12, model.components_.shape[1])
        for i in range(limit):
            ratio_pct = (
                float(model.explained_variance_ratio_[i] * 100.0)
                if model.explained_variance_ratio_ is not None and i < len(model.explained_variance_ratio_)
                else 0.0
            )
            eigenfaces.append(
                {
                    "index": i + 1,
                    "variance_pct": round(ratio_pct, 2),
                    "image": encode_png_data_url(resize_for_preview(normalize_u8(model.components_[:, i]), 2)),
                }
            )

        gallery = []
        for name in model.subject_names():
            thumb = model.thumbnails_.get(name)
            count = int(np.sum(model.train_labels_ == name)) if model.train_labels_ is not None else 0
            gallery.append(
                {
                    "label": name,
                    "samples": count,
                    "image": encode_png_data_url(resize_for_preview(thumb, 1)) if thumb is not None else None,
                }
            )

        return jsonify({"mean_face": mean_url, "eigenfaces": eigenfaces, "subjects": gallery})

    @app.post("/api/predict")
    def api_predict():
        model, detector = get_model_and_detector()
        if model is None or detector is None:
            return jsonify({"error": "Model not trained yet. Run train.py first."}), 503

        file_obj = request.files.get("image")
        if file_obj is None or file_obj.filename == "":
            return jsonify({"error": "Please upload or capture an image."}), 400

        detect = request.form.get("detect", "true").lower() == "true"
        equalize = request.form.get("equalize", "false").lower() == "true"
        threshold_raw = request.form.get("threshold", "").strip()
        threshold_override: Optional[float] = None
        if threshold_raw:
            try:
                threshold_override = float(threshold_raw)
                if threshold_override <= 0:
                    return jsonify({"error": "Threshold must be a positive number."}), 400
            except ValueError:
                return jsonify({"error": "Threshold must be a valid number."}), 400

        raw_bytes = file_obj.read()
        try:
            prep = detector.preprocess_bytes(raw_bytes, detect=detect, equalize=equalize)
            res = model.predict_one(prep.flattened, top_k_subjects=3, threshold_override=threshold_override)

            # Annotated version for display
            tag = f"{res.label} ({res.confidence:.0f}%)"
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img_orig = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
            if img_orig is None:
                raise ValueError("Could not re-decode uploaded image for preview.")
            annotated = detector.preprocess_array(
                img_orig, detect=detect, equalize=equalize, label_text=tag, is_unknown=res.is_unknown
            ).annotated_bgr
            annotated = downscale_preview(annotated, max_dim=960)

            # PCA reconstruction preview
            recon = np.clip(model.reconstruct(prep.flattened), 0, 255).astype(np.uint8).reshape(model.image_shape)
        except Exception as exc:
            return jsonify({"error": f"Could not process image: {exc}"}), 400

        ref_thumb = model.thumbnails_.get(res.raw_match)
        ref_url = encode_png_data_url(resize_for_preview(ref_thumb, 2)) if ref_thumb is not None else None

        return jsonify(
            {
                "label": res.label,
                "raw_match": res.raw_match,
                "is_unknown": res.is_unknown,
                "reason": res.reason,
                "distance": round(res.distance, 4),
                "confidence": round(res.confidence, 2),
                "reconstruction_error": round(res.reconstruction_error, 2),
                "metric": res.metric,
                "threshold": round(res.threshold, 4) if res.threshold is not None else None,
                "face_detected": prep.face_detected,
                "top_matches": res.top_matches,
                "annotated_image": encode_png_data_url(annotated),
                "preprocessed_image": encode_png_data_url(resize_for_preview(prep.cropped_gray, 2)),
                "reconstructed_image": encode_png_data_url(resize_for_preview(recon, 2)),
                "reference_image": ref_url,
            }
        )

    @app.post("/api/enroll")
    def api_enroll():
        if not allow_enroll:
            return (
                jsonify(
                    {
                        "error": (
                            "Public enrollment is disabled on this demo for privacy. "
                            "Clone and run the app locally to enroll your own face."
                        )
                    }
                ),
                403,
            )

        model, detector = get_model_and_detector()
        if model is None or detector is None:
            return jsonify({"error": "Model not trained yet. Run train.py first."}), 503

        label = request.form.get("label", "").strip()
        if not LABEL_PATTERN.match(label):
            return (
                jsonify(
                    {
                        "error": (
                            "Invalid label. Use 1-40 characters (letters, numbers, spaces, '_', '-', '.'), "
                            "starting with a letter or number."
                        )
                    }
                ),
                400,
            )
        if label.lower() == "unknown":
            return jsonify({"error": "'Unknown' is a reserved label."}), 400

        files = request.files.getlist("images")
        if not files:
            return jsonify({"error": "Upload or capture at least one image to enroll."}), 400

        detect = request.form.get("detect", "true").lower() == "true"
        equalize = request.form.get("equalize", "false").lower() == "true"

        vectors: List[np.ndarray] = []
        detected_count = 0
        for f in files:
            raw = f.read()
            if not raw:
                continue
            try:
                prep = detector.preprocess_bytes(raw, detect=detect, equalize=equalize)
            except Exception as exc:
                return jsonify({"error": f"Invalid image '{f.filename}': {exc}"}), 400
            vectors.append(prep.flattened)
            if prep.face_detected:
                detected_count += 1

        if not vectors:
            return jsonify({"error": "No valid images received."}), 400

        with state_lock:
            added = model.enroll(np.stack(vectors, axis=0), label)
            model.save(active_model_path)
            state["mtime"] = active_model_path.stat().st_mtime
            total_subjects = len(model.subject_names())
            total_samples = int(len(model.train_labels_)) if model.train_labels_ is not None else 0

        return jsonify(
            {
                "ok": True,
                "label": label,
                "added_images": added,
                "faces_detected": detected_count,
                "total_subjects": total_subjects,
                "total_samples": total_samples,
                "note": "Enrolled into the existing eigenface basis. Retrain periodically for best accuracy.",
            }
        )

    @app.get("/artifacts/<filename>")
    def serve_artifact(filename: str):
        if filename not in ALLOWED_PLOTS:
            return jsonify({"error": "File not allowed."}), 404
        return send_from_directory(active_artifacts, filename)

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print(f"Starting PCA Eigenfaces Web App at http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
