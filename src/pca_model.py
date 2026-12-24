"""From-scratch PCA (Eigenfaces) facial recognition model using only NumPy."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .dataset import DEFAULT_IMAGE_SHAPE


@dataclass
class PredictionResult:
    """Detailed prediction output for a single query face."""

    label: str
    raw_match: str
    is_unknown: bool
    reason: str
    distance: float
    confidence: float
    reconstruction_error: float
    metric: str
    threshold: Optional[float]
    top_matches: List[Dict[str, object]] = field(default_factory=list)


class PCAFaceRecognizer:
    """Eigenfaces face recognizer implementing Turk & Pentland (1991) PCA from scratch.

    Key numerical improvements over naive ``np.linalg.eig`` implementations:
    - Uses ``np.linalg.eigh`` on the symmetric snapshot matrix ``L = A @ A.T``,
      guaranteeing real eigenvalues and orthogonal eigenvectors.
    - Guards against zero/near-zero eigenvalues before normalizing eigenfaces.
    - Uses ``float64`` internally to prevent ``uint8`` overflow/underflow.
    - Supports both Euclidean (L2) and Cosine distance, k-NN voting, unknown-person
      rejection (distance & reconstruction-error thresholds), online enrollment, and
      pickle-free ``.npz`` serialization.
    """

    def __init__(
        self,
        n_components: int = 50,
        image_shape: Tuple[int, int] = DEFAULT_IMAGE_SHAPE,
        metric: str = "euclidean",
        k_neighbors: int = 1,
        distance_threshold: Optional[float] = None,
        reconstruction_threshold: Optional[float] = None,
    ) -> None:
        if n_components < 1:
            raise ValueError("n_components must be >= 1.")
        if metric not in ("euclidean", "cosine"):
            raise ValueError("metric must be 'euclidean' or 'cosine'.")
        if k_neighbors < 1:
            raise ValueError("k_neighbors must be >= 1.")

        self.n_components = int(n_components)
        self.image_shape = (int(image_shape[0]), int(image_shape[1]))
        self.metric = metric
        self.k_neighbors = int(k_neighbors)
        self.distance_threshold = float(distance_threshold) if distance_threshold is not None else None
        self.reconstruction_threshold = (
            float(reconstruction_threshold) if reconstruction_threshold is not None else None
        )

        # Fitted state
        self.mean_face_: Optional[np.ndarray] = None
        self.eigenfaces_: Optional[np.ndarray] = None  # shape (D, n_valid)
        self.components_: Optional[np.ndarray] = None  # shape (D, k)
        self.eigenvalues_: Optional[np.ndarray] = None
        self.explained_variance_: Optional[np.ndarray] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None
        self.train_projections_: Optional[np.ndarray] = None  # shape (N, k)
        self.train_labels_: Optional[np.ndarray] = None  # shape (N,)
        self.train_centered_cache_: Optional[np.ndarray] = None  # not saved to disk
        self.distance_scale_: float = 1.0
        self.thumbnails_: Dict[str, np.ndarray] = {}  # label -> uint8 (H, W)
        self.metadata_: Dict[str, object] = {}

    def _require_fitted(self) -> None:
        if (
            self.mean_face_ is None
            or self.components_ is None
            or self.train_projections_ is None
            or self.train_labels_ is None
        ):
            raise RuntimeError("PCAFaceRecognizer is not fitted yet. Call fit() or load() first.")

    def fit(self, X: np.ndarray, y: Sequence[str], keep_all_eigenfaces: bool = True) -> "PCAFaceRecognizer":
        """Fit the PCA Eigenfaces basis and store training projections."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=str)

        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array X of shape (N, D), got {X_arr.shape}.")
        n_samples, n_features = X_arr.shape
        if n_samples < 2:
            raise ValueError("Need at least 2 training images to compute PCA.")
        if len(y_arr) != n_samples:
            raise ValueError(f"Length mismatch: X has {n_samples} rows, y has {len(y_arr)} labels.")

        # Step 1: Mean face and mean-centering
        mean_face = np.mean(X_arr, axis=0)
        A = X_arr - mean_face

        # Step 2: Snapshot PCA (Turk & Pentland trick) when D > N
        if n_features > n_samples:
            L = A @ A.T  # (N, N) symmetric PSD
            evals, evecs = np.linalg.eigh(L)
            order = np.argsort(evals)[::-1]
            evals = np.clip(evals[order], 0.0, None)
            evecs = evecs[:, order]

            # Project back to image space: u_i = A^T v_i / ||A^T v_i||
            raw_eigenfaces = A.T @ evecs
            norms = np.linalg.norm(raw_eigenfaces, axis=0)
            valid_mask = (evals > 1e-10) & (norms > 1e-10)
            evals = evals[valid_mask]
            eigenfaces = raw_eigenfaces[:, valid_mask] / norms[valid_mask]
        else:
            C = A.T @ A  # (D, D) symmetric PSD
            evals, evecs = np.linalg.eigh(C)
            order = np.argsort(evals)[::-1]
            evals = np.clip(evals[order], 0.0, None)
            evecs = evecs[:, order]
            valid_mask = evals > 1e-10
            evals = evals[valid_mask]
            eigenfaces = evecs[:, valid_mask]

        if eigenfaces.shape[1] == 0:
            raise ValueError("All images appear identical (zero variance). Cannot fit PCA.")

        total_var = float(np.sum(evals))
        explained_variance = evals / float(n_samples - 1)
        explained_ratio = evals / total_var if total_var > 0 else np.zeros_like(evals)

        k = min(self.n_components, eigenfaces.shape[1])
        self.n_components = k
        self.mean_face_ = mean_face
        self.eigenvalues_ = evals
        self.explained_variance_ = explained_variance
        self.explained_variance_ratio_ = explained_ratio
        self.components_ = eigenfaces[:, :k]
        self.eigenfaces_ = eigenfaces if keep_all_eigenfaces else self.components_
        self.train_labels_ = y_arr
        self.train_centered_cache_ = A if keep_all_eigenfaces else None
        self.train_projections_ = A @ self.components_

        # Store one representative thumbnail per subject for UI / visual verification
        self.thumbnails_ = {}
        h, w = self.image_shape
        for idx, label in enumerate(y_arr):
            if label not in self.thumbnails_ and n_features == h * w:
                self.thumbnails_[label] = np.clip(X_arr[idx], 0, 255).astype(np.uint8).reshape(h, w)

        # Estimate natural distance scale for heuristic similarity display
        self.distance_scale_ = self._estimate_distance_scale(self.train_projections_)
        return self

    def set_n_components(self, k: int) -> None:
        """Switch active component count ``k`` without recomputing eigendecomposition."""
        if self.eigenfaces_ is None or self.mean_face_ is None:
            raise RuntimeError("Model must be fitted with eigenfaces before changing k.")
        if k < 1:
            raise ValueError("k must be >= 1.")
        k = min(int(k), self.eigenfaces_.shape[1])
        self.n_components = k
        self.components_ = self.eigenfaces_[:, :k]
        if self.train_centered_cache_ is not None:
            self.train_projections_ = self.train_centered_cache_ @ self.components_
            self.distance_scale_ = self._estimate_distance_scale(self.train_projections_)

    def transform(self, X: np.ndarray, k: Optional[int] = None) -> np.ndarray:
        """Project flattened face vector(s) onto the top ``k`` eigenfaces."""
        self._require_fitted()
        X_arr = np.asarray(X, dtype=np.float64)
        single = X_arr.ndim == 1
        if single:
            X_arr = X_arr.reshape(1, -1)

        basis = self._get_basis(k)
        projected = (X_arr - self.mean_face_) @ basis
        return projected[0] if single else projected

    def reconstruct(self, X: np.ndarray, k: Optional[int] = None) -> np.ndarray:
        """Reconstruct face image(s) using the top ``k`` eigenfaces."""
        self._require_fitted()
        X_arr = np.asarray(X, dtype=np.float64)
        single = X_arr.ndim == 1
        if single:
            X_arr = X_arr.reshape(1, -1)

        basis = self._get_basis(k)
        centered = X_arr - self.mean_face_
        weights = centered @ basis
        reconstructed = self.mean_face_ + weights @ basis.T
        return reconstructed[0] if single else reconstructed

    def reconstruction_error(self, X: np.ndarray, k: Optional[int] = None) -> np.ndarray:
        """Compute L2 distance from face space (reconstruction error) per sample."""
        X_arr = np.asarray(X, dtype=np.float64)
        single = X_arr.ndim == 1
        if single:
            X_arr = X_arr.reshape(1, -1)
        recon = self.reconstruct(X_arr, k=k)
        errors = np.linalg.norm(X_arr - recon, axis=1)
        return errors[0] if single else errors

    def _get_basis(self, k: Optional[int]) -> np.ndarray:
        if k is None or k == self.n_components:
            assert self.components_ is not None
            return self.components_
        source = self.eigenfaces_ if self.eigenfaces_ is not None else self.components_
        assert source is not None
        if k < 1 or k > source.shape[1]:
            raise ValueError(f"Requested k={k} outside available range [1, {source.shape[1]}].")
        return source[:, :k]

    @staticmethod
    def compute_distances(
        gallery: np.ndarray,
        query: np.ndarray,
        metric: str = "euclidean",
    ) -> np.ndarray:
        """Compute distance from a 1D ``query`` projection to all ``gallery`` rows."""
        if metric == "euclidean":
            return np.linalg.norm(gallery - query, axis=1)
        if metric == "cosine":
            q_norm = np.linalg.norm(query)
            g_norms = np.linalg.norm(gallery, axis=1)
            denom = np.maximum(g_norms * q_norm, 1e-12)
            cos_sim = np.clip((gallery @ query) / denom, -1.0, 1.0)
            return 1.0 - cos_sim
        raise ValueError(f"Unsupported metric: {metric}")

    def _estimate_distance_scale(self, projections: np.ndarray) -> float:
        if len(projections) < 2:
            return 1.0
        # Sample up to 60 rows for speed to compute median pairwise distance
        step = max(1, len(projections) // 60)
        sub = projections[::step]
        dists: List[float] = []
        for i in range(len(sub) - 1):
            d = self.compute_distances(sub[i + 1 :], sub[i], metric=self.metric)
            dists.extend(d.tolist())
        return float(np.median(dists)) if dists else 1.0

    def _similarity_score(self, distance: float) -> float:
        """Convert distance into a bounded heuristic similarity percentage in [0, 100].

        Note: This is a monotonic similarity indicator, NOT a calibrated probability.
        """
        if self.metric == "cosine":
            return float(np.clip((1.0 - distance) * 100.0, 0.0, 100.0))
        scale = self.distance_threshold if (self.distance_threshold and self.distance_threshold > 0) else self.distance_scale_
        scale = max(scale, 1e-6)
        # At distance == threshold, score ~ 50%; smaller distances climb toward 100%.
        score = 100.0 / (1.0 + (distance / scale) ** 2)
        return float(np.clip(score, 0.0, 100.0))

    def predict_one(
        self,
        x: np.ndarray,
        top_k_subjects: int = 3,
        threshold_override: Optional[float] = None,
    ) -> PredictionResult:
        """Recognize a single flattened face vector with optional unknown rejection."""
        self._require_fitted()
        assert self.train_projections_ is not None and self.train_labels_ is not None

        x_vec = np.asarray(x, dtype=np.float64).ravel()
        proj = self.transform(x_vec)
        recon_err = float(self.reconstruction_error(x_vec))
        distances = self.compute_distances(self.train_projections_, proj, metric=self.metric)

        order = np.argsort(distances)
        if self.k_neighbors == 1:
            raw_match = str(self.train_labels_[order[0]])
            best_dist = float(distances[order[0]])
        else:
            k_nn = min(self.k_neighbors, len(order))
            top_idx = order[:k_nn]
            counts: Dict[str, List[float]] = {}
            for idx in top_idx:
                lbl = str(self.train_labels_[idx])
                counts.setdefault(lbl, []).append(float(distances[idx]))
            # Majority vote; tie-break by lowest mean distance
            raw_match = sorted(counts.items(), key=lambda kv: (-len(kv[1]), float(np.mean(kv[1]))))[0][0]
            best_dist = float(np.min(counts[raw_match]))

        # Best distance per unique subject for Top-K leaderboard
        best_per_subject: Dict[str, float] = {}
        for idx in order:
            lbl = str(self.train_labels_[idx])
            if lbl not in best_per_subject:
                best_per_subject[lbl] = float(distances[idx])
            if len(best_per_subject) >= top_k_subjects:
                break

        top_matches = [
            {
                "label": lbl,
                "distance": round(dist, 4),
                "confidence": round(self._similarity_score(dist), 2),
            }
            for lbl, dist in best_per_subject.items()
        ]

        active_threshold = self.distance_threshold if threshold_override is None else float(threshold_override)
        is_unknown = False
        reason = "matched"

        if self.reconstruction_threshold is not None and recon_err > self.reconstruction_threshold:
            is_unknown = True
            reason = "reconstruction_error_exceeded"
        elif active_threshold is not None and best_dist > active_threshold:
            is_unknown = True
            reason = "distance_threshold_exceeded"

        final_label = "Unknown" if is_unknown else raw_match
        return PredictionResult(
            label=final_label,
            raw_match=raw_match,
            is_unknown=is_unknown,
            reason=reason,
            distance=best_dist,
            confidence=self._similarity_score(best_dist),
            reconstruction_error=recon_err,
            metric=self.metric,
            threshold=active_threshold,
            top_matches=top_matches,
        )

    def predict(
        self,
        X: np.ndarray,
        threshold_override: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict labels, distances, and similarity scores for a batch of faces."""
        X_arr = np.asarray(X, dtype=np.float64)
        preds: List[str] = []
        dists: List[float] = []
        confs: List[float] = []
        for row in X_arr:
            res = self.predict_one(row, top_k_subjects=1, threshold_override=threshold_override)
            preds.append(res.label)
            dists.append(res.distance)
            confs.append(res.confidence)
        return np.asarray(preds, dtype=str), np.asarray(dists), np.asarray(confs)

    def enroll(self, images: np.ndarray, label: str) -> int:
        """Enroll a new person into the gallery by projecting onto existing eigenfaces.

        Note: Fast online enrollment avoids recomputing the full PCA decomposition.
        For best accuracy after enrolling many new subjects, retrain with ``train.py``.
        """
        self._require_fitted()
        assert self.train_projections_ is not None and self.train_labels_ is not None

        clean_label = label.strip()
        if not clean_label:
            raise ValueError("Subject label must not be empty.")
        if clean_label.lower() == "unknown":
            raise ValueError("'Unknown' is a reserved label.")

        X_new = np.asarray(images, dtype=np.float64)
        if X_new.ndim == 1:
            X_new = X_new.reshape(1, -1)
        expected_dim = self.mean_face_.shape[0]
        if X_new.shape[1] != expected_dim:
            raise ValueError(f"Expected flattened images of length {expected_dim}, got {X_new.shape[1]}.")

        new_proj = self.transform(X_new)
        new_labels = np.asarray([clean_label] * len(X_new), dtype=str)
        self.train_projections_ = np.vstack([self.train_projections_, new_proj])
        self.train_labels_ = np.concatenate([self.train_labels_, new_labels])

        h, w = self.image_shape
        if clean_label not in self.thumbnails_ and X_new.shape[1] == h * w:
            self.thumbnails_[clean_label] = np.clip(X_new[0], 0, 255).astype(np.uint8).reshape(h, w)
        return len(X_new)

    def subject_names(self) -> List[str]:
        """Return sorted list of enrolled subject labels."""
        if self.train_labels_ is None:
            return []
        from .dataset import natural_sort_key

        return sorted(set(self.train_labels_.tolist()), key=natural_sort_key)

    def cumulative_variance_ratio(self) -> np.ndarray:
        """Return cumulative explained variance ratio array."""
        if self.explained_variance_ratio_ is None:
            raise RuntimeError("Model is not fitted yet.")
        return np.cumsum(self.explained_variance_ratio_)

    def save(self, path: str | Path) -> Path:
        """Save the trained model to a single pickle-free compressed ``.npz`` file."""
        self._require_fitted()
        assert (
            self.mean_face_ is not None
            and self.components_ is not None
            and self.train_projections_ is not None
            and self.train_labels_ is not None
            and self.explained_variance_ is not None
            and self.explained_variance_ratio_ is not None
        )

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = out_path.with_name(f"{out_path.stem}.tmp.npz")

        thumb_labels = np.asarray(sorted(self.thumbnails_.keys()), dtype=str)
        if len(thumb_labels) > 0:
            thumb_images = np.stack([self.thumbnails_[k] for k in thumb_labels], axis=0).astype(np.uint8)
        else:
            h, w = self.image_shape
            thumb_images = np.empty((0, h, w), dtype=np.uint8)

        meta = {
            "n_components": self.n_components,
            "image_shape": list(self.image_shape),
            "metric": self.metric,
            "k_neighbors": self.k_neighbors,
            "distance_threshold": self.distance_threshold,
            "reconstruction_threshold": self.reconstruction_threshold,
            "distance_scale": self.distance_scale_,
            "extra": self.metadata_,
        }

        np.savez_compressed(
            temp_path,
            metadata_json=np.array(json.dumps(meta)),
            mean_face=self.mean_face_.astype(np.float32),
            components=self.components_.astype(np.float32),
            explained_variance=self.explained_variance_.astype(np.float32),
            explained_variance_ratio=self.explained_variance_ratio_.astype(np.float32),
            train_projections=self.train_projections_.astype(np.float32),
            train_labels=self.train_labels_.astype(str),
            thumb_labels=thumb_labels,
            thumb_images=thumb_images,
        )
        temp_path.replace(out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "PCAFaceRecognizer":
        """Load a saved ``.npz`` model safely (``allow_pickle=False``)."""
        model_path = Path(path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Saved model not found: '{model_path}'")

        with np.load(model_path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata_json"].item()))
            model = cls(
                n_components=int(meta["n_components"]),
                image_shape=tuple(meta["image_shape"]),
                metric=str(meta["metric"]),
                k_neighbors=int(meta.get("k_neighbors", 1)),
                distance_threshold=meta.get("distance_threshold"),
                reconstruction_threshold=meta.get("reconstruction_threshold"),
            )
            model.mean_face_ = data["mean_face"].astype(np.float64)
            model.components_ = data["components"].astype(np.float64)
            model.eigenfaces_ = model.components_
            model.explained_variance_ = data["explained_variance"].astype(np.float64)
            model.explained_variance_ratio_ = data["explained_variance_ratio"].astype(np.float64)
            model.train_projections_ = data["train_projections"].astype(np.float64)
            model.train_labels_ = data["train_labels"].astype(str)
            model.distance_scale_ = float(meta.get("distance_scale", 1.0))
            model.metadata_ = dict(meta.get("extra", {}))

            thumb_labels = data["thumb_labels"]
            thumb_images = data["thumb_images"]
            model.thumbnails_ = {
                str(lbl): thumb_images[i] for i, lbl in enumerate(thumb_labels)
            }
        return model
