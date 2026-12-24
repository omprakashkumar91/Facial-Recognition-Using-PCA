"""Evaluation metrics, cross-validation, threshold calibration, and matplotlib plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .dataset import DEFAULT_IMAGE_SHAPE, natural_sort_key, stratified_kfold_indices
from .pca_model import PCAFaceRecognizer


def classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
) -> Dict[str, object]:
    """Compute accuracy, macro precision/recall/F1, and confusion matrix with NumPy."""
    yt = np.asarray(y_true, dtype=str)
    yp = np.asarray(y_pred, dtype=str)
    if len(yt) == 0:
        raise ValueError("Empty label arrays passed to classification_metrics.")

    labels = sorted(set(yt.tolist()), key=natural_sort_key)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    n_classes = len(labels)

    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(yt, yp):
        ti = label_to_idx[t]
        if p in label_to_idx:
            pi = label_to_idx[p]
            cm[ti, pi] += 1

    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    for i in range(n_classes):
        tp = float(cm[i, i])
        col_sum = float(np.sum(cm[:, i]))
        row_sum = float(np.sum(yt == labels[i]))
        prec = tp / col_sum if col_sum > 0 else 0.0
        rec = tp / row_sum if row_sum > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    accuracy = float(np.mean(yt == yp))
    return {
        "accuracy": accuracy,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "labels": labels,
        "confusion_matrix": cm,
        "correct_count": int(np.sum(yt == yp)),
        "total_count": int(len(yt)),
    }


def sweep_k_values(
    model: PCAFaceRecognizer,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    k_values: Sequence[int],
    metric: str = "euclidean",
) -> List[Tuple[int, float]]:
    """Evaluate accuracy across multiple values of ``k`` using a fitted model."""
    if model.eigenfaces_ is None or model.mean_face_ is None:
        raise RuntimeError("Model must be fitted with keep_all_eigenfaces=True.")

    A_train = np.asarray(X_train, dtype=np.float64) - model.mean_face_
    A_test = np.asarray(X_test, dtype=np.float64) - model.mean_face_
    max_k = model.eigenfaces_.shape[1]

    results: List[Tuple[int, float]] = []
    for raw_k in k_values:
        if raw_k < 1 or raw_k > max_k:
            continue
        U = model.eigenfaces_[:, :raw_k]
        train_proj = A_train @ U
        test_proj = A_test @ U
        correct = 0
        for i in range(len(test_proj)):
            dists = PCAFaceRecognizer.compute_distances(train_proj, test_proj[i], metric=metric)
            if y_train[int(np.argmin(dists))] == y_test[i]:
                correct += 1
        results.append((int(raw_k), float(correct / len(test_proj))))
    return results


def cross_validate(
    X: np.ndarray,
    y: np.ndarray,
    n_components: int = 50,
    n_splits: int = 5,
    metric: str = "euclidean",
    seed: int = 42,
    image_shape: Tuple[int, int] = DEFAULT_IMAGE_SHAPE,
) -> Dict[str, object]:
    """Run stratified K-Fold cross-validation for the PCA Eigenfaces pipeline."""
    splits = stratified_kfold_indices(y, n_splits=n_splits, seed=seed)
    fold_accs: List[float] = []
    fold_f1s: List[float] = []

    for train_idx, val_idx in splits:
        fold_model = PCAFaceRecognizer(
            n_components=n_components,
            image_shape=image_shape,
            metric=metric,
        )
        fold_model.fit(X[train_idx], y[train_idx], keep_all_eigenfaces=False)
        preds, _, _ = fold_model.predict(X[val_idx])
        m = classification_metrics(y[val_idx], preds)
        fold_accs.append(float(m["accuracy"]))
        fold_f1s.append(float(m["macro_f1"]))

    return {
        "n_splits": n_splits,
        "metric": metric,
        "n_components": n_components,
        "fold_accuracies": fold_accs,
        "mean_accuracy": float(np.mean(fold_accs)),
        "std_accuracy": float(np.std(fold_accs)),
        "mean_macro_f1": float(np.mean(fold_f1s)),
    }


def calibrate_distance_threshold(
    train_projections: np.ndarray,
    train_labels: Sequence[str],
    metric: str = "euclidean",
    n_thresholds: int = 200,
) -> Dict[str, object]:
    """Calibrate an unknown-face rejection threshold using leave-one-out pairs.

    For every training image ``i``:
    - ``genuine_dist`` = nearest image of the *same* person (excluding ``i``)
    - ``impostor_dist`` = nearest image of *any different* person

    Sweeps thresholds across the combined range to report FAR (impostor accepted),
    FRR (genuine rejected), and selects the Equal Error Rate (EER) threshold.
    """
    proj = np.asarray(train_projections, dtype=np.float64)
    labels = np.asarray(train_labels, dtype=str)
    n = len(proj)

    genuine_dists: List[float] = []
    impostor_dists: List[float] = []

    for i in range(n):
        dists = PCAFaceRecognizer.compute_distances(proj, proj[i], metric=metric)
        dists[i] = np.inf  # exclude self
        same_mask = labels == labels[i]
        diff_mask = ~same_mask
        same_mask[i] = False
        if np.any(same_mask):
            genuine_dists.append(float(np.min(dists[same_mask])))
        if np.any(diff_mask):
            impostor_dists.append(float(np.min(dists[diff_mask])))

    if not genuine_dists or not impostor_dists:
        return {
            "recommended_threshold": None,
            "eer": None,
            "thresholds": [],
            "far": [],
            "frr": [],
            "genuine_mean": None,
            "impostor_mean": None,
        }

    g = np.asarray(genuine_dists)
    imp = np.asarray(impostor_dists)

    lo = float(min(np.min(g), np.min(imp)))
    hi = float(max(np.max(g), np.max(imp)))
    thresholds = np.linspace(lo, hi, n_thresholds)
    far = np.array([float(np.mean(imp <= t)) for t in thresholds])
    frr = np.array([float(np.mean(g > t)) for t in thresholds])

    eer_idx = int(np.argmin(np.abs(far - frr)))
    recommended_threshold = float(thresholds[eer_idx])
    eer = float((far[eer_idx] + frr[eer_idx]) / 2.0)

    return {
        "recommended_threshold": recommended_threshold,
        "eer": eer,
        "thresholds": thresholds.tolist(),
        "far": far.tolist(),
        "frr": frr.tolist(),
        "genuine_mean": float(np.mean(g)),
        "genuine_std": float(np.std(g)),
        "impostor_mean": float(np.mean(imp)),
        "impostor_std": float(np.std(imp)),
    }


def evaluate_unknown_rejection(
    X: np.ndarray,
    y: np.ndarray,
    n_components: int = 50,
    metric: str = "euclidean",
    held_out_subjects: int = 4,
    image_shape: Tuple[int, int] = DEFAULT_IMAGE_SHAPE,
) -> Dict[str, float]:
    """Leave-N-subjects-out test measuring true unknown rejection rate."""
    unique_labels = sorted(set(y.tolist()), key=natural_sort_key)
    if len(unique_labels) <= held_out_subjects + 1:
        held_out_subjects = max(1, len(unique_labels) // 5)

    unknown_subjects = set(unique_labels[-held_out_subjects:])
    known_mask = np.array([lbl not in unknown_subjects for lbl in y])
    X_known, y_known = X[known_mask], y[known_mask]
    X_unknown = X[~known_mask]

    model = PCAFaceRecognizer(n_components=n_components, image_shape=image_shape, metric=metric)
    model.fit(X_known, y_known, keep_all_eigenfaces=False)
    calib = calibrate_distance_threshold(model.train_projections_, model.train_labels_, metric=metric)
    model.distance_threshold = calib["recommended_threshold"]

    preds_unknown, _, _ = model.predict(X_unknown)
    unknown_reject_rate = float(np.mean(preds_unknown == "Unknown"))
    return {
        "held_out_subjects": float(len(unknown_subjects)),
        "unknown_samples": float(len(X_unknown)),
        "threshold": float(model.distance_threshold) if model.distance_threshold is not None else 0.0,
        "unknown_rejection_rate": unknown_reject_rate,
    }


def plot_mean_and_eigenfaces(
    model: PCAFaceRecognizer,
    out_path: str | Path,
    n_eigenfaces: int = 15,
) -> Path:
    """Save a grid showing the Mean Face and top eigenfaces."""
    assert model.mean_face_ is not None and model.eigenfaces_ is not None
    h, w = model.image_shape
    count = min(n_eigenfaces, model.eigenfaces_.shape[1])
    total_panels = 1 + count
    cols = 4
    rows = int(np.ceil(total_panels / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 3.1))
    axes_flat = np.atleast_1d(axes).ravel()

    axes_flat[0].imshow(model.mean_face_.reshape(h, w), cmap="gray")
    axes_flat[0].set_title("Mean Face", fontsize=11, fontweight="bold")
    axes_flat[0].axis("off")

    for i in range(count):
        ax = axes_flat[i + 1]
        ax.imshow(model.eigenfaces_[:, i].reshape(h, w), cmap="gray")
        pct = float(model.explained_variance_ratio_[i] * 100.0) if model.explained_variance_ratio_ is not None else 0.0
        ax.set_title(f"Eigenface {i + 1} ({pct:.1f}%)", fontsize=10)
        ax.axis("off")

    for j in range(total_panels, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Mean Face & Top Eigenfaces (PCA Basis)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_explained_variance(model: PCAFaceRecognizer, out_path: str | Path) -> Path:
    """Save individual and cumulative explained variance plots."""
    assert model.explained_variance_ratio_ is not None
    ratios = model.explained_variance_ratio_ * 100.0
    cum = np.cumsum(ratios)
    xs = np.arange(1, len(ratios) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    top_n = min(40, len(ratios))
    ax1.bar(xs[:top_n], ratios[:top_n], color="#3b82f6", alpha=0.85)
    ax1.set_title("Scree Plot (Top Components)")
    ax1.set_xlabel("Principal Component Index")
    ax1.set_ylabel("Explained Variance (%)")
    ax1.grid(axis="y", alpha=0.3)

    ax2.plot(xs, cum, color="#10b981", linewidth=2.2, label="Cumulative Variance")
    ax2.axhline(90, color="#f59e0b", linestyle="--", linewidth=1.3, label="90% Threshold")
    ax2.axhline(95, color="#ef4444", linestyle="--", linewidth=1.3, label="95% Threshold")
    ax2.axvline(model.n_components, color="#6366f1", linestyle=":", linewidth=1.5, label=f"Selected k={model.n_components}")
    ax2.set_title("Cumulative Explained Variance")
    ax2.set_xlabel("Number of Eigenfaces (k)")
    ax2.set_ylabel("Cumulative Variance (%)")
    ax2.set_ylim(0, 103)
    ax2.legend(loc="lower right", fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_reconstruction(
    model: PCAFaceRecognizer,
    sample_image: np.ndarray,
    out_path: str | Path,
    k_values: Sequence[int] = (5, 15, 30, 50, 100, 150),
) -> Path:
    """Save original vs. PCA-reconstructed faces with RMSE & PSNR annotations."""
    assert model.eigenfaces_ is not None
    h, w = model.image_shape
    max_k = model.eigenfaces_.shape[1]
    ks = [k for k in k_values if 1 <= k <= max_k]
    if not ks:
        ks = [min(model.n_components, max_k)]

    total = 1 + len(ks)
    fig, axes = plt.subplots(1, total, figsize=(total * 2.5, 3.3))
    axes_flat = np.atleast_1d(axes).ravel()

    orig = np.asarray(sample_image, dtype=np.float64).ravel()
    axes_flat[0].imshow(np.clip(orig, 0, 255).reshape(h, w), cmap="gray")
    axes_flat[0].set_title("Original", fontsize=11, fontweight="bold")
    axes_flat[0].axis("off")

    for i, k in enumerate(ks):
        rec = np.clip(model.reconstruct(orig, k=k), 0, 255)
        mse = float(np.mean((orig - rec) ** 2))
        rmse = float(np.sqrt(mse))
        psnr = 20.0 * np.log10(255.0 / rmse) if rmse > 1e-9 else float("inf")
        axes_flat[i + 1].imshow(rec.reshape(h, w), cmap="gray")
        axes_flat[i + 1].set_title(f"k = {k}\nRMSE {rmse:.1f} | {psnr:.1f} dB", fontsize=9)
        axes_flat[i + 1].axis("off")

    fig.suptitle("Face Reconstruction Using Top k Eigenfaces", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_accuracy_vs_k(
    euc_results: List[Tuple[int, float]],
    cos_results: List[Tuple[int, float]],
    out_path: str | Path,
) -> Path:
    """Plot recognition accuracy vs. number of eigenfaces comparing Euclidean and Cosine."""
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    if euc_results:
        ke, ae = zip(*euc_results)
        ax.plot(ke, [v * 100.0 for v in ae], marker="o", linewidth=2.2, label="Euclidean (L2)")
    if cos_results:
        kc, ac = zip(*cos_results)
        ax.plot(kc, [v * 100.0 for v in ac], marker="s", linewidth=2.2, linestyle="--", label="Cosine Distance")

    ax.set_xlabel("Number of Eigenfaces (k)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Accuracy vs. Number of Eigenfaces")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: Sequence[str],
    out_path: str | Path,
) -> Path:
    """Save a readable confusion matrix heatmap."""
    n = len(labels)
    fig_size = max(6.5, min(14.0, n * 0.34))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.9))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(n)
    font_sz = 8 if n <= 25 else 6.5
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=90, fontsize=font_sz)
    ax.set_yticklabels(labels, fontsize=font_sz)
    ax.set_xlabel("Predicted Subject")
    ax.set_ylabel("True Subject")
    ax.set_title("Confusion Matrix (Test Set)", fontsize=13, fontweight="bold")

    if n <= 20:
        thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
        for i in range(n):
            for j in range(n):
                if cm[i, j] > 0:
                    ax.text(
                        j,
                        i,
                        str(cm[i, j]),
                        ha="center",
                        va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=7,
                    )

    plt.tight_layout()
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_predictions_grid(
    X_test: np.ndarray,
    y_test: Sequence[str],
    y_pred: Sequence[str],
    distances: Sequence[float],
    image_shape: Tuple[int, int],
    out_path: str | Path,
    max_items: int = 12,
) -> Path:
    """Save sample test predictions prioritizing any misclassified faces."""
    h, w = image_shape
    yt = np.asarray(y_test, dtype=str)
    yp = np.asarray(y_pred, dtype=str)
    wrong_idx = np.where(yt != yp)[0].tolist()
    right_idx = np.where(yt == yp)[0].tolist()

    selected = (wrong_idx + right_idx)[: min(max_items, len(yt))]
    cols = 4
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 3.1))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax_i, idx in enumerate(selected):
        ax = axes_flat[ax_i]
        ax.imshow(np.clip(X_test[idx], 0, 255).reshape(h, w), cmap="gray")
        ok = yt[idx] == yp[idx]
        color = "#15803d" if ok else "#b91c1c"
        ax.set_title(f"True: {yt[idx]} | Pred: {yp[idx]}\nd = {distances[idx]:.1f}", color=color, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.0)

    for j in range(len(selected), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Sample Test Predictions (Green = Correct, Red = Error)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_threshold_analysis(
    calib: Dict[str, object],
    out_path: str | Path,
    metric: str = "euclidean",
) -> Optional[Path]:
    """Save FAR vs. FRR curve showing the Equal Error Rate (EER) threshold."""
    thresholds = calib.get("thresholds", [])
    if not thresholds:
        return None

    t = np.asarray(thresholds, dtype=float)
    far = np.asarray(calib["far"], dtype=float) * 100.0
    frr = np.asarray(calib["frr"], dtype=float) * 100.0
    rec_t = float(calib["recommended_threshold"])
    eer_pct = float(calib["eer"]) * 100.0

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(t, far, color="#ef4444", linewidth=2.0, label="FAR (False Accept Rate)")
    ax.plot(t, frr, color="#3b82f6", linewidth=2.0, label="FRR (False Reject Rate)")
    ax.axvline(rec_t, color="#10b981", linestyle="--", linewidth=1.8, label=f"EER Threshold = {rec_t:.2f} (EER {eer_pct:.1f}%)")
    ax.set_xlabel(f"Distance Threshold ({metric})")
    ax.set_ylabel("Error Rate (%)")
    ax.set_title("Unknown Face Threshold Calibration (FAR vs. FRR)")
    ax.set_ylim(-2, 105)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
