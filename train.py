"""CLI training, evaluation, and artifact generation script for PCA Eigenfaces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.dataset import (
    DEFAULT_IMAGE_SHAPE,
    resolve_dataset,
    stratified_train_test_split,
)
from src.evaluate import (
    calibrate_distance_threshold,
    classification_metrics,
    cross_validate,
    evaluate_unknown_rejection,
    plot_accuracy_vs_k,
    plot_confusion_matrix,
    plot_explained_variance,
    plot_mean_and_eigenfaces,
    plot_predictions_grid,
    plot_reconstruction,
    plot_threshold_analysis,
    sweep_k_values,
)
from src.pca_model import PCAFaceRecognizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the from-scratch PCA (Eigenfaces) facial recognition model."
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Path to extracted subject folders (e.g. data/orl_faces).")
    parser.add_argument("--zip", type=str, default=None, help="Path to dataset zip archive (e.g. archive.zip).")
    parser.add_argument("--download", action="store_true", help="Download the official AT&T / ORL faces dataset if missing.")
    parser.add_argument("--demo", action="store_true", help="Fallback to synthetic face images for an offline smoke test.")
    parser.add_argument("--k", type=int, default=50, help="Number of principal components / eigenfaces (default: 50).")
    parser.add_argument("--metric", choices=["euclidean", "cosine"], default="euclidean", help="Distance metric.")
    parser.add_argument("--k-neighbors", type=int, default=1, help="Number of nearest neighbors for voting (default: 1).")
    parser.add_argument("--test-per-subject", type=int, default=2, help="Held-out test images per subject (default: 2).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified train/test split & CV.")
    parser.add_argument(
        "--deterministic-split",
        action="store_true",
        help="Use deterministic tail split (last images per subject, matching the original notebook's i < 8).",
    )
    parser.add_argument("--cv-folds", type=int, default=5, help="Stratified K-Fold count (default: 5, set 0 to skip).")
    parser.add_argument(
        "--fit-all",
        action="store_true",
        help="After evaluating, refit the saved deployment model on 100%% of the dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts",
        help="Directory to save model artifacts and evaluation plots (default: artifacts).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_shape = DEFAULT_IMAGE_SHAPE
    X, y, ds_meta = resolve_dataset(
        data_dir=args.data_dir,
        zip_path=args.zip,
        auto_download=args.download,
        allow_demo=args.demo,
        image_shape=image_shape,
    )

    print("=" * 64)
    print("PCA (Eigenfaces) Facial Recognition — Training & Evaluation")
    print("=" * 64)
    print(f"Dataset source : {ds_meta['source']} ({ds_meta['dataset_type']})")
    print(f"Total images   : {ds_meta['n_samples']} ({ds_meta['n_subjects']} subjects)")
    print(f"Image shape    : {image_shape[0]} x {image_shape[1]} = {X.shape[1]} features")
    if ds_meta["dataset_type"] == "synthetic_demo":
        print("[NOTE] Using synthetic demo faces (offline test mode).")

    split_seed = None if args.deterministic_split else args.seed
    X_train, X_test, y_train, y_test = stratified_train_test_split(
        X, y, test_per_subject=args.test_per_subject, seed=split_seed
    )
    print(f"Train / Test   : {len(X_train)} / {len(X_test)} images")

    # Fit PCA from scratch on training data ONLY (no data leakage)
    eval_model = PCAFaceRecognizer(
        n_components=args.k,
        image_shape=image_shape,
        metric=args.metric,
        k_neighbors=args.k_neighbors,
    )
    eval_model.fit(X_train, y_train, keep_all_eigenfaces=True)
    cum_var = float(eval_model.cumulative_variance_ratio()[eval_model.n_components - 1] * 100.0)
    print(f"Eigenfaces (k) : {eval_model.n_components} (captures {cum_var:.2f}% variance)")

    # Closed-set test evaluation (without unknown threshold)
    preds, dists, _ = eval_model.predict(X_test)
    metrics = classification_metrics(y_test, preds)
    print("-" * 64)
    print(f"Closed-set Accuracy ({args.metric}): {metrics['accuracy'] * 100:.2f}% ({metrics['correct_count']}/{metrics['total_count']})")
    print(f"Macro Precision / Recall / F1  : {metrics['macro_precision']:.4f} / {metrics['macro_recall']:.4f} / {metrics['macro_f1']:.4f}")

    # Sweep k values for both Euclidean and Cosine distance
    candidate_ks = [5, 10, 20, 30, 40, 50, 80, 100, 150, 200]
    euc_sweep = sweep_k_values(eval_model, X_train, y_train, X_test, y_test, candidate_ks, metric="euclidean")
    cos_sweep = sweep_k_values(eval_model, X_train, y_train, X_test, y_test, candidate_ks, metric="cosine")
    print(f"k-sweep (Euclidean): {[(k, round(a, 4)) for k, a in euc_sweep]}")
    print(f"k-sweep (Cosine)   : {[(k, round(a, 4)) for k, a in cos_sweep]}")

    # Cross-validation
    cv_result: Dict[str, object] = {}
    if args.cv_folds >= 2:
        cv_result = cross_validate(
            X,
            y,
            n_components=eval_model.n_components,
            n_splits=args.cv_folds,
            metric=args.metric,
            seed=args.seed,
            image_shape=image_shape,
        )
        print(
            f"{args.cv_folds}-Fold Stratified CV         : "
            f"{cv_result['mean_accuracy'] * 100:.2f}% +/- {cv_result['std_accuracy'] * 100:.2f}%"
        )

    # Calibrate unknown-face distance threshold (leave-one-out FAR vs. FRR / EER)
    calib = calibrate_distance_threshold(
        eval_model.train_projections_, eval_model.train_labels_, metric=args.metric
    )
    unk_eval = evaluate_unknown_rejection(
        X, y, n_components=eval_model.n_components, metric=args.metric, image_shape=image_shape
    )
    if calib["recommended_threshold"] is not None:
        print(
            f"Unknown EER Threshold          : {calib['recommended_threshold']:.4f} "
            f"(LOO EER: {calib['eer'] * 100:.2f}%, "
            f"Held-out Unknown Reject Rate: {unk_eval['unknown_rejection_rate'] * 100:.2f}%)"
        )

    # Generate diagnostic plots from the evaluation model
    plots_saved: List[str] = []
    plots_saved.append(str(plot_mean_and_eigenfaces(eval_model, out_dir / "mean_and_eigenfaces.png")))
    plots_saved.append(str(plot_explained_variance(eval_model, out_dir / "explained_variance.png")))
    plots_saved.append(str(plot_reconstruction(eval_model, X_test[0], out_dir / "reconstruction.png")))
    plots_saved.append(str(plot_accuracy_vs_k(euc_sweep, cos_sweep, out_dir / "accuracy_vs_k.png")))
    plots_saved.append(
        str(plot_confusion_matrix(metrics["confusion_matrix"], metrics["labels"], out_dir / "confusion_matrix.png"))
    )
    plots_saved.append(
        str(plot_predictions_grid(X_test, y_test, preds, dists, image_shape, out_dir / "predictions_grid.png"))
    )
    thresh_plot = plot_threshold_analysis(calib, out_dir / "threshold_analysis.png", metric=args.metric)
    if thresh_plot is not None:
        plots_saved.append(str(thresh_plot))

    # Build final model to save
    if args.fit_all:
        saved_model = PCAFaceRecognizer(
            n_components=args.k,
            image_shape=image_shape,
            metric=args.metric,
            k_neighbors=args.k_neighbors,
        )
        saved_model.fit(X, y, keep_all_eigenfaces=False)
        final_calib = calibrate_distance_threshold(
            saved_model.train_projections_, saved_model.train_labels_, metric=args.metric
        )
        saved_model.distance_threshold = final_calib["recommended_threshold"]
        fit_scope = "all_samples"
    else:
        saved_model = eval_model
        saved_model.distance_threshold = calib["recommended_threshold"]
        fit_scope = "train_split_only"

    summary = {
        "dataset": ds_meta,
        "split": {
            "mode": "deterministic_tail" if args.deterministic_split else f"stratified_seed_{args.seed}",
            "test_per_subject": args.test_per_subject,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
        },
        "model": {
            "n_components": int(saved_model.n_components),
            "metric": args.metric,
            "k_neighbors": int(args.k_neighbors),
            "explained_variance_pct": round(cum_var, 2),
            "distance_threshold": (
                round(float(saved_model.distance_threshold), 4)
                if saved_model.distance_threshold is not None
                else None
            ),
            "fit_scope": fit_scope,
        },
        "test_metrics": {
            "accuracy": round(float(metrics["accuracy"]), 4),
            "macro_precision": round(float(metrics["macro_precision"]), 4),
            "macro_recall": round(float(metrics["macro_recall"]), 4),
            "macro_f1": round(float(metrics["macro_f1"]), 4),
            "correct_count": int(metrics["correct_count"]),
            "total_count": int(metrics["total_count"]),
        },
        "k_sweep": {
            "euclidean": [{"k": k, "accuracy": round(a, 4)} for k, a in euc_sweep],
            "cosine": [{"k": k, "accuracy": round(a, 4)} for k, a in cos_sweep],
        },
        "cross_validation": cv_result,
        "threshold_analysis": {
            "recommended_threshold": (
                round(float(calib["recommended_threshold"]), 4)
                if calib["recommended_threshold"] is not None
                else None
            ),
            "eer": round(float(calib["eer"]), 4) if calib["eer"] is not None else None,
            "genuine_mean": round(float(calib["genuine_mean"]), 4) if calib.get("genuine_mean") is not None else None,
            "impostor_mean": round(float(calib["impostor_mean"]), 4) if calib.get("impostor_mean") is not None else None,
            "held_out_unknown_eval": {k: round(float(v), 4) for k, v in unk_eval.items()},
        },
        "plots": [Path(p).name for p in plots_saved],
    }

    saved_model.metadata_ = {
        "dataset_type": ds_meta["dataset_type"],
        "dataset_source": ds_meta["source"],
        "fit_scope": fit_scope,
        "test_accuracy": summary["test_metrics"]["accuracy"],
        "explained_variance_pct": summary["model"]["explained_variance_pct"],
    }

    model_path = saved_model.save(out_dir / "pca_face_model.npz")
    summary_path = out_dir / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("-" * 64)
    print(f"Saved model    : {model_path} ({fit_scope})")
    print(f"Saved summary  : {summary_path}")
    print(f"Saved {len(plots_saved)} plots in : {out_dir}")
    print("Next steps: run `python predict.py --image <path>` or `python app.py`")
    print("=" * 64)


if __name__ == "__main__":
    main()
