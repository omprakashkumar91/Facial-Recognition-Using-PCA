"""Comprehensive unit & integration tests (offline using synthetic faces)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from app import create_app
from src.dataset import (
    find_subject_root,
    generate_synthetic_faces,
    load_face_dataset,
    natural_sort_key,
    safe_extract_zip,
    stratified_kfold_indices,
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
from src.face_detector import FaceDetector
from src.pca_model import PCAFaceRecognizer


def _encode_png(arr_u8: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", arr_u8)
    assert ok
    return buf.tobytes()


def test_natural_sort_key():
    names = ["s10", "s2", "s1", "s20", "s3"]
    assert sorted(names, key=natural_sort_key) == ["s1", "s2", "s3", "s10", "s20"]


def test_dataset_loader_nested_and_non_dir(tmp_path: Path):
    X_syn, y_syn, _ = generate_synthetic_faces(n_subjects=4, images_per_subject=3, seed=7)
    nested = tmp_path / "wrapper" / "orl_faces"
    nested.mkdir(parents=True)
    # Stray file starting with 's' should be ignored
    (nested / "summary.txt").write_text("ignore me", encoding="utf-8")

    for s_idx, subj in enumerate(["s1", "s2", "s3", "s10"]):
        subj_dir = nested / subj
        subj_dir.mkdir()
        rows = X_syn[y_syn == f"s{s_idx + 1}"]
        for i, row in enumerate(rows):
            img = np.clip(row, 0, 255).astype(np.uint8).reshape(112, 92)
            cv2.imwrite(str(subj_dir / f"{i + 1}.png"), img)

    assert find_subject_root(tmp_path) == nested
    X_loaded, y_loaded, meta = load_face_dataset(tmp_path)
    assert X_loaded.shape == (12, 112 * 92)
    assert meta["n_subjects"] == 4
    assert meta["subjects"] == ["s1", "s2", "s3", "s10"]
    assert y_loaded[:3].tolist() == ["s1", "s1", "s1"]
    assert y_loaded[-3:].tolist() == ["s10", "s10", "s10"]


def test_safe_extract_zip_blocks_zip_slip(tmp_path: Path):
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../evil.txt", "nope")
    with pytest.raises(ValueError, match="Unsafe zip entry"):
        safe_extract_zip(bad_zip, tmp_path / "out")


def test_pca_orthonormality_and_exact_branch_parity():
    X, y, _ = generate_synthetic_faces(n_subjects=8, images_per_subject=5, seed=1)
    model = PCAFaceRecognizer(n_components=20, metric="euclidean")
    model.fit(X, y)

    assert model.eigenfaces_ is not None
    # Real dtype, no complex numbers
    assert np.isrealobj(model.eigenfaces_)
    assert np.isrealobj(model.eigenvalues_)

    # Orthonormality check: U^T U == I
    U = model.components_
    assert U is not None
    gram = U.T @ U
    np.testing.assert_allclose(gram, np.eye(U.shape[1]), atol=1e-6)

    # Explained variance ratios sum to <= 1.0
    assert 0.99 <= float(np.sum(model.explained_variance_ratio_)) <= 1.0001

    # Reconstruction improves monotonically as k increases
    err_5 = float(np.mean(model.reconstruction_error(X[:10], k=5)))
    err_20 = float(np.mean(model.reconstruction_error(X[:10], k=20)))
    assert err_20 < err_5


def test_pca_small_d_branch():
    rng = np.random.default_rng(0)
    X = rng.normal(128, 20, size=(30, 12))
    y = np.array([f"s{i % 3}" for i in range(30)])
    model = PCAFaceRecognizer(n_components=5, image_shape=(3, 4))
    model.fit(X, y)
    assert model.components_.shape == (12, 5)
    np.testing.assert_allclose(model.components_.T @ model.components_, np.eye(5), atol=1e-6)


def test_train_eval_save_load_and_unknown_rejection(tmp_path: Path):
    X, y, _ = generate_synthetic_faces(n_subjects=15, images_per_subject=10, seed=42)
    X_train, X_test, y_train, y_test = stratified_train_test_split(X, y, test_per_subject=2, seed=42)

    model = PCAFaceRecognizer(n_components=35, metric="euclidean")
    model.fit(X_train, y_train)
    preds, dists, _ = model.predict(X_test)
    metrics = classification_metrics(y_test, preds)
    assert metrics["accuracy"] >= 0.85

    # k-sweep works
    sweep_euc = sweep_k_values(model, X_train, y_train, X_test, y_test, [5, 15, 35], metric="euclidean")
    sweep_cos = sweep_k_values(model, X_train, y_train, X_test, y_test, [5, 15, 35], metric="cosine")
    assert len(sweep_euc) == 3 and len(sweep_cos) == 3

    # Cross validation works
    cv = cross_validate(X, y, n_components=30, n_splits=5, metric="euclidean", seed=42)
    assert len(cv["fold_accuracies"]) == 5
    assert cv["mean_accuracy"] >= 0.8

    # Threshold calibration & unknown rejection on a totally random noise image
    calib = calibrate_distance_threshold(model.train_projections_, model.train_labels_, metric="euclidean")
    assert calib["recommended_threshold"] is not None
    model.distance_threshold = calib["recommended_threshold"]

    unk_eval = evaluate_unknown_rejection(X, y, n_components=30, held_out_subjects=3)
    assert 0.0 <= unk_eval["unknown_rejection_rate"] <= 1.0

    # Save & load roundtrip (pickle-free)
    save_path = tmp_path / "pca_face_model.npz"
    model.save(save_path)
    loaded = PCAFaceRecognizer.load(save_path)
    np.testing.assert_allclose(loaded.components_, model.components_, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(loaded.train_projections_, model.train_projections_, rtol=1e-4, atol=1e-4)
    assert loaded.subject_names() == model.subject_names()

    res_known = loaded.predict_one(X_test[0])
    assert res_known.raw_match in set(y_train.tolist())

    rng = np.random.default_rng(999)
    noise_img = rng.uniform(0, 255, size=X_test[0].shape)
    res_noise = loaded.predict_one(noise_img)
    assert res_noise.is_unknown is True
    assert res_noise.label == "Unknown"

    # Online enrollment
    new_imgs = X_test[y_test == "s1"]
    added = loaded.enroll(new_imgs, "custom_alice")
    assert added == 2
    assert "custom_alice" in loaded.subject_names()

    # Plot generation smoke checks
    assert plot_mean_and_eigenfaces(model, tmp_path / "ef.png").is_file()
    assert plot_explained_variance(model, tmp_path / "var.png").is_file()
    assert plot_reconstruction(model, X_test[0], tmp_path / "rec.png", k_values=(5, 15, 30)).is_file()
    assert plot_accuracy_vs_k(sweep_euc, sweep_cos, tmp_path / "acc.png").is_file()
    assert plot_confusion_matrix(metrics["confusion_matrix"], metrics["labels"], tmp_path / "cm.png").is_file()
    assert plot_predictions_grid(X_test, y_test, preds, dists, (112, 92), tmp_path / "pred.png").is_file()
    assert plot_threshold_analysis(calib, tmp_path / "thr.png").is_file()


def test_face_detector_fallback_and_bytes():
    X, _, _ = generate_synthetic_faces(n_subjects=2, images_per_subject=1, seed=3)
    img_u8 = np.clip(X[0], 0, 255).astype(np.uint8).reshape(112, 92)
    detector = FaceDetector(image_shape=(112, 92))
    out = detector.preprocess_bytes(_encode_png(img_u8), detect=True, equalize=True)
    assert out.flattened.shape == (112 * 92,)
    assert out.cropped_gray.shape == (112, 92)


def test_flask_web_app_routes(tmp_path: Path):
    # First verify graceful behavior when model does not exist yet
    empty_app = create_app(artifacts_dir=tmp_path / "empty")
    empty_client = empty_app.test_client()
    assert empty_client.get("/").status_code == 200
    assert empty_client.get("/api/status").get_json()["ready"] is False
    assert empty_client.get("/api/insights").status_code == 503

    # Now train and save a temporary model
    X, y, _ = generate_synthetic_faces(n_subjects=8, images_per_subject=6, seed=11)
    model = PCAFaceRecognizer(n_components=20, metric="euclidean")
    model.fit(X, y)
    model.distance_threshold = 5000.0
    artifacts_dir = tmp_path / "art"
    artifacts_dir.mkdir()
    model.save(artifacts_dir / "pca_face_model.npz")
    (artifacts_dir / "metrics_summary.json").write_text(
        json.dumps({"test_metrics": {"accuracy": 0.95, "macro_f1": 0.94}}), encoding="utf-8"
    )

    app = create_app(artifacts_dir=artifacts_dir)
    client = app.test_client()

    status = client.get("/api/status").get_json()
    assert status["ready"] is True
    assert status["n_subjects"] == 8

    insights = client.get("/api/insights").get_json()
    assert insights["mean_face"].startswith("data:image/png;base64,")
    assert len(insights["eigenfaces"]) == 12
    assert len(insights["subjects"]) == 8

    # Predict route
    sample_png = _encode_png(np.clip(X[0], 0, 255).astype(np.uint8).reshape(112, 92))
    pred_resp = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(sample_png), "face.png"), "detect": "false"},
        content_type="multipart/form-data",
    )
    assert pred_resp.status_code == 200
    pred_json = pred_resp.get_json()
    assert pred_json["raw_match"] == "s1"
    assert pred_json["annotated_image"].startswith("data:image/png;base64,")

    # Enroll route
    enroll_resp = client.post(
        "/api/enroll",
        data={
            "label": "alice_test",
            "detect": "false",
            "images": [(io.BytesIO(sample_png), "a1.png"), (io.BytesIO(sample_png), "a2.png")],
        },
        content_type="multipart/form-data",
    )
    assert enroll_resp.status_code == 200
    assert enroll_resp.get_json()["total_subjects"] == 9
    assert "alice_test" in client.get("/api/status").get_json()["subjects"]

    # Reject reserved label & path traversal on artifacts
    bad_enroll = client.post(
        "/api/enroll",
        data={"label": "Unknown", "images": (io.BytesIO(sample_png), "a.png")},
        content_type="multipart/form-data",
    )
    assert bad_enroll.status_code == 400
    assert client.get("/artifacts/../pca_face_model.npz").status_code == 404
    assert client.get("/artifacts/pca_face_model.npz").status_code == 404

    # Oversized upload must return JSON 413 (never HTML <!doctype ...>)
    app.config["MAX_CONTENT_LENGTH"] = 1024
    too_big = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(b"0" * 2048), "big.jpg")},
        content_type="multipart/form-data",
    )
    assert too_big.status_code == 413
    assert too_big.is_json
    assert "too large" in too_big.get_json()["error"].lower()


def test_face_detector_16bit_image():
    img_u16 = (np.linspace(0, 65535, 112 * 92, dtype=np.uint16)).reshape(112, 92)
    detector = FaceDetector(image_shape=(112, 92))
    out = detector.preprocess_array(img_u16, detect=True)
    assert out.flattened.shape == (112 * 92,)
    assert out.cropped_gray.dtype == np.uint8


def test_public_deploy_health_and_enroll_guard(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ALLOW_PUBLIC_ENROLL", "false")
    app = create_app(artifacts_dir=tmp_path)
    client = app.test_client()

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.get_json() == {"status": "ok"}

    resp = client.post("/api/enroll", data={"label": "visitor"})
    assert resp.status_code == 403
    assert "disabled" in resp.get_json()["error"].lower()


def test_stratified_kfold_balanced():
    y = np.repeat(["s1", "s2", "s3", "s4"], 10)
    splits = stratified_kfold_indices(y, n_splits=5, seed=0)
    assert len(splits) == 5
    for tr, va in splits:
        assert len(tr) == 32 and len(va) == 8
        assert set(tr.tolist()).isdisjoint(set(va.tolist()))
