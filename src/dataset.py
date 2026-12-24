"""Dataset loading, zip extraction, downloading, synthetic demo data, and splitting."""

from __future__ import annotations

import os
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".pgm", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_IMAGE_SHAPE = (112, 92)  # (height, width) matching AT&T / ORL Faces

ORL_DOWNLOAD_URLS = [
    "https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.zip",
    "https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/orl_faces.zip",
]


def natural_sort_key(text: str) -> List[object]:
    """Sort strings with embedded numbers naturally (e.g. s1, s2, ..., s10)."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def _dir_has_images(path: Path) -> bool:
    return any(p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in path.iterdir())


def find_subject_root(root_dir: str | Path, max_depth: int = 3) -> Optional[Path]:
    """Locate the directory whose immediate subdirectories hold subject images.

    Handles layouts such as ``orl_faces/s1/1.pgm``, ``orl_faces/orl_faces/s1/1.pgm``,
    or ``att_faces/s1/1.pgm`` as well as custom named subject folders.
    """
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        return None

    queue: List[Tuple[Path, int]] = [(root, 0)]
    while queue:
        current, depth = queue.pop(0)
        try:
            subdirs = [
                p for p in current.iterdir() if p.is_dir() and not p.name.startswith(".") and p.name != "__MACOSX"
            ]
        except OSError:
            continue

        image_subdirs = [d for d in subdirs if _dir_has_images(d)]
        if len(image_subdirs) >= 2:
            return current

        if depth < max_depth:
            for d in sorted(subdirs, key=lambda p: natural_sort_key(p.name)):
                queue.append((d, depth + 1))

    return None


def safe_extract_zip(zip_path: str | Path, extract_dir: str | Path) -> Path:
    """Safely extract a zip archive, preventing path traversal (Zip Slip)."""
    zip_file = Path(zip_path)
    target_dir = Path(extract_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_file, "r") as zf:
        for member in zf.infolist():
            member_path = (target_dir / member.filename).resolve()
            if os.path.commonpath([str(target_dir), str(member_path)]) != str(target_dir):
                raise ValueError(f"Unsafe zip entry detected: {member.filename}")
        zf.extractall(target_dir)

    return target_dir


def download_orl_dataset(target_dir: str | Path = "data") -> Path:
    """Download and extract the official AT&T / ORL Database of Faces."""
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    zip_path = target / "att_faces.zip"
    extract_dir = target / "orl_faces"

    existing_root = find_subject_root(extract_dir)
    if existing_root is not None:
        return existing_root

    last_error: Optional[Exception] = None
    for url in ORL_DOWNLOAD_URLS:
        try:
            print(f"Downloading ORL / AT&T faces dataset from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(zip_path, "wb") as out:
                out.write(resp.read())
            if not zipfile.is_zipfile(zip_path):
                raise ValueError("Downloaded file is not a valid zip archive.")
            break
        except Exception as exc:
            last_error = exc
            if zip_path.exists():
                zip_path.unlink()
            print(f"Download attempt failed ({exc}). Trying fallback if available...")
    else:
        raise RuntimeError(
            "Could not download the AT&T / ORL faces dataset automatically. "
            "Please download 'att_faces.zip' or Kaggle 'ORL Database of Faces' ('archive.zip') "
            "manually and place it in the project's data/ folder."
        ) from last_error

    safe_extract_zip(zip_path, extract_dir)
    subject_root = find_subject_root(extract_dir)
    if subject_root is None:
        raise RuntimeError(f"Extracted {zip_path}, but could not locate subject image folders.")
    return subject_root


def load_face_dataset(
    dataset_dir: str | Path,
    image_shape: Tuple[int, int] = DEFAULT_IMAGE_SHAPE,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Load grayscale face images organized as ``dataset_dir/<person>/<image>``.

    Parameters
    ----------
    dataset_dir:
        Path to the folder containing subject subdirectories (or a parent wrapper folder).
    image_shape:
        Target ``(height, width)`` shape. OpenCV resizes using ``(width, height)``.
    """
    subject_root = find_subject_root(dataset_dir)
    if subject_root is None:
        raise FileNotFoundError(
            f"Could not find subject image folders under '{dataset_dir}'. "
            "Expected structure: <dataset_dir>/s1/1.pgm, <dataset_dir>/s2/1.pgm, ..."
        )

    height, width = image_shape
    valid_folders = sorted(
        [
            d.name
            for d in subject_root.iterdir()
            if d.is_dir() and not d.name.startswith(".") and d.name != "__MACOSX" and _dir_has_images(d)
        ],
        key=natural_sort_key,
    )

    data: List[np.ndarray] = []
    labels: List[str] = []
    skipped = 0

    for person in valid_folders:
        person_dir = subject_root / person
        image_files = sorted(
            [p for p in person_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
            key=lambda p: natural_sort_key(p.name),
        )
        for img_path in image_files:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                skipped += 1
                continue
            if img.shape != (height, width):
                img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
            data.append(img.flatten())
            labels.append(person)

    if not data:
        raise ValueError(f"No readable images found in '{subject_root}'.")

    X = np.asarray(data, dtype=np.float64)
    y = np.asarray(labels, dtype=str)
    unique_labels = sorted(set(labels), key=natural_sort_key)

    meta: Dict[str, object] = {
        "source": str(subject_root),
        "dataset_type": "real",
        "n_samples": int(len(X)),
        "n_subjects": int(len(unique_labels)),
        "image_shape": [int(height), int(width)],
        "skipped_files": int(skipped),
        "subjects": unique_labels,
    }
    return X, y, meta


def generate_synthetic_faces(
    n_subjects: int = 20,
    images_per_subject: int = 10,
    image_shape: Tuple[int, int] = DEFAULT_IMAGE_SHAPE,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Generate deterministic synthetic grayscale face images for tests & offline demos.

    NOTE: Synthetic faces are NOT a substitute for the real AT&T / ORL benchmark.
    They are strictly for automated unit tests and offline quick-starts when no
    dataset is present locally.
    """
    rng = np.random.default_rng(seed)
    height, width = image_shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    cx_base = width / 2.0
    cy_base = height / 2.0

    data: List[np.ndarray] = []
    labels: List[str] = []

    for s_idx in range(n_subjects):
        label = f"s{s_idx + 1}"
        # Distinct subject-level facial geometry & shading parameters
        skin_tone = rng.uniform(135, 205)
        bg_tone = rng.uniform(35, 85)
        face_rx = width * rng.uniform(0.30, 0.39)
        face_ry = height * rng.uniform(0.36, 0.44)
        eye_y = cy_base - height * rng.uniform(0.08, 0.14)
        eye_dx = width * rng.uniform(0.11, 0.16)
        eye_rx = width * rng.uniform(0.045, 0.068)
        eye_ry = height * rng.uniform(0.025, 0.042)
        brow_slope = rng.uniform(-0.25, 0.25)
        brow_thickness = rng.uniform(1.8, 3.8)
        nose_len = height * rng.uniform(0.10, 0.16)
        nose_w = width * rng.uniform(0.04, 0.085)
        mouth_y = cy_base + height * rng.uniform(0.16, 0.24)
        mouth_w = width * rng.uniform(0.10, 0.17)
        mouth_curve = rng.uniform(-0.02, 0.03)
        hair_height = cy_base - height * rng.uniform(0.22, 0.34)
        hair_shade = rng.uniform(15, 70)

        for _ in range(images_per_subject):
            # Per-image pose shift, illumination gradient, expression jitter, and noise
            dx = rng.uniform(-3.0, 3.0)
            dy = rng.uniform(-3.0, 3.0)
            cx = cx_base + dx
            cy = cy_base + dy
            light_x = rng.uniform(-22, 22)
            light_y = rng.uniform(-16, 16)
            expr_mouth = rng.uniform(-2.0, 2.5)
            expr_eye = rng.uniform(0.85, 1.15)

            img = np.full((height, width), bg_tone, dtype=np.float64)

            # Head oval
            head_mask = ((xx - cx) / face_rx) ** 2 + ((yy - cy) / face_ry) ** 2 <= 1.0
            shading = 1.0 - 0.28 * (((xx - cx) / face_rx) ** 2 + ((yy - cy) / face_ry) ** 2)
            shading += (light_x * (xx - cx) / width + light_y * (yy - cy) / height) / 100.0
            img[head_mask] = skin_tone * shading[head_mask]

            # Hair cap
            hair_mask = head_mask & (yy < (hair_height + dy + 0.008 * (xx - cx) ** 2))
            img[hair_mask] = hair_shade + rng.uniform(-4, 4)

            # Eyes
            for side in (-1, 1):
                ex = cx + side * eye_dx
                ey = eye_y + dy
                eye_m = ((xx - ex) / eye_rx) ** 2 + ((yy - ey) / (eye_ry * expr_eye)) ** 2 <= 1.0
                img[eye_m] = 35.0
                pupil_m = ((xx - ex) / (eye_rx * 0.45)) ** 2 + ((yy - ey) / (eye_ry * 0.6)) ** 2 <= 1.0
                img[pupil_m] = 10.0

                # Eyebrows
                brow_y = ey - eye_ry * 2.1 + side * brow_slope * (xx - ex)
                brow_m = (np.abs(xx - ex) <= eye_rx * 1.35) & (np.abs(yy - brow_y) <= brow_thickness)
                img[brow_m] = max(12.0, hair_shade * 0.9)

            # Nose ridge and tip
            nose_m = (
                (yy >= eye_y + dy + 4)
                & (yy <= eye_y + dy + nose_len)
                & (np.abs(xx - cx) <= nose_w * (0.4 + 0.6 * (yy - (eye_y + dy)) / max(nose_len, 1.0)))
            )
            img[nose_m] = img[nose_m] * 0.86 + 18.0
            nostril_y = eye_y + dy + nose_len
            nostril_m = (np.abs(yy - nostril_y) <= 2.2) & (np.abs(xx - cx) <= nose_w * 0.75)
            img[nostril_m] *= 0.65

            # Mouth
            my_curve = mouth_y + dy + (mouth_curve + expr_mouth * 0.004) * ((xx - cx) ** 2)
            mouth_m = (np.abs(xx - cx) <= mouth_w) & (np.abs(yy - my_curve) <= 3.0)
            img[mouth_m] = 52.0 + rng.uniform(-6, 6)

            # Mild Gaussian blur + noise
            img = cv2.GaussianBlur(img, (3, 3), 0.7)
            img += rng.normal(0.0, 4.0, size=img.shape)
            img = np.clip(img, 0, 255)

            data.append(img.flatten())
            labels.append(label)

    X = np.asarray(data, dtype=np.float64)
    y = np.asarray(labels, dtype=str)
    meta: Dict[str, object] = {
        "source": "synthetic_demo_generator",
        "dataset_type": "synthetic_demo",
        "n_samples": int(len(X)),
        "n_subjects": int(n_subjects),
        "image_shape": [int(height), int(width)],
        "skipped_files": 0,
        "subjects": [f"s{i + 1}" for i in range(n_subjects)],
    }
    return X, y, meta


def resolve_dataset(
    data_dir: Optional[str | Path] = None,
    zip_path: Optional[str | Path] = None,
    auto_download: bool = False,
    allow_demo: bool = False,
    image_shape: Tuple[int, int] = DEFAULT_IMAGE_SHAPE,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Resolve and load the face dataset using sensible fallback order."""
    # 1. Explicit directory
    if data_dir is not None:
        return load_face_dataset(data_dir, image_shape=image_shape)

    # 2. Explicit zip file
    if zip_path is not None:
        extract_dir = Path("data") / "orl_faces"
        safe_extract_zip(zip_path, extract_dir)
        return load_face_dataset(extract_dir, image_shape=image_shape)

    # 3. Auto-detect local extracted folders
    for candidate in (Path("data/orl_faces"), Path("data/att_faces"), Path("orl_faces"), Path("att_faces")):
        if find_subject_root(candidate) is not None:
            return load_face_dataset(candidate, image_shape=image_shape)

    # 4. Auto-detect local zip archives
    for candidate_zip in (Path("data/archive.zip"), Path("data/att_faces.zip"), Path("data/orl_faces.zip"), Path("archive.zip")):
        if candidate_zip.is_file():
            extract_dir = Path("data") / "orl_faces"
            safe_extract_zip(candidate_zip, extract_dir)
            return load_face_dataset(extract_dir, image_shape=image_shape)

    # 5. Optional automatic download
    if auto_download:
        downloaded_root = download_orl_dataset("data")
        return load_face_dataset(downloaded_root, image_shape=image_shape)

    # 6. Optional synthetic offline demo
    if allow_demo:
        return generate_synthetic_faces(n_subjects=20, images_per_subject=10, image_shape=image_shape)

    raise FileNotFoundError(
        "No dataset found! Choose one of:\n"
        "  1. Pass --download to fetch the official AT&T / ORL Faces dataset automatically.\n"
        "  2. Place 'archive.zip' or the extracted 'orl_faces/' folder inside data/.\n"
        "  3. Pass --data-dir <path> or --zip <path>.\n"
        "  4. Pass --demo to run an offline smoke test on synthetic face images."
    )


def stratified_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_per_subject: int = 2,
    seed: Optional[int] = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split each subject's images into train and test subsets.

    Parameters
    ----------
    test_per_subject:
        Number of held-out test images per subject.
    seed:
        If ``None``, uses the deterministic tail split (last ``test_per_subject``
        images per subject, matching the original notebook's ``i < 8`` rule).
        If an integer, shuffles each subject's indices reproducibly.
    """
    if test_per_subject < 1:
        raise ValueError("test_per_subject must be >= 1.")

    rng = np.random.default_rng(seed) if seed is not None else None
    unique_labels = sorted(set(y.tolist()), key=natural_sort_key)

    train_idx: List[int] = []
    test_idx: List[int] = []

    for label in unique_labels:
        indices = np.where(y == label)[0]
        if len(indices) <= test_per_subject:
            raise ValueError(
                f"Subject '{label}' has only {len(indices)} images; cannot hold out {test_per_subject}."
            )
        if rng is not None:
            indices = rng.permutation(indices)
        split_at = len(indices) - test_per_subject
        train_idx.extend(indices[:split_at].tolist())
        test_idx.extend(indices[split_at:].tolist())

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def stratified_kfold_indices(
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate stratified K-Fold (train_idx, val_idx) pairs using only NumPy."""
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2.")

    rng = np.random.default_rng(seed)
    folds: List[List[int]] = [[] for _ in range(n_splits)]
    unique_labels = sorted(set(y.tolist()), key=natural_sort_key)

    for label in unique_labels:
        indices = np.where(y == label)[0]
        if len(indices) < n_splits:
            raise ValueError(
                f"Subject '{label}' has {len(indices)} images, fewer than n_splits={n_splits}."
            )
        shuffled = rng.permutation(indices)
        for pos, idx in enumerate(shuffled):
            folds[pos % n_splits].append(int(idx))

    all_idx = np.arange(len(y))
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        val_idx = np.sort(np.asarray(folds[k], dtype=int))
        mask = np.ones(len(y), dtype=bool)
        mask[val_idx] = False
        train_idx = all_idx[mask]
        splits.append((train_idx, val_idx))

    return splits
