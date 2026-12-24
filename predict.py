"""CLI script to recognize faces in an image or folder using a saved PCA model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2

from src.dataset import IMAGE_EXTENSIONS, natural_sort_key
from src.face_detector import FaceDetector
from src.pca_model import PCAFaceRecognizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recognize faces in a photo or directory using the trained PCA Eigenfaces model."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Path to a single image file.")
    group.add_argument("--dir", type=str, help="Path to a folder of images to classify.")

    parser.add_argument(
        "--model",
        type=str,
        default="artifacts/pca_face_model.npz",
        help="Path to the saved PCA model file (default: artifacts/pca_face_model.npz).",
    )
    parser.add_argument(
        "--no-detect",
        action="store_true",
        help="Disable Haar Cascade face detection (use for pre-cropped ORL faces).",
    )
    parser.add_argument(
        "--equalize",
        action="store_true",
        help="Apply CLAHE contrast normalization (helpful under uneven lighting).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override unknown-person rejection distance threshold.",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Number of closest subjects to show.")
    parser.add_argument(
        "--save-annotated",
        type=str,
        default=None,
        help="Optional output path (single image) or directory (batch) for annotated predictions.",
    )
    return parser


def collect_images(target_dir: str) -> List[Path]:
    folder = Path(target_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"Directory not found: '{folder}'")
    return sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
        key=lambda p: natural_sort_key(p.name),
    )


def main() -> None:
    args = build_parser().parse_args()
    model = PCAFaceRecognizer.load(args.model)
    detector = FaceDetector(image_shape=model.image_shape)

    image_paths = [Path(args.image)] if args.image else collect_images(args.dir)
    if not image_paths:
        print("No valid images found to process.")
        return

    for img_path in image_paths:
        prep = detector.preprocess_path(
            img_path, detect=not args.no_detect, equalize=args.equalize
        )
        res = model.predict_one(
            prep.flattened,
            top_k_subjects=args.top_k,
            threshold_override=args.threshold,
        )

        status = "UNKNOWN" if res.is_unknown else "MATCHED"
        print(f"\nImage          : {img_path}")
        print(f"Prediction     : {res.label} [{status}]")
        print(f"Similarity     : {res.confidence:.1f}% (heuristic score)")
        print(f"Distance       : {res.distance:.4f} ({res.metric})", end="")
        if res.threshold is not None:
            print(f" | Threshold: {res.threshold:.4f}")
        else:
            print()
        print(f"Recon. Error   : {res.reconstruction_error:.2f}")
        print(f"Face Detected  : {'Yes (cropped)' if prep.face_detected else 'No (used full image)'}")
        if res.top_matches:
            formatted = ", ".join(
                f"{m['label']} (d={m['distance']:.2f}, {m['confidence']:.1f}%)"
                for m in res.top_matches
            )
            print(f"Top Candidates : {formatted}")

        if args.save_annotated:
            raw_img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            label_tag = f"{res.label} ({res.confidence:.0f}%)"
            annotated = detector.preprocess_array(
                raw_img,
                detect=not args.no_detect,
                equalize=args.equalize,
                label_text=label_tag,
                is_unknown=res.is_unknown,
            ).annotated_bgr
            save_target = Path(args.save_annotated)
            if args.dir:
                save_target.mkdir(parents=True, exist_ok=True)
                out_file = save_target / f"pred_{img_path.stem}.png"
            else:
                save_target.parent.mkdir(parents=True, exist_ok=True)
                out_file = save_target
            cv2.imwrite(str(out_file), annotated)
            print(f"Saved Annotated: {out_file}")


if __name__ == "__main__":
    main()
