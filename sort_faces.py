from __future__ import annotations

import argparse
import shutil
import sys
import uuid
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from insightface.app import FaceAnalysis

import pillow_heif
pillow_heif.register_heif_opener()

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif",
    ".heic", ".heif",
}


PILLOW_EXTENSIONS = {".heic", ".heif"}


def read_image(path: Path) -> Optional[np.ndarray]:
    """Read an image file into a BGR numpy array.
    Uses Pillow for HEIC/HEIF, OpenCV for everything else."""
    if path.suffix.lower() in PILLOW_EXTENSIONS:
        try:
            with Image.open(str(path)) as pil_img:
                rgb = pil_img.convert("RGB")
                arr = np.array(rgb)
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        except Exception:
            return None
    img = cv2.imread(str(path))
    return img


def build_app(ctx_id: int = 0, det_size: int = 640) -> FaceAnalysis:
    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition"],
    )
    app.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))
    return app


def load_reference_embeddings(
    face_src_dir: Path, app: FaceAnalysis
) -> Optional[np.ndarray]:
    """Load reference images from face_src_dir/{name}/*.img, detect the
    dominant face in each, and return a stacked (N, 512) embedding matrix."""
    embeddings: list[np.ndarray] = []

    person_dirs = sorted(
        [d for d in face_src_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
    )
    if not person_dirs:
        print(f"No person directories found in {face_src_dir}")
        return None

    for person_dir in person_dirs:
        name = person_dir.name
        imgs = [
            f
            for f in person_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not imgs:
            print(f"  WARNING: No images found for '{name}', skipping")
            continue

        person_count = 0
        for img_path in sorted(imgs):
            img = read_image(img_path)
            if img is None:
                print(f"  WARNING: Could not read {img_path}, skipping")
                continue

            faces = app.get(img)
            if not faces:
                print(f"  WARNING: No face detected in {img_path}, skipping")
                continue

            # Pick the largest face (by bounding-box area) to ignore background people
            best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            embeddings.append(best.embedding)
            person_count += 1

        print(f"  Loaded {person_count} embedding(s) for '{name}'")

    if not embeddings:
        print("No reference embeddings were loaded.")
        return None

    matrix = np.stack(embeddings).astype(np.float32)
    # Normalize rows so dot product == cosine similarity
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    matrix /= norms
    return matrix


def safe_move(src: Path, dest_dir: Path) -> Path:
    """Move src into dest_dir, appending a short UUID on name collision."""
    dest = dest_dir / src.name
    if dest.exists():
        stem = src.stem
        suffix = src.suffix
        short_id = uuid.uuid4().hex[:8]
        dest = dest_dir / f"{stem}_{short_id}{suffix}"
    shutil.move(str(src), str(dest))
    return dest


def process_images(
    raw_dir: Path,
    cleaned_dir: Path,
    discarded_dir: Path,
    ref_matrix: np.ndarray,
    app: FaceAnalysis,
    threshold: float,
) -> Tuple[int, int]:
    """Scan raw_dir recursively, compare each image's faces against the
    reference matrix, move matches into cleaned_dir and non-matches into
    discarded_dir.

    Returns (matched_count, total_count).
    """
    image_paths = sorted(
        f for f in raw_dir.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )
    total = len(image_paths)
    if total == 0:
        print("No images found in raw-data/")
        return 0, 0

    matched = 0
    for idx, img_path in enumerate(image_paths, 1):
        img = read_image(img_path)
        if img is None:
            dest = safe_move(img_path, discarded_dir)
            print(f"  [{idx}/{total}] Discarded (unreadable): {img_path.name} -> {dest.name}")
            continue

        faces = app.get(img)
        is_match = False

        for face in faces:
            emb = face.embedding.astype(np.float32)
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb /= norm
            scores = ref_matrix @ emb
            if scores.max() >= threshold:
                is_match = True
                break

        if is_match:
            dest = safe_move(img_path, cleaned_dir)
            matched += 1
            print(f"  [{idx}/{total}] Matched: {img_path.name} -> {dest.name}")
        else:
            dest = safe_move(img_path, discarded_dir)
            print(f"  [{idx}/{total}] Discarded: {img_path.name} -> {dest.name}")

    return matched, total


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sort images by face recognition against reference faces."
    )
    parser.add_argument("--face-src", type=str, default="face-src",
                        help="Directory with reference faces (face-src/{name}/*.jpg)")
    parser.add_argument("--raw-data", type=str, default="raw-data",
                        help="Directory with images to sort")
    parser.add_argument("--cleaned-data", type=str, default="cleaned-data",
                        help="Directory to move matched images into")
    parser.add_argument("--unmatched-data", type=str, default="unmatched-data",
                        help="Directory to move non-matching images into")
    parser.add_argument("--threshold", type=float, default=0.4,
                        help="Cosine similarity threshold (default: 0.4)")
    parser.add_argument("--det-size", type=int, default=640,
                        help="Face detection resolution (default: 640)")
    parser.add_argument("--gpu", type=int, default=-1,
                        help="GPU device index, -1 for CPU (default: -1)")
    args = parser.parse_args()

    face_src = Path(args.face_src)
    raw_data = Path(args.raw_data)
    cleaned_data = Path(args.cleaned_data)
    discarded_data = Path(args.unmatched_data)

    if not face_src.is_dir():
        sys.exit(f"Error: face-src directory '{face_src}' does not exist.")
    if not raw_data.is_dir():
        sys.exit(f"Error: raw-data directory '{raw_data}' does not exist.")

    cleaned_data.mkdir(parents=True, exist_ok=True)
    discarded_data.mkdir(parents=True, exist_ok=True)

    ctx_id = args.gpu if args.gpu >= 0 else 0
    print(f"Initializing InsightFace (det_size={args.det_size}, device={'GPU:' + str(args.gpu) if args.gpu >= 0 else 'CPU'})...")
    app = build_app(ctx_id=ctx_id, det_size=args.det_size)

    print(f"\nLoading reference embeddings from {face_src}/...")
    ref_matrix = load_reference_embeddings(face_src, app)
    if ref_matrix is None:
        sys.exit("Error: No reference embeddings could be loaded. Exiting.")
    print(f"Reference matrix: {ref_matrix.shape[0]} embeddings, {ref_matrix.shape[1]}-d\n")

    print(f"Processing images in {raw_data}/ (threshold={args.threshold})...")
    matched, total = process_images(raw_data, cleaned_data, discarded_data, ref_matrix, app, args.threshold)

    unmatched = total - matched
    print(f"\nDone. {matched}/{total} matched -> {cleaned_data}/,  {unmatched}/{total} unmatched -> {discarded_data}/")


if __name__ == "__main__":
    main()
