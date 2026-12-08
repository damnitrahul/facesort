from __future__ import annotations

import argparse
import csv
import shutil
import sys
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# skimage deprecation noise from insightface's face_align
warnings.filterwarnings("ignore", category=FutureWarning)

# insightface must be imported before anything else imports onnxruntime so its
# telemetry opt-out (ORT_DISABLE_TELEMETRY=1) takes effect.
from insightface.app import FaceAnalysis
from insightface.utils import face_align

import cv2
import numpy as np
from PIL import Image, ImageOps

import pillow_heif
pillow_heif.register_heif_opener()

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif",
    ".heic", ".heif",
}
PILLOW_EXTENSIONS = {".heic", ".heif"}
MODEL_CHOICES = ["antelopev2", "buffalo_l", "raccoon_l", "buffalo_s", "raccoon_s"]


# --------------------------------------------------------------------------- #
# Image I/O
# --------------------------------------------------------------------------- #

def _read_with_pillow(path: Path) -> Optional[np.ndarray]:
    try:
        with Image.open(str(path)) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            arr = np.array(pil_img.convert("RGB"))
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def read_image(path: Path) -> Optional[np.ndarray]:
    """Read an image into a BGR array, honouring EXIF orientation.
    Uses Pillow for HEIC/HEIF and as a fallback when OpenCV can't decode."""
    if path.suffix.lower() in PILLOW_EXTENSIONS:
        return _read_with_pillow(path)
    img = cv2.imread(str(path))  # applies EXIF orientation by default
    return img if img is not None else _read_with_pillow(path)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #

def _fix_nested_model_dir(name: str, root: Path) -> None:
    """antelopev2.zip unpacks into models/antelopev2/antelopev2/*.onnx, which
    InsightFace can't load. Flatten it if we find that layout."""
    model_dir = root / "models" / name
    nested = model_dir / name
    if nested.is_dir() and not any(model_dir.glob("*.onnx")):
        for f in nested.iterdir():
            shutil.move(str(f), str(model_dir / f.name))
        nested.rmdir()


class FaceEngine:
    """Detection + recognition with optional flip test-time augmentation."""

    def __init__(self, model: str, det_size: int, det_thresh: float, gpu: int, flip_tta: bool):
        root = Path("~/.insightface").expanduser()
        _fix_nested_model_dir(model, root)
        kwargs = {}
        if gpu >= 0:
            kwargs["providers"] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        try:
            app = FaceAnalysis(name=model, allowed_modules=["detection", "recognition"], **kwargs)
        except AssertionError:
            # First download of antelopev2 lands nested; fix and retry once.
            _fix_nested_model_dir(model, root)
            app = FaceAnalysis(name=model, allowed_modules=["detection", "recognition"], **kwargs)
        size = None if det_size <= 0 else (det_size, det_size)  # None = auto (128 + 640)
        app.prepare(ctx_id=max(gpu, 0), det_thresh=det_thresh, det_size=size)
        self.det = app.det_model
        self.rec = app.models["recognition"]
        self.flip_tta = flip_tta

    def embed(self, img: np.ndarray, kps: np.ndarray) -> np.ndarray:
        crop = face_align.norm_crop(img, landmark=kps, image_size=self.rec.input_size[0])
        emb = self.rec.get_feat(crop).ravel()
        if self.flip_tta:
            emb = emb + self.rec.get_feat(np.ascontiguousarray(crop[:, ::-1])).ravel()
        n = np.linalg.norm(emb)
        return (emb / n if n > 0 else emb).astype(np.float32)

    def faces(self, img: np.ndarray, min_face: int, try_rotations: bool = False):
        """Return a list of (bbox, det_score, embedding) for faces >= min_face px.
        If nothing is found and try_rotations is set, retry the image rotated
        90/270/180 degrees (sideways photos without EXIF orientation)."""
        candidates = [img]
        if try_rotations:
            candidates += [
                cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
                cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
                cv2.rotate(img, cv2.ROTATE_180),
            ]
        for cand in candidates:
            bboxes, kpss = self.det.detect(cand)
            out = []
            for i in range(bboxes.shape[0]):
                x1, y1, x2, y2, score = bboxes[i]
                if min(x2 - x1, y2 - y1) < min_face or kpss is None:
                    continue
                out.append(((x1, y1, x2, y2), float(score), self.embed(cand, kpss[i])))
            if out:
                return out
        return []


# --------------------------------------------------------------------------- #
# Reference gallery
# --------------------------------------------------------------------------- #

@dataclass
class Gallery:
    names: list[str]
    # Per-person (k_i, d) reference matrices and (d,) normalised centroids.
    refs: list[np.ndarray]
    centroids: np.ndarray

    def score(self, emb: np.ndarray) -> np.ndarray:
        """Similarity of one embedding to every person: the better of the
        best single reference and the person's centroid."""
        best_ref = np.array([float((r @ emb).max()) for r in self.refs])
        return np.maximum(best_ref, self.centroids @ emb)


def load_gallery(face_src: Path, engine: FaceEngine) -> Optional[Gallery]:
    person_dirs = sorted(d for d in face_src.iterdir() if d.is_dir() and not d.name.startswith("."))
    if not person_dirs:
        print(f"No person directories found in {face_src}")
        return None

    names, refs, centroids = [], [], []
    for person_dir in person_dirs:
        imgs = sorted(
            f for f in person_dir.rglob("*")
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )
        embs = []
        for img_path in imgs:
            img = read_image(img_path)
            if img is None:
                print(f"  WARNING: could not read {img_path}, skipping")
                continue
            faces = engine.faces(img, min_face=0, try_rotations=True)
            if not faces:
                print(f"  WARNING: no face detected in {img_path}, skipping")
                continue
            area = lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1])
            faces.sort(key=area, reverse=True)
            if len(faces) > 1 and area(faces[1]) > 0.5 * area(faces[0]):
                print(f"  WARNING: {img_path} has several similar-sized faces; "
                      f"using the largest. Crop it to one face for reliable results.")
            embs.append(faces[0][2])

        if not embs:
            print(f"  WARNING: no usable references for '{person_dir.name}', skipping")
            continue
        mat = np.stack(embs)
        c = mat.mean(axis=0)
        names.append(person_dir.name)
        refs.append(mat)
        centroids.append(c / np.linalg.norm(c))
        print(f"  Loaded {len(embs)} reference(s) for '{person_dir.name}'")

    if not names:
        return None

    gallery = Gallery(names, refs, np.stack(centroids))
    # Warn about references that look alike: these pairs are where mix-ups happen.
    sims = gallery.centroids @ gallery.centroids.T
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if sims[i, j] > 0.35:
                print(f"  NOTE: '{names[i]}' and '{names[j]}' references are similar "
                      f"({sims[i, j]:.2f}); add more reference photos to tell them apart.")
    return gallery


# --------------------------------------------------------------------------- #
# Sorting
# --------------------------------------------------------------------------- #

@dataclass
class Result:
    src: Path
    status: str                      # matched | unknown | no-face | unreadable
    people: dict[str, float] = field(default_factory=dict)  # person -> best score
    n_faces: int = 0
    dests: list[Path] = field(default_factory=list)


def classify(img_path: Path, engine: FaceEngine, gallery: Gallery, args) -> Result:
    img = read_image(img_path)
    if img is None:
        return Result(img_path, "unreadable")

    faces = engine.faces(img, min_face=args.min_face, try_rotations=args.try_rotations)
    faces = [f for f in faces if f[1] >= args.min_det_score]
    res = Result(img_path, "no-face", n_faces=len(faces))
    if not faces:
        return res

    for _, _, emb in faces:
        scores = gallery.score(emb)
        order = np.argsort(scores)[::-1]
        best = order[0]
        if scores[best] < args.threshold:
            continue
        # Ambiguity guard: if two people score almost the same for this face,
        # we can't tell them apart reliably, so don't claim it for either.
        if len(order) > 1 and scores[best] - scores[order[1]] < args.margin:
            continue
        name = gallery.names[best]
        res.people[name] = max(res.people.get(name, 0.0), float(scores[best]))

    res.status = "matched" if res.people else "unknown"
    return res


def unique_dest(dest_dir: Path, name: str, reserved: set[Path]) -> Path:
    dest = dest_dir / name
    while dest.exists() or dest in reserved:
        p = Path(name)
        dest = dest_dir / f"{p.stem}_{uuid.uuid4().hex[:8]}{p.suffix}"
    reserved.add(dest)
    return dest


def place(res: Result, args, reserved: set[Path]) -> None:
    """Decide destinations and (unless dry-run) move/copy the file."""
    cleaned, unmatched = Path(args.cleaned_data), Path(args.unmatched_data)
    if res.status == "matched":
        ranked = sorted(res.people, key=res.people.get, reverse=True)
        if args.layout == "flat":
            dirs = [cleaned]
        elif args.multi == "copy":
            dirs = [cleaned / p for p in ranked]
        elif args.multi == "group" and len(ranked) > 1:
            dirs = [cleaned / "_group"]
        else:
            dirs = [cleaned / ranked[0]]
    else:
        dirs = [unmatched / res.status] if args.layout == "person" else [unmatched]

    res.dests = [unique_dest(d, res.src.name, reserved) for d in dirs]
    if args.dry_run:
        return
    for d in res.dests:
        d.parent.mkdir(parents=True, exist_ok=True)
    # Copy to all but the last destination, then move (or copy) to the last.
    for d in res.dests[:-1]:
        shutil.copy2(res.src, d)
    if args.copy:
        shutil.copy2(res.src, res.dests[-1])
    else:
        shutil.move(str(res.src), str(res.dests[-1]))


def write_report(path: Path, results: list[Result]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "status", "people", "best_score", "faces", "destinations"])
        for r in results:
            ranked = sorted(r.people.items(), key=lambda kv: kv[1], reverse=True)
            w.writerow([
                str(r.src), r.status,
                ";".join(f"{n}:{s:.3f}" for n, s in ranked),
                f"{ranked[0][1]:.3f}" if ranked else "",
                r.n_faces,
                ";".join(str(d) for d in r.dests),
            ])


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main() -> None:
    p = argparse.ArgumentParser(description="Sort images by face recognition against reference faces.")
    p.add_argument("--face-src", default="face-src", help="Reference faces: face-src/{name}/*.jpg")
    p.add_argument("--raw-data", default="raw-data", help="Directory with images to sort")
    p.add_argument("--cleaned-data", default="cleaned-data", help="Where matched images go")
    p.add_argument("--unmatched-data", default="unmatched-data", help="Where non-matching images go")
    p.add_argument("--model", default="antelopev2", choices=MODEL_CHOICES,
                   help="InsightFace model pack (default: antelopev2, ResNet-100 recogniser)")
    p.add_argument("--threshold", type=float, default=0.4,
                   help="Cosine similarity needed to count as a match (default: 0.4)")
    p.add_argument("--margin", type=float, default=0.05,
                   help="Required lead of the best person over the runner-up for a face (default: 0.05)")
    p.add_argument("--min-face", type=int, default=40,
                   help="Ignore faces smaller than this many pixels (default: 40)")
    p.add_argument("--min-det-score", type=float, default=0.6,
                   help="Ignore detections below this confidence (default: 0.6)")
    p.add_argument("--det-size", type=int, default=0,
                   help="Detection resolution; 0 = auto multi-scale 128+640 (default: 0)")
    p.add_argument("--no-flip-tta", dest="flip_tta", action="store_false",
                   help="Disable averaging embeddings with the mirrored face (faster, slightly less accurate)")
    p.add_argument("--try-rotations", action="store_true",
                   help="If no face is found, retry with the image rotated 90/180/270 degrees")
    p.add_argument("--layout", choices=["person", "flat"], default="person",
                   help="person: cleaned-data/{name}/ and unmatched-data/{reason}/; flat: old single folders")
    p.add_argument("--multi", choices=["best", "copy", "group"], default="best",
                   help="Images with several known people: best-scoring person's folder, "
                        "a copy in each person's folder, or cleaned-data/_group/ (default: best)")
    p.add_argument("--copy", action="store_true", help="Copy files instead of moving them")
    p.add_argument("--dry-run", action="store_true", help="Don't touch any files; just print and write the report")
    p.add_argument("--report", default="sort-report.csv", help="CSV report path ('' to disable)")
    p.add_argument("--gpu", type=int, default=-1,
                   help="CUDA device index; -1 = auto (CoreML on Apple silicon, else CPU)")
    args = p.parse_args()

    face_src, raw_data = Path(args.face_src), Path(args.raw_data)
    if not face_src.is_dir():
        sys.exit(f"Error: face-src directory '{face_src}' does not exist.")
    if not raw_data.is_dir():
        sys.exit(f"Error: raw-data directory '{raw_data}' does not exist.")

    print(f"Initializing InsightFace model '{args.model}' "
          f"(det_size={'auto' if args.det_size <= 0 else args.det_size}, flip_tta={args.flip_tta})...")
    engine = FaceEngine(args.model, args.det_size, 0.5, args.gpu, args.flip_tta)

    print(f"\nLoading reference faces from {face_src}/...")
    gallery = load_gallery(face_src, engine)
    if gallery is None:
        sys.exit("Error: no reference embeddings could be loaded. Exiting.")
    print(f"Gallery: {len(gallery.names)} people, {sum(len(r) for r in gallery.refs)} references\n")

    image_paths = sorted(
        f for f in raw_data.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        print(f"No images found in {raw_data}/")
        return

    mode = "DRY RUN" if args.dry_run else ("copy" if args.copy else "move")
    print(f"Processing {len(image_paths)} images (threshold={args.threshold}, margin={args.margin}, {mode})...")
    results: list[Result] = []
    reserved: set[Path] = set()
    total = len(image_paths)
    for idx, img_path in enumerate(image_paths, 1):
        res = classify(img_path, engine, gallery, args)
        place(res, args, reserved)
        results.append(res)
        who = ", ".join(f"{n} {s:.2f}" for n, s in sorted(res.people.items(), key=lambda kv: -kv[1]))
        dest = ", ".join(str(d) for d in res.dests)
        print(f"  [{idx}/{total}] {res.status:10s} {img_path.name}" + (f"  ({who})" if who else "") + f" -> {dest}")

    if args.report:
        write_report(Path(args.report), results)

    counts: dict[str, int] = {}
    per_person: dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
        for n in r.people:
            per_person[n] = per_person.get(n, 0) + 1
    print(f"\nDone{' (dry run, nothing moved)' if args.dry_run else ''}. "
          + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    if per_person:
        print("Per person: " + ", ".join(f"{n}: {c}" for n, c in sorted(per_person.items())))
    if args.report:
        print(f"Report written to {args.report}")


if __name__ == "__main__":
    main()
