# facesort

Sort images by face recognition. Drop photos into `raw-data/`, provide reference faces in `face-src/`, and the script moves every image containing a known face into a per-person folder under `cleaned-data/`. Non-matching images are moved to `unmatched-data/`.

Uses [InsightFace](https://github.com/deepinsight/insightface) 2.x (SCRFD detection + ArcFace ResNet-100 / antelopev2 by default) for 512-d embedding comparison.

## Prerequisites

- Python 3.10+ (InsightFace 2.x requirement; tested on 3.12 — `brew install python@3.12`)
- pip

## Setup

```bash
git clone <repo-url> facesort
cd facesort

python3.12 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

On the first run the selected model pack is downloaded automatically to `~/.insightface/models/` (antelopev2 ≈ 340 MB). The script also fixes antelopev2's nested-folder zip layout for you. On Apple silicon, ONNX Runtime's CoreML provider is used automatically.

## Directory structure

```
facesort/
├── face-src/              # Reference faces (you provide these)
│   ├── alice/
│   │   ├── 1.jpg
│   │   └── 2.jpg          # Multiple refs per person strongly recommended
│   └── bob/1.jpg
├── raw-data/              # Images to sort (flat or nested)
├── cleaned-data/          # Matched images, one folder per person
│   ├── alice/
│   └── bob/
├── unmatched-data/
│   ├── unknown/           # Faces found, but nobody you know
│   ├── no-face/           # No usable face detected
│   └── unreadable/        # Corrupt / undecodable files
├── sort-report.csv        # Per-file result, matched people and scores
├── sort_faces.py
└── requirements.txt
```

## Adding reference faces

Create a subfolder under `face-src/` for each person and put one or more clear photos of that person inside. The largest face in each reference image is used (the script warns when several faces are similarly sized). 3–5 photos per person with different angles, lighting and ages give much better recall than one.

## Usage

```bash
source .venv/bin/activate

# Preview what would happen, without touching files
python sort_faces.py --dry-run

# Sort (moves files)
python sort_faces.py

# Keep the originals, copy group photos into every matched person's folder
python sort_faces.py --copy --multi copy

# Old behaviour: everything matched in one flat folder, buffalo_l model
python sort_faces.py --layout flat --model buffalo_l
```

## Options

| Flag | Default | Description |
|---|---|---|
| `--face-src` | `face-src` | Directory with reference face folders |
| `--raw-data` | `raw-data` | Directory containing images to process |
| `--cleaned-data` | `cleaned-data` | Destination for matched images |
| `--unmatched-data` | `unmatched-data` | Destination for non-matching images |
| `--model` | `antelopev2` | Model pack: `antelopev2` (ResNet-100 @ Glint360K), `buffalo_l`, `raccoon_l`, `buffalo_s`, `raccoon_s` |
| `--threshold` | `0.4` | Cosine similarity needed for a match |
| `--margin` | `0.05` | A face must beat the runner-up person by this much, else it's treated as ambiguous |
| `--min-face` | `40` | Ignore faces smaller than this (px) — tiny background faces cause false matches |
| `--min-det-score` | `0.6` | Ignore low-confidence detections |
| `--det-size` | `0` | Detection resolution; `0` = auto multi-scale (128 + 640) |
| `--no-flip-tta` | off | Disable mirrored-face embedding averaging (faster, slightly less robust) |
| `--try-rotations` | off | Retry sideways/upside-down images when no face is found |
| `--layout` | `person` | `person` = per-person / per-reason folders; `flat` = old single folders |
| `--multi` | `best` | Group photos: `best` person's folder, `copy` into each person's folder, or `group` → `cleaned-data/_group/` |
| `--copy` | off | Copy instead of move |
| `--dry-run` | off | Don't touch files; print and write the report only |
| `--report` | `sort-report.csv` | CSV report path (`''` to disable) |
| `--gpu` | `-1` | CUDA device index (needs `onnxruntime-gpu`); `-1` = auto (CoreML on Mac, else CPU) |

## Supported formats

JPG, JPEG, PNG, WebP, BMP, TIFF, HEIC, HEIF. EXIF orientation is honoured.

## How it works

1. For each person in `face-src/`, detects the dominant face in every reference photo and computes an embedding (averaged with the mirrored face). Each person keeps all reference embeddings plus their normalised centroid.
2. Scans `raw-data/` recursively. For every detected face that is large and confident enough, the score for a person is the best of (closest single reference, centroid similarity).
3. A face is assigned to the top person only if the score is ≥ `--threshold` **and** beats the runner-up by `--margin`.
4. Images with at least one assigned face go to `cleaned-data/{person}/`; others go to `unmatched-data/{unknown,no-face,unreadable}/`. Every decision is logged in `sort-report.csv`.

## Tips

- **Run `--dry-run` first** and check `sort-report.csv`: the `best_score` column shows how close calls were.
- **Threshold tuning**: false positives → raise to `0.45`–`0.5`; missed matches → lower to `0.3`–`0.35`, or better, add more reference photos.
- **Look-alike relatives**: the script prints a NOTE when two people's references are similar; add more varied references for both and consider raising `--margin`.
- **Model licence**: InsightFace's pretrained models are for non-commercial use only.
