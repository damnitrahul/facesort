# facesort

Sort images by face recognition. Drop photos into `raw-data/`, provide reference faces in `face-src/`, and the script moves every image containing a known face into `cleaned-data/`. Non-matching images are moved to `unmatched-data/`.

Uses [InsightFace](https://github.com/deepinsight/insightface) (ArcFace / buffalo_l) for detection and 512-d embedding comparison.

## Prerequisites

- Python 3.9+
- pip

## Setup

```bash
git clone <repo-url> facesort
cd facesort

python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

On the first run the InsightFace `buffalo_l` model (~280 MB) is downloaded automatically to `~/.insightface/models/`.

## Directory structure

```
facesort/
├── face-src/          # Reference faces (you provide these)
│   ├── alice/
│   │   ├── 1.jpg
│   │   └── 2.jpg      # Multiple refs per person supported
│   ├── bob/
│   │   └── 1.jpg
│   └── ...
├── raw-data/          # Images to sort (flat or nested)
├── cleaned-data/      # Matched images end up here (flat)
├── unmatched-data/    # Non-matching images end up here (flat)
├── sort_faces.py
└── requirements.txt
```

## Adding reference faces

Create a subfolder under `face-src/` for each person, named however you like. Put one or more clear photos of that person's face inside. The script picks the largest face in each reference image, so group shots work as long as the target person's face is the most prominent.

```bash
mkdir -p face-src/alice
cp ~/photos/alice_portrait.jpg face-src/alice/1.jpg
```

## Usage

```bash
source .venv/bin/activate

# Run with defaults
python sort_faces.py

# Custom threshold (lower = more lenient, higher = stricter)
python sort_faces.py --threshold 0.35

# All options
python sort_faces.py \
  --face-src face-src \
  --raw-data raw-data \
  --cleaned-data cleaned-data \
  --unmatched-data unmatched-data \
  --threshold 0.4 \
  --det-size 640 \
  --gpu -1
```

## Options

| Flag | Default | Description |
|---|---|---|
| `--face-src` | `face-src` | Directory with reference face folders |
| `--raw-data` | `raw-data` | Directory containing images to process |
| `--cleaned-data` | `cleaned-data` | Destination for matched images |
| `--unmatched-data` | `unmatched-data` | Destination for non-matching images |
| `--threshold` | `0.4` | Cosine similarity threshold (0-1) |
| `--det-size` | `640` | Face detection resolution in pixels |
| `--gpu` | `-1` | GPU device index; `-1` for CPU |

## Supported formats

JPG, JPEG, PNG, WebP, BMP, TIFF, HEIC, HEIF.

## How it works

1. Loads every image in `face-src/{name}/`, detects the dominant face, and extracts a 512-dimensional ArcFace embedding.
2. Stacks all reference embeddings into a single NumPy matrix for vectorized comparison.
3. Recursively scans `raw-data/` for images. For each image, detects all faces and computes cosine similarity against the reference matrix.
4. If any face in the image exceeds the similarity threshold against any reference, the image is moved to `cleaned-data/`. Otherwise it is moved to `unmatched-data/`.

## Tips

- **Threshold tuning**: Start with `0.4`. If you get false positives, raise to `0.45`-`0.5`. If you're missing matches, lower to `0.3`-`0.35`.
- **Multiple references**: Adding 2-3 reference photos per person (different angles/lighting) improves recall.
- **GPU acceleration**: Install `onnxruntime-gpu` instead of `onnxruntime` and pass `--gpu 0` to use CUDA.
