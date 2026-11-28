"""Part 2: recognise traffic signs in new images from the command line.

    python src/predict.py my_photos/                    # every image in a folder
    python src/predict.py sign1.jpg sign2.png --top 3
    python src/predict.py my_photos/ --run resnet18_track --threshold 0.6

Works best on images cropped to the sign with a small margin, like the training data.
"""
import argparse
from pathlib import Path

from PIL import Image

from inference import DEFAULT_THRESHOLD, SignRecognizer

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".webp"}


def collect(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS)
        elif p.suffix.lower() in EXTS:
            yield p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="image files and/or folders")
    ap.add_argument("--run", default="signnet_track")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = ap.parse_args()

    rec = SignRecognizer(args.run, threshold=args.threshold)
    files = list(collect(args.paths))
    if not files:
        raise SystemExit("No images found.")
    width = max(len(f.name) for f in files)
    for f in files:
        r = rec.predict(Image.open(f), k=args.top)
        verdict = r.label if r.known else f"not sure (best guess: {r.label})"
        alts = ", ".join(f"{n} {p:.1%}" for n, p in r.top[1:])
        print(f"{f.name:<{width}}  {r.confidence:5.1%}  {verdict:<40}  | {alts}")


if __name__ == "__main__":
    main()
