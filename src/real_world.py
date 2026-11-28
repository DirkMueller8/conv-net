"""Part 2: test the validated model on my own street photos (my_photos/ + labels.csv).

    python src/real_world.py [--run signnet_track] [--threshold 0.5]

labels.csv columns: file, class_id (-1 = a sign that is not one of the 43 GTSRB classes), description.
Writes article/figures/40_my_photos.png and prints a scorecard.
"""
import argparse
import csv
import textwrap

from PIL import Image

from config import CLASS_NAMES, ROOT
from inference import DEFAULT_THRESHOLD, SignRecognizer
from style import BAD, GOOD, TEXT_2, plt, save

PHOTOS = ROOT / "my_photos"
AMBER, GREY = "#d28e05", "#9c9c9c"

# outcome -> (frame colour, symbol, text); the text carries the meaning, colour only reinforces it
OUTCOMES = {
    "correct": (GOOD, "✓", "correct"),
    "unsure_right": (AMBER, "?", "right, but unsure"),
    "wrong": (BAD, "✗", "wrong"),
    "rejected": (GREY, "○", "unknown sign, rejected"),
    "fooled": (BAD, "✗", "unknown sign, fooled"),
}


def classify(true_id, pred):
    if true_id >= 0:
        if pred.class_id != true_id:
            return "wrong"
        return "correct" if pred.known else "unsure_right"
    return "fooled" if pred.known else "rejected"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="signnet_track")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(PHOTOS / "labels.csv", encoding="utf-8")))
    rows.sort(key=lambda r: (int(r["class_id"]) < 0, r["file"]))  # known signs first
    rec = SignRecognizer(args.run, threshold=args.threshold)

    results = []
    for r in rows:
        img = Image.open(PHOTOS / r["file"]).convert("RGB")
        p = rec.predict(img)
        results.append((r, img, p, classify(int(r["class_id"]), p)))

    known = [x for x in results if int(x[0]["class_id"]) >= 0]
    unknown = [x for x in results if int(x[0]["class_id"]) < 0]
    count = lambda xs, *o: sum(x[3] in o for x in xs)  # noqa: E731
    print(f"Known GTSRB signs : {len(known)} | top-1 correct {count(known, 'correct', 'unsure_right')} "
          f"| correct & confident {count(known, 'correct')} | wrong {count(known, 'wrong')}")
    print(f"Unknown signs     : {len(unknown)} | rejected {count(unknown, 'rejected')} "
          f"| fooled (confident wrong answer) {count(unknown, 'fooled')}")
    for r, _, p, o in results:
        if o in ("fooled", "wrong", "unsure_right"):
            print(f"  {r['file']:<13} {r['description']:<45} -> {p.label} ({p.confidence:.0%}) [{o}]")

    cols = 9
    nrows = -(-len(results) // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(18, 2.75 * nrows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (r, img, p, o) in zip(axes.flat, results):
        colour, sym, text = OUTCOMES[o]
        ax.imshow(img)
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(colour)
            s.set_linewidth(4)
        said = f"{p.label} {p.confidence:.0%}" if p.known else f"not sure ({p.label} {p.confidence:.0%})"
        ax.set_title(f"{sym} {text}\n" + textwrap.fill(f"said: {said}", 26), fontsize=7.5,
                     loc="center", fontweight="normal", color=TEXT_2)
    ok = count(known, "correct") + count(unknown, "rejected")
    fig.suptitle(f"My own photos: {ok} of {len(results)} handled correctly. "
                 f"Known signs: {count(known, 'correct', 'unsure_right')}/{len(known)} named right. "
                 f"Signs it never learned: {count(unknown, 'rejected')}/{len(unknown)} rejected, "
                 f"{count(unknown, 'fooled')} fooled it", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save(fig, "40_my_photos.png")


if __name__ == "__main__":
    main()
