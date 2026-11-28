# conv-net: traffic sign CNN + LinkedIn article

Learning project: CNN image recognition on GTSRB (43 German traffic-sign classes) with PyTorch on an
RTX 4070 / Windows 11. The end product is a LinkedIn article (`article/linkedin_article.md`) that is
built incrementally alongside the code. The author is an informed layman: explain concepts plainly.

## Environment
- Python 3.12 venv in `.venv` (system default is 3.14, don't use it). Run scripts as
  `.\.venv\Scripts\python src\<script>.py` from the project root.
- PyTorch CUDA wheel from `https://download.pytorch.org/whl/cu130`, then `pip install -r requirements.txt`.
- Windows: every script using DataLoader workers needs the `if __name__ == "__main__":` guard.
  Don't use `torch.compile`.

## Pipeline
- Part 1 (train/validate): `explore.py` → `train.py [--model signnet|resnet18] [--split track|random]`
  → `plot_training.py` → `evaluate.py --run <run>` → `explain.py --run <run>`
- Part 2 (new images): `inference.py` (SignRecognizer, shared) → `predict.py`, `app.py` (Gradio),
  `real_world.py` (own photos in `my_photos/` scored against `labels.csv`), `open_set.py` (CIFAR-10 "cat" test)
- Run names are `<model>_<split>`; checkpoints, histories and summaries live in `checkpoints/`.
- All hyperparameters live in `src/config.py`. Figures go to `article/figures/` via `style.save()`.

## Rules that matter
- Validation must split by **track** (30 frames of one physical sign), never at random; that's the leak
  the article is about.
- No horizontal flips in augmentation (it swaps left/right signs).
- The test set is only for final reporting, never for model selection.
- Label smoothing keeps confidences around 0.9–0.98, so the "not sure" threshold (default 0.5) must stay well below that.
- `my_photos/labels.csv`: `class_id` -1 = sign not among the 43 GTSRB classes. The labels have been verified by the author.

## Article
- Only use numbers measured in this repo; mark open parts `[TBD]`. Re-check claims against the JSON
  outputs in `checkpoints/` before writing them.
- Keep claims modest (e.g. "at the level of the 2011 winner", not "beat it"; our training set is smaller).
- Figure style: white background, fixed palette from `style.py`, direct labels, one claim per title.

## Git
- Remote: github.com/DirkMueller8/conv-net (**public**). Branch `main`.
- Never commit images (`*.png`, `*.jpg`, …), `data/`, `runs/` or `checkpoints/*.pt`; `.gitignore` enforces this.
  Own photos stay local; only `my_photos/labels.csv` is committed.
- Commit or push only when asked.