# Teaching a CNN to read traffic signs

A hands-on convolutional neural network project in PyTorch, using an NVIDIA RTX 4070 on Windows 11.
The dataset is the public **German Traffic Sign Recognition Benchmark (GTSRB)**: 43 classes of real-world photos.

| Model | Params | Train time | Test accuracy |
|---|---|---|---|
| SignNet (from scratch) | 1.48 M | 1.9 min | **99.49%** |
| ResNet-18 (ImageNet, fine-tuned) | 11.2 M | 4.1 min | 98.94% |
| *Human benchmark (2011)* | | | *98.84%* |

* **Part 1 – Training:** a compact CNN built from scratch compared with a fine-tuned ResNet-18,
  an honest track-based validation split, mixed-precision GPU training, evaluation, robustness tests, Grad-CAM.
* **Part 2 – Recognition:** classify new images from the command line or in a web app, with a Grad-CAM heatmap.

## How it works

```mermaid
---
config:
  flowchart:
    wrappingWidth: 340
    nodeSpacing: 40
    rankSpacing: 45
---
flowchart TD
    subgraph P1["<b>Part 1: Training and validation</b>"]
        direction TB
        A["<b>GTSRB download</b><br/>26.640 training / 12.630 test images, 43 classes"]
        A --> B["<b>explore.py</b><br/>resize to 48×48 px, cache as tensors"]
        B --> C["<b>Split by track</b><br/>all 30 frames of one physical sign stay together"]
        C -->|"90% of tracks"| D["<b>Training set</b><br/>augmentation: rotate, shift, brightness, blur<br/>(no horizontal flips)"]
        C -->|"10% of tracks"| E["<b>Validation set</b>"]
        D --> F["<b>train.py</b> on the GPU<br/>SignNet or ResNet-18 · AdamW · OneCycle · bf16"]
        E -.->|"checked after every epoch"| F
        F -->|"save when validation accuracy improves"| G[("<b>checkpoints/signnet_track.pt</b><br/>weights + normalisation + class names")]
        G --> H["<b>evaluate.py</b><br/>official test set, used once:<br/>accuracy, confusions, robustness"]
        G --> I["<b>explain.py</b><br/>feature maps, filters, Grad-CAM"]
    end

    subgraph P2["<b>Part 2: Recognising new images</b>"]
        direction TB
        V[("<b>validated model</b>")]
        J["<b>New image</b><br/>own photo · upload · webcam"]
        J --> K["<b>Prepare</b><br/>crop to the sign, resize to 48×48,<br/>normalise exactly as in training"]
        K --> L["<b>SignRecognizer</b> (inference.py)<br/>used by predict.py · app.py · real_world.py · open_set.py"]
        V --> L
        L --> M{"top-1 confidence<br/>≥ 50%?"}
        M -->|"yes"| N["<b>Sign name</b><br/>+ top-5 probabilities + Grad-CAM heatmap"]
        M -->|"no"| O["<b>'Not a sign I know'</b>"]
    end

    P1 ==>|"load"| P2
```

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Part 1: train and validate

| Step | Command | What it does |
|---|---|---|
| 0 | `python src/warmup_mnist.py` | MNIST warm-up, about 99% in 30 s |
| 1 | `python src/explore.py` | download + cache GTSRB, data figures |
| 2 | `python src/train.py` | train SignNet with the track split (about 2 min) |
| 2b | `python src/train.py --split random` | the leaky split, for comparison |
| 2c | `python src/train.py --model resnet18` | transfer learning |
| 3 | `python src/plot_training.py` | training curves + leak comparison |
| 4 | `python src/evaluate.py [--run resnet18_track]` | test metrics, mistakes, robustness |
| 5 | `python src/explain.py [--run resnet18_track]` | feature maps, filters, Grad-CAM |
| – | `tensorboard --logdir runs` | live training curves |

The first run downloads about 350 MB into `data/` and caches resized tensors for fast restarts.

> **What's in the repository:** the code and the generated result figures (`article/figures/`).
> Not included: datasets, model weights, app examples (`examples/`, recreated by `explore.py`) and my own street photos.
> `my_photos/` holds only `labels.csv`, the answer key for those photos. Put your own cropped sign photos there
> with a matching `labels.csv`.

## Part 2: recognise new images

```powershell
python src/predict.py examples            # or any folder / image files
python src/app.py                         # web app at http://127.0.0.1:7860
python src/real_world.py                  # score own photos in my_photos/ against labels.csv
python src/open_set.py                    # "is a cat a stop sign?": confidence threshold vs. unknown images
```

Images should be cropped to the sign with a small margin, like the training data. The web app has a crop tool.
Predictions below the confidence threshold (default 50%) are reported as "not a sign I know".

## Layout

```
src/config.py         hyperparameters, paths, class names
src/data.py           loading, caching, track-based split, augmentation
src/models.py         SignNet, ResNet-18, checkpoint loading
src/train.py          Part 1: training loop
src/evaluate.py       Part 1: test metrics, failure gallery, robustness
src/explain.py        feature maps, filters, Grad-CAM
src/inference.py      Part 2: SignRecognizer (shared by CLI and app)
src/predict.py        Part 2: command line
src/app.py            Part 2: Gradio web app
src/real_world.py     Part 2: own-photo scorecard
src/open_set.py       Part 2: unknown-image (open-set) experiment with CIFAR-10
src/explore.py, plot_training.py, style.py   figures for the article
examples/             sample test images for the app
article/figures/      result figures (regenerated by the scripts)
```
