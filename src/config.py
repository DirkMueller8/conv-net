"""Central configuration: paths, hyperparameters and the 43 GTSRB class names.

Everything tunable lives here so experiments are reproducible and easy to compare.
"""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    # --- paths -------------------------------------------------------------
    data_dir: Path = ROOT / "data"
    ckpt_dir: Path = ROOT / "checkpoints"
    runs_dir: Path = ROOT / "runs"            # TensorBoard logs
    fig_dir: Path = ROOT / "article" / "figures"

    # --- data --------------------------------------------------------------
    img_size: int = 48                        # every image is resized to img_size x img_size
    val_fraction: float = 0.10                # share of *tracks* held out for validation
    num_workers: int = 4                      # DataLoader worker processes
    seed: int = 42

    # --- training ----------------------------------------------------------
    batch_size: int = 256
    epochs: int = 25
    lr: dict = field(default_factory=lambda: {"signnet": 3e-3, "resnet18": 1e-3})
    weight_decay: float = 5e-4
    label_smoothing: float = 0.1
    patience: int = 8                         # early stopping: epochs without val improvement


CFG = Config()

# Official GTSRB class ids 0..42
CLASS_NAMES = [
    "Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60",
    "Speed limit 70", "Speed limit 80", "End of speed limit 80", "Speed limit 100",
    "Speed limit 120", "No passing", "No passing for trucks", "Right-of-way at next intersection",
    "Priority road", "Yield", "Stop", "No vehicles",
    "Trucks prohibited", "No entry", "General caution", "Dangerous curve left",
    "Dangerous curve right", "Double curve", "Bumpy road", "Slippery road",
    "Road narrows on the right", "Road work", "Traffic signals", "Pedestrians",
    "Children crossing", "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End of all limits", "Turn right ahead", "Turn left ahead", "Ahead only",
    "Go straight or right", "Go straight or left", "Keep right", "Keep left",
    "Roundabout mandatory", "End of no passing", "End of no passing for trucks",
]
NUM_CLASSES = len(CLASS_NAMES)
