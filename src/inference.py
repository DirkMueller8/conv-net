"""Part 2 core: load a validated model once and recognise new images.

Used by predict.py (command line) and app.py (web demo).

    from inference import SignRecognizer
    rec = SignRecognizer()                    # checkpoints/signnet_track.pt
    result = rec.predict(PIL.Image.open("my_sign.jpg"))
"""
import time
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from config import CFG
from models import gradcam_layer, load_checkpoint

# Below this top-1 probability the recogniser answers "not sure". Training with label smoothing
# (0.1) keeps even clear-cut answers at ~0.9-0.98 rather than 1.0, so the threshold must stay
# well below that.
DEFAULT_THRESHOLD = 0.5


@dataclass
class Prediction:
    label: str
    class_id: int
    confidence: float
    top: list            # [(class name, probability), ...] best first
    known: bool          # False if confidence < threshold ("not a sign I know")
    ms: float            # inference time in milliseconds


class SignRecognizer:
    def __init__(self, run="signnet_track", device=None, threshold=DEFAULT_THRESHOLD):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.ckpt = load_checkpoint(CFG.ckpt_dir / f"{run}.pt", self.device)
        self.names = self.ckpt["class_names"]
        self.size = self.ckpt["img_size"]
        self.threshold = threshold
        self.mean = torch.tensor(self.ckpt["mean"], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(self.ckpt["std"], device=self.device).view(1, 3, 1, 1)

    def preprocess(self, img: Image.Image) -> torch.Tensor:
        """PIL image -> normalised [1,3,H,W] tensor, exactly as during training."""
        img = img.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).unsqueeze(0)
        x = x.to(self.device).float() / 255
        return (x - self.mean) / self.std

    @torch.no_grad()
    def predict(self, img: Image.Image, k=5) -> Prediction:
        x = self.preprocess(img)
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        probs = self.model(x).float().softmax(1)[0]
        if self.device == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        p, i = probs.topk(k)
        top = [(self.names[c], float(q)) for q, c in zip(p.tolist(), i.tolist())]
        cid = int(i[0])
        return Prediction(self.names[cid], cid, float(p[0]), top, float(p[0]) >= self.threshold, ms)

    def gradcam(self, img: Image.Image, class_id: int) -> np.ndarray:
        """RGB uint8 overlay showing which pixels drove the decision for `class_id`."""
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        x = self.preprocess(img)
        layer = gradcam_layer(self.model, self.ckpt["model_name"])
        with GradCAM(model=self.model, target_layers=[layer]) as cam:
            heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(class_id)])[0]
        rgb = np.asarray(img.convert("RGB").resize((self.size, self.size)), dtype=np.float32) / 255
        overlay = show_cam_on_image(rgb, heat, use_rgb=True, image_weight=0.55)
        return np.asarray(Image.fromarray(overlay).resize((240, 240), Image.Resampling.NEAREST))
