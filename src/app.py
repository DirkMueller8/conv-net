"""Part 2: interactive web demo. Upload, paste or take a photo, crop to the sign, see the answer.

    python src/app.py                    # then open http://127.0.0.1:7860
    python src/app.py --run resnet18_track
"""
import argparse

import gradio as gr

from config import ROOT
from inference import DEFAULT_THRESHOLD, SignRecognizer

EXAMPLES_DIR = ROOT / "examples"


def build_ui(rec: SignRecognizer):
    def recognise(editor_value, threshold):
        img = (editor_value or {}).get("composite")
        if img is None:
            return None, None, "Upload a photo and crop it to the sign."
        rec.threshold = threshold
        r = rec.predict(img)
        heat = rec.gradcam(img, r.class_id)
        if r.known:
            verdict = f"### {r.label}\n**{r.confidence:.1%}** confident"
        else:
            verdict = (f"### Not a sign I know\nBest guess *{r.label}* at only {r.confidence:.1%}, "
                       f"below the {threshold:.0%} threshold.")
        verdict += f"\n\nInference: {r.ms:.1f} ms on {rec.device.upper()}"
        return {n: p for n, p in r.top}, heat, verdict

    with gr.Blocks(title="Traffic sign CNN") as demo:
        gr.Markdown("# Traffic sign recognition with a CNN\n"
                    "Upload, paste or take a photo, **crop it to the sign** (crop tool on the left), "
                    "then press *Recognise*.")
        with gr.Row():
            with gr.Column(scale=3):
                editor = gr.ImageEditor(type="pil", image_mode="RGB", label="Your image",
                                        transforms=("crop",), brush=False, eraser=False, layers=False,
                                        sources=("upload", "webcam", "clipboard"), height=420)
                threshold = gr.Slider(0.1, 0.9, value=rec.threshold, step=0.05,
                                      label="Confidence threshold for 'not a sign I know'")
                btn = gr.Button("Recognise", variant="primary")
            with gr.Column(scale=2):
                verdict = gr.Markdown()
                label = gr.Label(num_top_classes=5, label="Top 5")
                heat = gr.Image(label="Grad-CAM: where the network looked", height=260)
        btn.click(recognise, [editor, threshold], [label, heat, verdict])
        examples = sorted(str(p) for p in EXAMPLES_DIR.glob("*") if p.suffix.lower() in {".png", ".jpg"})
        if examples:
            gr.Examples(examples, inputs=editor, label="Examples")
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="signnet_track")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = ap.parse_args()
    build_ui(SignRecognizer(args.run, threshold=args.threshold)).launch(inbrowser=True)


if __name__ == "__main__":
    main()
