"""
Downloads 3 sample images and runs the full pipeline on each,
saving comparison figures to outputs/.
"""

import os
import matplotlib
matplotlib.use("Agg")  # no display needed, just save to file

from model_loader import load_model, load_image_from_path
from saliency import vanilla_saliency, smooth_grad
from visualize import show_comparison, show_overlay
from labels import get_label

SAMPLES = [
    {"name": "dog",      "path": "samples/dog.jpg"},
    {"name": "cat",      "path": "samples/cat.jpg"},
    {"name": "elephant", "path": "samples/elephant.jpg"},
]

N_SAMPLES  = 50
NOISE      = 0.15
BATCH_SIZE = 10
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("samples", exist_ok=True)


def run(model, model_name, sample):
    name = sample["name"]
    print(f"\n  [{model_name}] {name}")

    input_tensor, original_img = load_image_from_path(sample["path"])

    print(f"    vanilla saliency...", end=" ", flush=True)
    vanilla_map, cls = vanilla_saliency(model, input_tensor)
    print("done")

    print(f"    smoothgrad (n={N_SAMPLES}, batch={BATCH_SIZE})...", end=" ", flush=True)
    smooth_map, _ = smooth_grad(model, input_tensor,
                                target_class=cls,
                                n_samples=N_SAMPLES,
                                noise_level=NOISE,
                                batch_size=BATCH_SIZE)
    print("done")

    class_name = get_label(cls)
    print(f"    predicted: {class_name} (class {cls})")

    comp_path    = os.path.join(OUTPUT_DIR, f"{name}_{model_name}_comparison.png")
    overlay_path = os.path.join(OUTPUT_DIR, f"{name}_{model_name}_overlay.png")

    show_comparison(original_img, vanilla_map, smooth_map, cls, class_name,
                    save_path=comp_path)
    show_overlay(original_img, smooth_map,
                 title=f"SmoothGrad Overlay — {class_name} ({model_name})",
                 save_path=overlay_path)


if __name__ == "__main__":
    for model_name in ["vgg16", "resnet50"]:
        print(f"\nLoading {model_name}...")
        model = load_model(model_name)
        for sample in SAMPLES:
            run(model, model_name, sample)

    print(f"\nAll done. Figures saved to {OUTPUT_DIR}/")
