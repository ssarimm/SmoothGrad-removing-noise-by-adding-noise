"""
SmoothGrad Implementation - FCV Project (22k-4299)
Muhammad Sarim Shah

Run:
    python main.py --image samples/dog.jpg --model vgg16 --samples 50
    python main.py --url <image_url> --model resnet50
"""

import argparse
import os

from model_loader import load_model, load_image_from_path, load_image_from_url
from saliency import vanilla_saliency, smooth_grad
from visualize import show_comparison, show_overlay
from labels import get_label


def parse_args():
    parser = argparse.ArgumentParser(description="SmoothGrad Visualizer")

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Path to a local image file")
    group.add_argument("--url",   type=str, help="URL of an image")

    parser.add_argument("--model",   type=str, default="vgg16",
                        choices=["vgg16", "resnet50"], help="Pre-trained model to use")
    parser.add_argument("--samples", type=int, default=50,
                        help="Number of noisy samples for SmoothGrad (more = cleaner but slower)")
    parser.add_argument("--noise",   type=float, default=0.15,
                        help="Noise level as fraction of input range (default: 0.15)")
    parser.add_argument("--save",    type=str, default="outputs",
                        help="Folder to save output figures")
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"\nLoading model: {args.model}")
    model = load_model(args.model)

    print("Loading image...")
    if args.image:
        input_tensor, original_img = load_image_from_path(args.image)
        img_name = os.path.splitext(os.path.basename(args.image))[0]
    else:
        input_tensor, original_img = load_image_from_url(args.url)
        img_name = "url_image"

    print("Computing Vanilla Saliency...")
    vanilla_map, target_class = vanilla_saliency(model, input_tensor)

    print(f"Computing SmoothGrad with {args.samples} samples...")
    smooth_map, _ = smooth_grad(model, input_tensor,
                                target_class=target_class,
                                n_samples=args.samples,
                                noise_level=args.noise)

    class_name = get_label(target_class)
    print(f"Predicted class: {class_name} (index {target_class})")

    save_path = os.path.join(args.save, f"{img_name}_{args.model}_comparison.png")
    show_comparison(original_img, vanilla_map, smooth_map,
                    target_class, class_name, save_path=save_path)

    overlay_path = os.path.join(args.save, f"{img_name}_{args.model}_overlay.png")
    show_overlay(original_img, smooth_map,
                 title=f"SmoothGrad Overlay - {class_name}",
                 save_path=overlay_path)


if __name__ == "__main__":
    main()
