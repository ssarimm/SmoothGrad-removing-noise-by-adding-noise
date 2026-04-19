import matplotlib.pyplot as plt
import numpy as np
import os


def normalize_map(saliency_map, percentile=99):
    # cap outlier pixels at the 99th percentile so they don't dominate the colorscale
    # (paper Section 3.1: "maps may end up almost entirely black" without this)
    cap = np.percentile(saliency_map, percentile)
    saliency_map = np.clip(saliency_map, 0, cap)
    vmin, vmax = saliency_map.min(), saliency_map.max()
    if vmax - vmin == 0:
        return saliency_map
    return (saliency_map - vmin) / (vmax - vmin)


def grad_times_image(saliency_map, original_img):
    # resize PIL image to 224x224, convert to grayscale [0,1], multiply with map
    # highlights important pixels only where the image has actual content
    img_arr = np.array(original_img.resize((224, 224))).astype(np.float32) / 255.0
    img_gray = img_arr.mean(axis=2)   # (224, 224)
    return saliency_map * img_gray


def show_comparison(original_img, vanilla_map, smooth_map, target_class,
                    class_name="", save_path=None):
    """
    4-panel plot: Original | Vanilla | SmoothGrad | SmoothGrad x Image
    The last panel is the paper's gradient-times-image technique (Section 3.1).
    """
    vanilla_norm  = normalize_map(vanilla_map)
    smooth_norm   = normalize_map(smooth_map)
    smooth_x_img  = normalize_map(grad_times_image(smooth_map, original_img))

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f"Predicted class: {class_name} (index {target_class})", fontsize=13)

    axes[0].imshow(original_img)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(vanilla_norm, cmap="hot")
    axes[1].set_title("Vanilla Saliency\n(noisy)")
    axes[1].axis("off")

    axes[2].imshow(smooth_norm, cmap="hot")
    axes[2].set_title("SmoothGrad\n(averaged, cleaner)")
    axes[2].axis("off")

    axes[3].imshow(smooth_x_img, cmap="hot")
    axes[3].set_title("SmoothGrad × Image\n(sharpest)")
    axes[3].axis("off")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {save_path}")

    plt.show()


def show_overlay(original_img, saliency_map, title="Saliency Overlay", save_path=None):
    saliency_norm = normalize_map(saliency_map)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(original_img, alpha=0.6)
    ax.imshow(saliency_norm, cmap="jet", alpha=0.4)
    ax.set_title(title)
    ax.axis("off")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()
