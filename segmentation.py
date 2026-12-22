"""Instance segmentation with a pretrained Mask R-CNN (torchvision)."""
import argparse
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)
from torchvision.transforms.functional import to_tensor


def load_model():
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn(weights=weights)
    model.eval()
    return model, weights.meta["categories"]


def segment(image, model, threshold=0.5):
    """image: PIL RGB image. Returns boxes, labels, scores, bool masks (N, H, W)."""
    with torch.no_grad():
        output = model([to_tensor(image)])[0]
    keep = output["scores"] > threshold
    return {
        "boxes": output["boxes"][keep],
        "labels": output["labels"][keep],
        "scores": output["scores"][keep],
        "masks": output["masks"][keep, 0] > 0.5,
    }


def draw(image, result, categories, alpha=0.5, seed=0):
    """Return a matplotlib Figure showing masks, boxes and labels."""
    arr = np.array(image)
    rng = np.random.default_rng(seed)
    colors = rng.integers(50, 255, size=(len(result["masks"]), 3))

    overlay = arr.astype(np.float32)
    for m, c in zip(result["masks"].numpy(), colors):
        overlay[m] = (1 - alpha) * overlay[m] + alpha * c

    height, width = arr.shape[:2]
    fig, ax = plt.subplots(figsize=(10, 10 * height / width))
    ax.imshow(overlay.astype(np.uint8))
    for box, label, score, c in zip(
        result["boxes"], result["labels"], result["scores"], colors
    ):
        x1, y1, x2, y2 = box.tolist()
        col = tuple(c / 255)
        ax.add_patch(
            patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=col, linewidth=2
            )
        )
        ax.text(
            x1, y1 - 4, f"{categories[label.item()]} {score:.2f}",
            color="white", fontsize=9,
            bbox=dict(facecolor=col, alpha=0.8, pad=1, edgecolor="none"),
        )
    ax.axis("off")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="path to an input image")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB")
    model, categories = load_model()
    result = segment(image, model, args.threshold)
    print(f"{len(result['scores'])} objects above {args.threshold}")

    fig = draw(image, result, categories)
    out = args.out or Path("outputs") / f"{args.image.stem}_seg.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=150)
    print("saved:", out)


if __name__ == "__main__":
    main()