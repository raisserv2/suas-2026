"""
visualize_bboxes.py
-------------------
Quick visualizer: reads a COCO annotations file and draws bounding boxes
(with class labels) on top of each image. Saves overlays side-by-side or
in a grid, or opens them interactively.

Run:
    python visualize_bboxes.py --coco output/coco_annotations.json
    python visualize_bboxes.py --coco output/coco_annotations.json --n 12 --grid
    python visualize_bboxes.py --coco output/coco_annotations.json --out_dir viz/

Pure matplotlib + PIL; no heavy deps.
"""

import argparse
import json
import os
import random

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image


# Class id -> (label, color). Matches generate_dataset_v6.py's COCO_CATEGORY_IDS.
CLASS_STYLE = {
    1: ("tent",      "#ff4444"),
    2: ("mannequin", "#44ff44"),
}
# Any other id -> grey (shouldn't happen with current pipeline but safe fallback)
DEFAULT_STYLE = ("other", "#cccccc")


def load_coco(coco_path):
    with open(coco_path, "r") as f:
        data = json.load(f)

    # Build index: image_id -> image dict, image_id -> list of annotations
    imgs_by_id = {img["id"]: img for img in data.get("images", [])}
    anns_by_image = {}
    for ann in data.get("annotations", []):
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    return data, imgs_by_id, anns_by_image


def resolve_image_path(coco_dir, file_name):
    """COCO 'file_name' is usually relative to the coco.json's directory."""
    candidate = os.path.join(coco_dir, file_name)
    if os.path.isfile(candidate):
        return candidate
    # Try prefix 'images/'
    candidate = os.path.join(coco_dir, "images", os.path.basename(file_name))
    if os.path.isfile(candidate):
        return candidate
    return None


def draw_one(ax, img_path, anns, show_labels=True):
    img = Image.open(img_path)
    ax.imshow(img)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(os.path.basename(img_path), fontsize=8)

    for ann in anns:
        x, y, w, h = ann["bbox"]
        cid = ann.get("category_id", 0)
        label, color = CLASS_STYLE.get(cid, DEFAULT_STYLE)
        rect = patches.Rectangle(
            (x, y), w, h, linewidth=2, edgecolor=color, facecolor="none",
        )
        ax.add_patch(rect)
        if show_labels:
            ax.text(
                x, max(0, y - 4), label,
                fontsize=7, color="white",
                bbox=dict(facecolor=color, alpha=0.85, pad=1, edgecolor="none"),
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True,
                    help="Path to coco_annotations.json")
    ap.add_argument("--n", type=int, default=8,
                    help="Number of images to visualize")
    ap.add_argument("--grid", action="store_true",
                    help="Show N images in a grid instead of one-by-one")
    ap.add_argument("--out_dir", type=str, default=None,
                    help="If set, save overlays here instead of showing interactively")
    ap.add_argument("--random", action="store_true",
                    help="Pick random images rather than the first N")
    ap.add_argument("--only_with_targets", action="store_true",
                    help="Skip images that have no tent/mannequin annotations")
    args = ap.parse_args()

    data, imgs_by_id, anns_by_image = load_coco(args.coco)
    coco_dir = os.path.dirname(os.path.abspath(args.coco))

    image_ids = list(imgs_by_id.keys())

    if args.only_with_targets:
        image_ids = [
            iid for iid in image_ids
            if any(a["category_id"] in CLASS_STYLE
                   for a in anns_by_image.get(iid, []))
        ]

    if args.random:
        random.shuffle(image_ids)

    image_ids = image_ids[:args.n]

    if not image_ids:
        print("No images matched the filters.")
        return

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)

    if args.grid:
        cols = min(4, len(image_ids))
        rows = (len(image_ids) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 3.2))
        if rows * cols == 1:
            axes = [axes]
        else:
            axes = axes.flatten() if hasattr(axes, "flatten") else axes

        for ax, iid in zip(axes, image_ids):
            img_info = imgs_by_id[iid]
            img_path = resolve_image_path(coco_dir, img_info["file_name"])
            if img_path is None:
                ax.set_title(f"missing: {img_info['file_name']}", fontsize=7)
                ax.axis("off")
                continue
            draw_one(ax, img_path, anns_by_image.get(iid, []))

        # Hide any unused axes
        for ax in list(axes)[len(image_ids):]:
            ax.axis("off")

        plt.tight_layout()
        if args.out_dir:
            out = os.path.join(args.out_dir, "grid.png")
            plt.savefig(out, dpi=120, bbox_inches="tight")
            print(f"saved: {out}")
        else:
            plt.show()
        return

    # One image per figure
    for iid in image_ids:
        img_info = imgs_by_id[iid]
        img_path = resolve_image_path(coco_dir, img_info["file_name"])
        if img_path is None:
            print(f"missing: {img_info['file_name']}")
            continue

        fig, ax = plt.subplots(figsize=(12, 7))
        draw_one(ax, img_path, anns_by_image.get(iid, []))
        plt.tight_layout()

        if args.out_dir:
            stem = os.path.splitext(os.path.basename(img_info["file_name"]))[0]
            out = os.path.join(args.out_dir, f"{stem}_bbox.png")
            plt.savefig(out, dpi=120, bbox_inches="tight")
            plt.close(fig)
            print(f"saved: {out}")
        else:
            plt.show()


if __name__ == "__main__":
    main()