# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""Predict with a YOLOE elevator-button checkpoint and render GT-vs-prediction figures.

Text prompt: pass --data (or --names) and every floor name becomes a query class.
Visual prompt: pass --prompt-image with one cropped target button.
Both modes share --render grid, which saves a figure with GT in green and predictions in red.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "scripts/configs"
DEFAULT_DATA = {"text": CONFIGS / "yoloe-button-text216.yaml", "visual": CONFIGS / "yoloe-button.yaml"}
sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    """Parse inference and rendering arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", choices=("text", "visual"), default="text", help="Prompt kind to use.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Image, directory, video, or stream.")
    parser.add_argument("--data", type=Path, default=None, help="Dataset YAML supplying the class names (text prompt).")
    parser.add_argument("--names", default=None, help="Comma-separated names instead of --data, e.g. '1,2,3'.")
    parser.add_argument("--split", default="val", help="Split used to locate GT labels for --render grid.")
    parser.add_argument("--prompt-image", type=Path, default=None, help="Cropped target button (visual prompt).")
    parser.add_argument("--prompt-sizes", default="64,96,160", help="Comma-separated prompt canvas sizes.")
    parser.add_argument("--seg", action="store_true", help="Visual prompt: use the segmentation predictor.")
    parser.add_argument("--imgsz", type=int, default=None, help="Defaults to 640 (text) or 1280 (visual).")
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--project", type=Path, default=ROOT / "runs/yoloe-button")
    parser.add_argument("--name", default="predict")
    parser.add_argument("--save-txt", action="store_true")
    parser.add_argument("--render", choices=("none", "grid"), default="none", help="Save a GT-vs-prediction figure.")
    parser.add_argument("--n", type=int, default=6, help="Images to draw when --render grid and --source is a dir.")
    parser.add_argument("--out", type=Path, default=None, help="Figure path; defaults under --project/--name.")
    return parser.parse_args()


def select_device(device: str) -> str:
    """Map a bare device index to CUDA_VISIBLE_DEVICES so only that GPU is used."""
    requested = device.split(",")
    if "CUDA_VISIBLE_DEVICES" not in os.environ and requested and all(x.isdigit() for x in requested):
        os.environ["CUDA_VISIBLE_DEVICES"] = device
        return ",".join(str(index) for index in range(len(requested)))
    return device


def class_names(args: argparse.Namespace) -> list[str]:
    """Resolve the query class names for the text-prompt mode."""
    if args.names:
        return [name.strip() for name in args.names.split(",")]
    import yaml

    data = args.data or DEFAULT_DATA["text"]
    cfg = yaml.safe_load(Path(data).read_text(encoding="utf-8"))
    return [cfg["names"][i] for i in range(len(cfg["names"]))]


def gt_label_map(args: argparse.Namespace) -> dict[str, Path]:
    """Map image stem -> label file across every split directory defined in the config."""
    if not args.data:
        return {}
    import yaml

    cfg = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    root = Path(cfg.get("path", Path(args.data).parent))
    entries = cfg.get(args.split, cfg.get("val"))
    entries = entries if isinstance(entries, list) else [entries]
    mapping: dict[str, Path] = {}
    for entry in entries:
        if entry is None:
            continue
        labels = Path(str(root / entry).replace("/images/", "/labels/"))
        if labels.is_dir():
            for label in labels.glob("*.txt"):
                mapping.setdefault(label.stem, label)
    return mapping


def draw(image_path: Path, label_path: Path | None, preds, names: list[str]) -> "object":
    """Draw GT boxes in green and predictions in red on one image."""
    from PIL import Image, ImageDraw

    image = Image.open(image_path).convert("RGB")
    painter = ImageDraw.Draw(image)
    width, height = image.size
    if label_path is not None and label_path.is_file():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
            box = [(cx - bw / 2) * width, (cy - bh / 2) * height, (cx + bw / 2) * width, (cy + bh / 2) * height]
            painter.rectangle(box, outline=(0, 200, 0), width=3)
            index = int(float(parts[0]))
            label = names[index] if index < len(names) else f"cls{index}"
            painter.text((box[0] + 3, box[1] + 2), f"GT {label}", fill=(0, 200, 0))
    for box, cls, conf in zip(preds.xyxy, preds.cls, preds.conf):
        x1, y1, x2, y2 = (float(v) for v in box)
        painter.rectangle([x1, y1, x2, y2], outline=(220, 30, 30), width=3)
        painter.text((x1 + 3, y2 - 12), f"{names[int(cls)]} {float(conf):.2f}", fill=(220, 30, 30))
    return image


def save_grid(images: list[Path], labels: dict[str, Path], results, names: list[str], out: Path) -> None:
    """Tile GT-vs-prediction renderings into one figure."""
    from PIL import Image

    tiles = [draw(path, labels.get(path.stem), result.boxes, names)
             for path, result in zip(images, results)]
    cols = min(3, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    tw, th = tiles[0].size
    canvas = Image.new("RGB", (cols * tw, rows * th), "white")
    for index, tile in enumerate(tiles):
        canvas.paste(tile.resize((tw, th)), ((index % cols) * tw, (index // cols) * th))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print(f"saved {out} ({len(tiles)} images, green = GT, red = prediction)")


def main() -> None:
    """Run inference and optionally render a figure."""
    import cv2
    import numpy as np

    args = parse_args()
    args.data = args.data or DEFAULT_DATA[args.prompt]
    device = select_device(args.device)
    imgsz = args.imgsz or (640 if args.prompt == "text" else 1280)
    source = args.source
    if args.render == "grid" and Path(source).is_dir():
        source = [str(p) for p in sorted(Path(source).iterdir()) if p.is_file()][: args.n]

    from ultralytics import YOLOE

    if args.prompt == "visual":
        if args.prompt_image is None:
            raise SystemExit("--prompt-image is required for --prompt visual")
        from ultralytics.data.augment import VisualPromptCanvas
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor, YOLOEVPDetectPredictor

        crop = cv2.imread(str(args.prompt_image))
        if crop is None:
            raise FileNotFoundError(f"Unable to read prompt image: {args.prompt_image}")
        sizes = tuple(int(v) for v in args.prompt_sizes.split(","))
        refer_image, boxes = VisualPromptCanvas((imgsz, imgsz), sizes=sizes)(crop)
        visual_prompts = {"bboxes": boxes, "cls": np.zeros(len(boxes), dtype=np.int64)}
        results = YOLOE(args.weights).predict(
            source=source,
            refer_image=refer_image,
            visual_prompts=visual_prompts,
            predictor=YOLOEVPSegPredictor if args.seg else YOLOEVPDetectPredictor,
            imgsz=imgsz,
            device=device,
            conf=args.conf,
            iou=args.iou,
            project=str(args.project),
            name=args.name,
            save=args.render == "none",
            save_txt=args.save_txt,
        )
        names = ["floor", "other"]
    else:
        names = class_names(args)
        model = YOLOE(args.weights)
        inner = model.model
        inner.set_classes(names, inner.get_text_pe(names))
        results = model.predict(
            source=source,
            imgsz=imgsz,
            device=device,
            conf=args.conf,
            iou=args.iou,
            project=str(args.project),
            name=args.name,
            save=args.render == "none",
            save_txt=args.save_txt,
        )

    results = list(results)
    for result in results:
        print(f"{result.path}: {len(result.boxes)} detections")
    if args.render == "grid":
        images = [Path(result.path) for result in results][: args.n]
        out = args.out or (args.project / args.name / "predictions.png")
        save_grid(images, gt_label_map(args), results[: len(images)], names, out)


if __name__ == "__main__":
    main()
