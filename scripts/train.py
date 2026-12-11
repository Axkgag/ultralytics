# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""Train YOLOE elevator-button detectors with a text prompt or a cropped visual prompt.

Text prompt: one class per floor name, the name string is the only prompt.
Visual prompt: one class ("object0") plus a cropped reference image per sample.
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
    """Parse training arguments shared by both prompt kinds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", choices=("text", "visual"), default="text", help="Prompt kind to train.")
    parser.add_argument("--data", type=Path, default=None, help="Dataset YAML; defaults per --prompt.")
    parser.add_argument("--model", default="yoloe-26s.yaml", help="Model YAML or checkpoint.")
    parser.add_argument("--weights", default="yoloe-26s-seg.pt", help="Pretrained weights, or 'none'.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=None, help="Defaults to 640 (text) or 1280 (visual).")
    parser.add_argument("--batch", type=int, default=None, help="Defaults to 32 (text) or 8 (visual).")
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--project", type=Path, default=ROOT / "runs/yoloe-button")
    parser.add_argument("--name", default=None, help="Run name; defaults per --prompt.")
    parser.add_argument("--cache", choices=("false", "ram", "disk"), default="false")
    parser.add_argument("--fraction", type=float, default=1.0, help="Dataset fraction, for smoke runs.")
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--stage1", action="store_true", help="Text prompt: freeze all but the text adapters.")
    parser.add_argument("--optimizer", default=None, help="Optimizer name, e.g. AdamW; None keeps auto.")
    parser.add_argument("--lr0", type=float, default=None, help="Initial LR; ignored unless --optimizer is set.")
    parser.add_argument("--full-loss", action="store_true", help="Visual prompt: unfreeze the detector (stage 2).")
    return parser.parse_args()


def select_device(device: str) -> str:
    """Map a bare device index to CUDA_VISIBLE_DEVICES so only that GPU is used."""
    requested = device.split(",")
    if "CUDA_VISIBLE_DEVICES" not in os.environ and requested and all(x.isdigit() for x in requested):
        os.environ["CUDA_VISIBLE_DEVICES"] = device
        return ",".join(str(index) for index in range(len(requested)))
    return device


def main() -> None:
    """Launch training for the selected prompt kind."""
    args = parse_args()
    device = select_device(args.device)
    data = args.data or DEFAULT_DATA[args.prompt]
    imgsz = args.imgsz or (640 if args.prompt == "text" else 1280)
    batch = args.batch or (32 if args.prompt == "text" else 8)
    name = args.name or ("stage1-savpe" if args.prompt == "visual" else "exp5-text-prompt/stage1")

    from ultralytics import YOLOE

    model = YOLOE(args.model)
    if args.weights.lower() != "none":
        model.load(args.weights)
    common = dict(
        data=str(data),
        epochs=args.epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=args.workers,
        patience=args.patience,
        project=str(args.project),
        name=name,
        cache=False if args.cache == "false" else args.cache,
        fraction=args.fraction,
        exist_ok=args.exist_ok,
    )
    if args.prompt == "visual":
        from ultralytics.models.yolo.yoloe import YOLOEPairedVPTrainer

        model.train(**common, visual_prompt_full_loss=args.full_loss, trainer=YOLOEPairedVPTrainer)
        return

    from ultralytics.models.yolo.yoloe import YOLOETextButtonTrainer

    extra = {k: v for k, v in (("optimizer", args.optimizer), ("lr0", args.lr0)) if v is not None}
    model.train(**common, text_prompt_stage1=args.stage1, trainer=YOLOETextButtonTrainer, **extra)


if __name__ == "__main__":
    main()
