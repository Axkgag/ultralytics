# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""Validate a YOLOE elevator-button checkpoint with a text prompt or a cropped visual prompt.

Text prompt: every floor name is one class, so results are per-class AP (written to per_floor.csv).
Visual prompt: each sample carries a cropped reference, evaluated as query-conditioned episodes.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "scripts/configs"
DEFAULT_DATA = {"text": CONFIGS / "yoloe-button-text216.yaml", "visual": CONFIGS / "yoloe-button.yaml"}
DEFAULT_BANK = ROOT / "runs/yoloe-button/prompt-banks/prompt-bank/prompt-bank.yaml"
sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    """Parse validation arguments shared by both prompt kinds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", choices=("text", "visual"), default="text", help="Prompt kind to evaluate.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=None, help="Dataset YAML; defaults per --prompt.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--imgsz", type=int, default=None, help="Defaults to 1280 for both prompt kinds.")
    parser.add_argument("--batch", type=int, default=None, help="Defaults to 32 (text) or 8 (visual).")
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--conf", type=float, default=0.001, help="Confidence floor for COCO-style curves.")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold.")
    parser.add_argument("--project", type=Path, default=ROOT / "runs/yoloe-button")
    parser.add_argument("--name", default=None, help="Report name; defaults per --prompt.")
    parser.add_argument("--no-plots", action="store_false", dest="plots", help="Disable validation plots.")
    parser.add_argument("--tiers", action="store_true", help="Text prompt: print all/frequent/common tiers.")
    parser.add_argument("--min-boxes", type=int, default=100, help="Train-box threshold for the 'frequent' tier.")
    parser.add_argument("--chart", type=Path, default=None, help="Text prompt: save a per-class AP chart here.")
    parser.add_argument("--prompt-bank", type=Path, default=DEFAULT_BANK, help="Visual prompt bank manifest.")
    parser.add_argument("--fail-cases", action="store_true", help="Visual prompt: save fail-case visualizations.")
    parser.add_argument("--fail-conf", type=float, default=0.25)
    parser.add_argument("--fail-iou", type=float, default=0.5)
    parser.add_argument("--fail-max-per-category", type=int, default=200)
    return parser.parse_args()


def select_device(device: str) -> str:
    """Map a bare device index to CUDA_VISIBLE_DEVICES so only that GPU is used."""
    requested = device.split(",")
    if "CUDA_VISIBLE_DEVICES" not in os.environ and requested and all(x.isdigit() for x in requested):
        os.environ["CUDA_VISIBLE_DEVICES"] = device
        return ",".join(str(index) for index in range(len(requested)))
    return device


def split_labels(data: Path, split: str) -> Path | None:
    """Return the label directory of one split, or None when it cannot be derived."""
    import yaml

    cfg = yaml.safe_load(data.read_text(encoding="utf-8"))
    root = Path(cfg.get("path", data.parent))
    entry = cfg.get(split, cfg.get("val"))
    entry = entry[0] if isinstance(entry, list) else entry
    if entry is None:
        return None
    labels = Path(str(root / entry).replace("/images/", "/labels/"))
    return labels if labels.is_dir() else None


def instance_counts(data: Path, split: str, nc: int) -> list[int]:
    """Count ground-truth instances per class in the evaluated split."""
    counts = [0] * nc
    labels = split_labels(data, split)
    if labels is None:
        return counts
    for label in labels.glob("*.txt"):
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts and int(float(parts[0])) < nc:
                counts[int(float(parts[0]))] += 1
    return counts


def write_per_floor(metrics, data: Path, split: str) -> list[dict]:
    """Write per_floor.csv next to the standard metrics and return its rows."""
    names, counts = metrics.names, instance_counts(data, split, len(metrics.names))
    rows = []
    for k, cls in enumerate(metrics.box.ap_class_index):
        cls = int(cls)
        rows.append(
            {
                "class": cls,
                "floor": str(names[cls]),
                "instances": int(counts[cls]),
                "precision": round(float(metrics.box.p[k]), 4),
                "recall": round(float(metrics.box.r[k]), 4),
                "AP50": round(float(metrics.box.ap50[k]), 4),
                "AP50-95": round(float(metrics.box.ap[k]), 4),
            }
        )
    rows.sort(key=lambda row: row["class"])
    out = Path(metrics.save_dir) / "per_floor.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"per-floor metrics written to {out}")
    return rows


def print_tiers(rows: list[dict], data: Path, min_boxes: int) -> None:
    """Print all / frequent / common-floor means so the long tail stays visible."""
    import yaml

    cfg = yaml.safe_load(data.read_text(encoding="utf-8"))
    names = [cfg["names"][i] for i in range(len(cfg["names"]))]
    counts: Counter = Counter()
    labels = Path(cfg["path"]) / "labels/train"
    if labels.is_dir():
        for label in labels.glob("*.txt"):
            for line in label.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    counts[int(line.split()[0])] += 1
    frequent = {names[i] for i in range(len(names)) if counts[i] >= min_boxes}
    common = {"-2", "-1", "G"} | {str(i) for i in range(1, 22)}
    values = {row["floor"]: row["AP50"] for row in rows}

    def mean_of(keys: set) -> float:
        picked = [value for name, value in values.items() if name in keys]
        return sum(picked) / len(picked) if picked else 0.0

    print(f"tiers: all={len(values)} classes | frequent(>={min_boxes} train boxes)={len(frequent)} | common={len(common)}")
    print(f"  all={mean_of(set(values)):.4f}  frequent={mean_of(frequent):.4f}  common={mean_of(common):.4f}")



def save_chart(rows: list[dict], out: Path) -> None:
    """Draw a per-class AP bar chart, or a sorted curve when there are too many classes for bars."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = sorted(((row["floor"], row["AP50"]) for row in rows), key=lambda item: item[1])
    names = [pair[0] for pair in pairs]
    values = [pair[1] for pair in pairs]
    figure, axes = plt.subplots(figsize=(7, max(4.0, 0.16 * len(values))))
    if len(values) > 40:
        axes.plot(range(len(values)), values, color="#2c3e50", linewidth=1.6)
        axes.axhline(sum(values) / len(values), color="#c0392b", linestyle="--", linewidth=1, label="mean")
        axes.set_xlabel(f"classes sorted by AP50 (worst -> best), n={len(values)}")
        axes.legend(fontsize=8, loc="lower right")
    else:
        colors = ["#c0392b" if v < 0.5 else "#e67e22" if v < 0.8 else "#27ae60" for v in values]
        axes.barh(range(len(values)), values, color=colors)
        axes.set_yticks(range(len(values)))
        axes.set_yticklabels(names, fontsize=8)
        axes.invert_yaxis()
        axes.set_xlabel("AP50")
    axes.set_xlim(0, 1)
    axes.grid(alpha=0.3)
    axes.set_title(f"per-class AP50 (mean {sum(values) / len(values):.3f}, {len(values)} classes)", fontsize=9)
    figure.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=150)
    print(f"per-class chart written to {out}")


def main() -> None:
    """Run validation for the selected prompt kind."""
    args = parse_args()
    device = select_device(args.device)
    data = args.data or DEFAULT_DATA[args.prompt]
    imgsz = args.imgsz or 1280
    batch = args.batch or (32 if args.prompt == "text" else 8)

    from ultralytics import YOLOE

    if args.prompt == "visual":
        from ultralytics.models.yolo.yoloe import YOLOEPairedValidator

        YOLOE(args.weights).val(
            data=str(data),
            split=args.split,
            imgsz=imgsz,
            batch=batch,
            device=device,
            workers=args.workers,
            conf=args.conf,
            iou=args.iou,
            project=str(args.project),
            name=args.name or "eval",
            plots=args.plots,
            visual_prompt_bank=str(args.prompt_bank),
            visual_prompt_fail_cases=args.fail_cases,
            visual_prompt_fail_conf=args.fail_conf,
            visual_prompt_fail_iou=args.fail_iou,
            visual_prompt_fail_max=args.fail_max_per_category,
            validator=YOLOEPairedValidator,
        )
        return

    metrics = YOLOE(args.weights).val(
        data=str(data),
        split=args.split,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=args.workers,
        conf=args.conf,
        iou=args.iou,
        project=str(args.project),
        name=args.name or "exp5-text-prompt/eval",
        plots=args.plots,
        load_vp=False,  # text prompts, not visual prompts
    )
    rows = write_per_floor(metrics, data, args.split)
    print(f"{'floor':>6s} {'AP50':>7s} {'AP50-95':>8s}")
    for row in rows:
        print(f"{row['floor']:>6s} {row['AP50']:7.4f} {row['AP50-95']:8.4f}")
    if args.tiers:
        print_tiers(rows, data, args.min_boxes)
    if args.chart:
        save_chart(rows, args.chart)


if __name__ == "__main__":
    main()
