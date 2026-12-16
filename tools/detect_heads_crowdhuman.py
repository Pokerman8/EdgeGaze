"""Detect heads using an external YOLOv5m CrowdHuman checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLO_ROOT = PROJECT_ROOT / "third_party" / "yolov5-crowdhuman"
# utils.plots imports seaborn only for training plots; stub it out.
sys.modules.setdefault("seaborn", types.ModuleType("seaborn"))
sys.path.insert(0, str(YOLO_ROOT))

import models.experimental  # noqa: E402,F401  (registers pickled module classes)
from utils.datasets import letterbox  # noqa: E402
from utils.general import non_max_suppression, scale_coords  # noqa: E402


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_WEIGHTS = YOLO_ROOT / "crowdhuman_yolov5m.pt"


def load_detector(weights: Path, device: torch.device):
    # attempt_load() is avoided on purpose: its attempt_download() helper
    # lowercases the path and hits the GitHub API, which crashes on rate
    # limits. This replicates its single-file body.
    model = torch.load(str(weights), map_location=device)["model"].float().fuse().eval()
    # Checkpoints pickled with torch<1.11 lack this attribute on nn.Upsample.
    for module in model.modules():
        if isinstance(module, nn.Upsample) and not hasattr(module, "recompute_scale_factor"):
            module.recompute_scale_factor = None
    model.eval()
    names = model.module.names if hasattr(model, "module") else model.names
    if "head" not in names:
        raise RuntimeError(f"Detector classes {names} have no 'head' class")
    return model, list(names).index("head")


def detect_heads(model, head_class, image_bgr, device, img_size, conf_threshold, iou_threshold):
    boxed = letterbox(image_bgr, new_shape=img_size)[0]
    tensor = torch.from_numpy(np.ascontiguousarray(boxed[:, :, ::-1].transpose(2, 0, 1)))
    tensor = tensor.to(device).float().div(255.0).unsqueeze(0)
    with torch.no_grad():
        prediction = model(tensor)[0]
    detections = non_max_suppression(
        prediction, conf_thres=conf_threshold, iou_thres=iou_threshold, classes=[head_class]
    )[0]
    if detections is None or not len(detections):
        return []
    detections[:, :4] = scale_coords(tensor.shape[2:], detections[:, :4], image_bgr.shape).round()
    rows = detections.detach().cpu().numpy()
    rows = rows[np.argsort(-rows[:, 4])]
    return [
        {"bbox_xyxy": [float(v) for v in row[:4]], "confidence": float(row[4])}
        for row in rows
    ]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--conf-threshold", type=float, default=0.30)
    parser.add_argument("--iou-threshold", type=float, default=0.45)
    parser.add_argument("--save-viz", action="store_true", help="Also write box previews")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.input_dir.is_dir():
        raise FileNotFoundError(args.input_dir)
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    image_paths = sorted(
        path for path in args.input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if args.limit > 0:
        image_paths = image_paths[: args.limit]
    if not image_paths:
        raise FileNotFoundError(f"No images under {args.input_dir}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output is non-empty; pass --overwrite: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = args.output_dir / "previews"
    if args.save_viz:
        preview_dir.mkdir(exist_ok=True)

    device = torch.device(args.device)
    model, head_class = load_detector(args.weights, device)
    summary = []
    for index, image_path in enumerate(image_paths, start=1):
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise IOError(f"Failed to read {image_path}")
        heads = detect_heads(
            model, head_class, image_bgr, device,
            args.img_size, args.conf_threshold, args.iou_threshold,
        )
        persons = [
            {"person_id": f"d{i:02d}", "bbox_xyxy": head["bbox_xyxy"], "confidence": head["confidence"]}
            for i, head in enumerate(heads)
        ]
        record = {
            "schema_version": 1,
            "method": "head_detector",
            "detector": "yolov5m_crowdhuman",
            "sample_id": image_path.stem,
            "coordinate_system": "pixel_xyxy",
            "image_width": int(image_bgr.shape[1]),
            "image_height": int(image_bgr.shape[0]),
            "conf_threshold": args.conf_threshold,
            "persons": persons,
        }
        (args.output_dir / f"{image_path.stem}.json").write_text(
            json.dumps(record, indent=2), encoding="utf-8"
        )
        if args.save_viz:
            canvas = image_bgr.copy()
            for person in persons:
                x1, y1, x2, y2 = [int(round(v)) for v in person["bbox_xyxy"]]
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 190, 255), 2)
                cv2.putText(canvas, f"{person['confidence']:.2f}", (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 190, 255), 1)
            cv2.imwrite(str(preview_dir / f"{image_path.stem}.jpg"), canvas)
        summary.append({"image": image_path.name, "num_heads": len(persons)})
        print(f"[{index}/{len(image_paths)}] {image_path.name}: {len(persons)} heads")
    (args.output_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    counts = [item["num_heads"] for item in summary]
    print(f"Done. images={len(counts)} total_heads={sum(counts)} zero_head_images={counts.count(0)}")


if __name__ == "__main__":
    main()
