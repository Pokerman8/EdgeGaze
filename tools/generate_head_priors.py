#!/usr/bin/env python
"""Generate head supervision with the external CrowdHuman detector."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = PROJECT_ROOT / "third_party/yolov5-crowdhuman/crowdhuman_yolov5m.pt"
DATASETS = {
    "gazefollow": "data/gazefollow_extended",
    "vat": "data/videoattentiontarget",
    "childplay": "data/ChildPlay-gaze",
    "goo_real": "data/GOO-Real",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CSV_COLUMNS = ["path", "score", "x_min", "y_min", "x_max", "y_max"]
SCHEMA_VERSION = 1


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def safe_relpath(value):
    """Canonical POSIX relative paths; never let annotation keys escape root."""
    path = PurePosixPath(str(value))
    if path.is_absolute() or ".." in path.parts or not path.parts or "\\" in str(value):
        raise ValueError("Not a safe dataset-root-relative image path: {!r}".format(value))
    return path.as_posix()


def image_paths_under(dataset_root, image_dir):
    base = dataset_root / image_dir
    if not base.is_dir():
        raise FileNotFoundError(base)
    return [
        path.relative_to(dataset_root).as_posix()
        for path in base.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def collect_image_relpaths(dataset, dataset_root, split):
    """Return sorted, unique image paths; all referenced files must exist."""
    dataset_root = Path(dataset_root)
    if dataset not in DATASETS or split not in {"test", "all"}:
        raise ValueError("Unknown dataset/split: {}/{}".format(dataset, split))
    if dataset == "gazefollow":
        relpaths = image_paths_under(dataset_root, "test2")
        if split == "all":
            relpaths.extend(image_paths_under(dataset_root, "train"))
    elif dataset == "vat":
        if split == "all":
            relpaths = image_paths_under(dataset_root, "images")
        else:
            relpaths = []
            with (dataset_root / "test.csv").open(newline="", encoding="utf-8") as handle:
                for row in csv.reader(handle):
                    if not row or row[0].strip() in {"path", "filename"}:
                        continue
                    # VAT's own annotation keys are relative to images/, unlike
                    # every output of this tool, which is relative to the root.
                    relpaths.append("images/" + safe_relpath(row[0].strip()))
    elif dataset == "childplay":
        if split == "all":
            relpaths = image_paths_under(dataset_root, "images")
        else:
            annotations = sorted((dataset_root / "annotations/test").glob("*.csv"))
            if not annotations:
                raise FileNotFoundError("No ChildPlay test annotations under {}".format(dataset_root))
            relpaths = []
            for annotation in annotations:
                relpaths.extend(image_paths_under(dataset_root, "images/" + annotation.stem))
    elif split == "all":
        relpaths = []
        for image_dir in ("finalrealdatasetImgsV3", "finalrealdatasetImgsV3Sparsed"):
            relpaths.extend(image_paths_under(dataset_root, image_dir))
    else:
        relpaths = []
        for filename in ("testrealhumansNew.pickle", "testrealhumansSparsedNew.pickle"):
            # These are the trusted, already unpacked local GOO annotations.
            with (dataset_root / filename).open("rb") as handle:
                annotations = pickle.load(handle)
            relpaths.extend(safe_relpath(record["filename"]) for record in annotations)
    relpaths = sorted(set(safe_relpath(path) for path in relpaths))
    if not relpaths:
        raise ValueError("No images selected for {}/{}".format(dataset, split))
    missing = [path for path in relpaths if not (dataset_root / path).is_file()]
    if missing:
        raise FileNotFoundError("{} selected images missing, first: {}".format(len(missing), missing[:5]))
    return relpaths


def select_manifest_images(manifest_path, dataset_root, inventory):
    """Validate an explicit subset without treating excluded images as errors.

    Inventory membership prevents a manifest from silently broadening --split.
    JSON exclusion audit records, when supplied, must exactly explain every
    omitted inventory path and cannot overlap with selected paths.
    """
    manifest_path = Path(manifest_path).resolve()
    payload = manifest_path.read_bytes()
    text = payload.decode("utf-8-sig")
    audit = None
    if manifest_path.suffix.lower() == ".json" or text.lstrip().startswith(("[", "{")):
        data = json.loads(text)
        if isinstance(data, dict):
            paths = data.get("image_relpaths")
            audit = data.get("excluded")
        else:
            paths = data
    else:
        paths = [line.strip() for line in text.splitlines() if line.strip()]
    if not isinstance(paths, list) or not paths or not all(isinstance(path, str) for path in paths):
        raise ValueError("Manifest must contain a nonempty list of relative image paths")
    selected, seen = [], set()
    for path in paths:
        key = safe_relpath(path)
        if key in seen:
            raise ValueError("Duplicate manifest image path: " + key)
        selected.append(key)
        seen.add(key)
    inventory_set = set(inventory)
    unexpected = seen - inventory_set
    if unexpected:
        raise ValueError("Manifest images outside selected dataset/split inventory: {}".format(sorted(unexpected)[:5]))
    root = Path(dataset_root).resolve()
    for path in selected:
        image = root / path
        if not image.is_file():
            raise FileNotFoundError("Manifest image missing: " + str(image))
        # Directory/file symlinks must not defeat lexical path validation.
        try:
            image.resolve().relative_to(root)
        except ValueError:
            raise ValueError("Manifest image resolves outside dataset root: " + path)
    omitted = inventory_set - seen
    if audit is not None:
        if not isinstance(audit, list):
            raise ValueError("Manifest excluded audit must be a list")
        audited = set()
        for row in audit:
            if not isinstance(row, dict) or not isinstance(row.get("path"), str) or not isinstance(row.get("reason"), str) or not row["reason"].strip():
                raise ValueError("Each excluded audit row needs path and nonempty reason")
            key = safe_relpath(row["path"])
            if key in audited or key not in omitted:
                raise ValueError("Duplicate/selected/unknown excluded audit image: " + key)
            audited.add(key)
        if audited != omitted:
            raise ValueError("Excluded audit does not explain every omitted inventory image")
    metadata = {
        "manifest_path": str(manifest_path),
        "manifest_sha256": hashlib.sha256(payload).hexdigest(),
        "inventory_num_images": len(inventory),
        "inventory_sha256": content_hash(inventory),
        "manifest_num_excluded": len(omitted),
    }
    if audit is not None:
        metadata["manifest_excluded_audit"] = audit
    return sorted(selected), metadata


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def content_hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def atomic_json(path, payload):
    """Do not expose half-written successful manifests after interruptions."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def build_config(args, dataset_root, relpaths):
    config = {
        "schema_version": SCHEMA_VERSION,
        "dataset": args.dataset,
        "split": args.split,
        "dataset_root": str(dataset_root.resolve()),
        "num_images": len(relpaths),
        "image_selection_sha256": content_hash(relpaths),
        "path_base": "dataset_root",
        "coordinate_system": "original_image_pixel_xyxy",
        "semantic_region": "head_not_face",
        "gt_head_union": False,
        "detector": "yolov5m_crowdhuman",
        "detector_source": "third_party/yolov5-crowdhuman",
        "inference_helper_sha256": sha256_file(PROJECT_ROOT / "tools/detect_heads_crowdhuman.py"),
        "weights": str(args.weights.resolve()),
        "checkpoint_sha256": sha256_file(args.weights),
        "score_thr": args.score_thr,
        "iou_thr": args.iou_thr,
        "img_size": args.img_size,
    }
    # Preserve compatibility with prior no-manifest runs (no added null keys).
    if args.manifest is not None:
        manifest = Path(args.manifest).resolve()
        metadata = getattr(args, "manifest_metadata", None)
        if metadata is None:
            inventory = collect_image_relpaths(args.dataset, dataset_root, args.split)
            selected, metadata = select_manifest_images(manifest, dataset_root, inventory)
            if selected != relpaths:
                raise ValueError("Manifest selection disagrees with configured image list")
        if sha256_file(manifest) != metadata["manifest_sha256"]:
            raise ValueError("Manifest changed while preparing head-prior run")
        config.update(metadata)
    return config


def prepare_run(out_dir, config):
    """Lock only configuration setup so simultaneous shards cannot mix runs."""
    import fcntl

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / ".config.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        config_path = out_dir / "run_config.json"
        if config_path.exists():
            with config_path.open(encoding="utf-8") as handle:
                saved = json.load(handle)
            if saved != config:
                changed = [key for key in sorted(set(saved) | set(config)) if saved.get(key) != config.get(key)]
                raise ValueError("Existing run configuration differs ({}); use a separate --out-dir".format(", ".join(changed)))
        else:
            if (out_dir / "records").exists() or (out_dir / "heads.csv").exists():
                raise ValueError("Refusing output with cached detections but no run_config.json")
            atomic_json(config_path, config)
    return content_hash(config)


def record_path(out_dir, relpath):
    return Path(out_dir) / "records" / (safe_relpath(relpath) + ".json")


def validate_record(record, relpath, config_id, dataset_root=None):
    """Validate zero-head successes as strictly as nonempty detections."""
    if record.get("status") != "success" or record.get("path") != relpath:
        raise ValueError("Not a success record for {}".format(relpath))
    if record.get("config_sha256") != config_id:
        raise ValueError("Detector configuration mismatch for {}".format(relpath))
    width, height = record.get("width"), record.get("height")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise ValueError("Invalid original image dimensions for {}".format(relpath))
    heads = record.get("heads")
    if not isinstance(heads, list) or record.get("num_heads") != len(heads):
        raise ValueError("Invalid head list/count for {}".format(relpath))
    for head in heads:
        box, score = head.get("bbox_xyxy"), head.get("score")
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("Invalid head box for {}".format(relpath))
        values = box + [score]
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
            raise ValueError("Non-finite head box/score for {}".format(relpath))
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height and 0 <= score <= 1):
            raise ValueError("Out-of-range head box/score for {}".format(relpath))
    if dataset_root is not None:
        stat = (Path(dataset_root) / relpath).stat()
        if record.get("image_bytes") != stat.st_size or record.get("image_mtime_ns") != stat.st_mtime_ns:
            raise ValueError("Image file changed after detection: {}".format(relpath))
    return record


def read_record(out_dir, relpath, config_id, dataset_root=None):
    path = record_path(out_dir, relpath)
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        record = json.load(handle)
    return validate_record(record, relpath, config_id, dataset_root)


def make_record(relpath, config_id, image_path, width, height, detections):
    heads = []
    for detection in detections:
        x1, y1, x2, y2 = [float(value) for value in detection["bbox_xyxy"]]
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
            raise ValueError("Non-finite detector coordinates for {}".format(relpath))
        box = [max(0.0, min(float(width), x1)), max(0.0, min(float(height), y1)),
               max(0.0, min(float(width), x2)), max(0.0, min(float(height), y2))]
        # Rounding in the upstream helper may collapse a subpixel box.
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        heads.append({"bbox_xyxy": box, "score": float(detection["confidence"])})
    stat = Path(image_path).stat()
    record = {
        "schema_version": SCHEMA_VERSION, "status": "success", "path": relpath,
        "config_sha256": config_id, "width": int(width), "height": int(height),
        "image_bytes": stat.st_size, "image_mtime_ns": stat.st_mtime_ns,
        "num_heads": len(heads), "heads": heads,
    }
    return validate_record(record, relpath, config_id)


def finalize(out_dir, dataset_root, relpaths, config):
    """Export only complete runs; missing, corrupt or stale records are fatal."""
    config_id = content_hash(config)
    records, issues = [], []
    for relpath in relpaths:
        try:
            record = read_record(out_dir, relpath, config_id, dataset_root)
            if record is None:
                issues.append({"path": relpath, "error": "missing successful detection record"})
            else:
                records.append(record)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            issues.append({"path": relpath, "error": str(exc)})
    if issues:
        atomic_json(out_dir / "finalize_errors.json", {"num_errors": len(issues), "errors": issues})
        raise RuntimeError("Cannot finalize: {}/{} images missing/invalid; see {}".format(
            len(issues), len(relpaths), out_dir / "finalize_errors.json"))

    # Both exports are rebuilt solely from committed success records. Failed
    # attempts recorded in errors_*.jsonl are historical if a retry succeeded.
    for filename in ("heads.csv", "index.jsonl"):
        descriptor, temporary = tempfile.mkstemp(prefix=filename + ".", suffix=".tmp", dir=str(out_dir))
        try:
            with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as handle:
                if filename == "heads.csv":
                    writer = csv.writer(handle)
                    writer.writerow(CSV_COLUMNS)
                    for record in records:
                        for head in record["heads"]:
                            writer.writerow([record["path"], head["score"]] + head["bbox_xyxy"])
                else:
                    for record in records:
                        summary = {key: record[key] for key in ("path", "status", "width", "height", "num_heads")}
                        summary["record"] = "records/" + record["path"] + ".json"
                        handle.write(json.dumps(summary, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, str(out_dir / filename))
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    meta = dict(config)
    meta.update({
        "status": "complete", "finalized_at": utc_now(), "config_sha256": config_id,
        "num_successful_images": len(records), "num_zero_head_images": sum(not row["heads"] for row in records),
        "num_heads": sum(row["num_heads"] for row in records), "num_missing_images": 0,
        "detections_file": "heads.csv", "image_index_file": "index.jsonl",
        "heads_csv_sha256": sha256_file(out_dir / "heads.csv"),
        "index_sha256": sha256_file(out_dir / "index.jsonl"),
        "note": "Independent detected heads, not faces; no GT head union. Historical errors may have successful retries.",
    })
    atomic_json(out_dir / "meta.json", meta)
    # A previous failed finalize stays as an audit record, but explicitly mark
    # its current resolution so it cannot be mistaken for a current failure.
    if (out_dir / "finalize_errors.json").exists():
        atomic_json(out_dir / "finalize_errors.json", {"num_errors": 0, "errors": [], "resolved_at": utc_now()})
    return meta


def run_generation(args, dataset_root, out_dir, relpaths, config_id):
    selected = relpaths[args.shard::args.num_shards]
    if args.limit is not None:
        selected = selected[:args.limit]
    pending = [path for path in selected if read_record(out_dir, path, config_id, dataset_root) is None]
    print("{} {} shard {}/{}: {} selected, {} pending".format(
        args.dataset, args.split, args.shard, args.num_shards, len(selected), len(pending)), flush=True)
    if not pending:
        return 0

    # Lazy imports keep --list-only, --finalize and CPU tests independent of
    # cv2, torch, CUDA and the old YOLO package's import-time side effects.
    import cv2
    import torch

    sys.path.insert(0, str(PROJECT_ROOT / "tools"))
    from detect_heads_crowdhuman import detect_heads, load_detector

    cv2.setNumThreads(1)
    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    model, head_class = load_detector(args.weights, device)
    tag = "shard{:02d}of{:02d}".format(args.shard, args.num_shards)
    errors_path = out_dir / ("errors_" + tag + ".jsonl")
    start, failures, completed = time.monotonic(), 0, 0
    for index, relpath in enumerate(pending, 1):
        try:
            image_path = dataset_root / relpath
            image_bgr = cv2.imread(str(image_path))
            if image_bgr is None:
                raise IOError("Failed to decode {}".format(image_path))
            detections = detect_heads(model, head_class, image_bgr, device,
                                      args.img_size, args.score_thr, args.iou_thr)
            record = make_record(relpath, config_id, image_path,
                                 image_bgr.shape[1], image_bgr.shape[0], detections)
            atomic_json(record_path(out_dir, relpath), record)
            completed += 1
            if args.preview_count and completed <= args.preview_count:
                preview = image_bgr.copy()
                for head in record["heads"]:
                    x1, y1, x2, y2 = [int(round(value)) for value in head["bbox_xyxy"]]
                    cv2.rectangle(preview, (x1, y1), (x2, y2), (255, 150, 30), 2)
                preview_path = out_dir / "previews" / relpath
                preview_path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(preview_path), preview):
                    print("Warning: could not write preview {}".format(preview_path), flush=True)
        except Exception as exc:
            failures += 1
            with errors_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"path": relpath, "error": repr(exc), "at": utc_now(),
                                         "config_sha256": config_id}) + "\n")
                handle.flush()
            print("ERROR {}: {}".format(relpath, exc), file=sys.stderr, flush=True)
        if index % args.log_every == 0 or index == len(pending):
            elapsed = time.monotonic() - start
            print("[{}/{}] success={} errors={} elapsed={:.1f}s ({:.2f} images/s)".format(
                index, len(pending), completed, failures, elapsed, index / max(elapsed, 1e-9)), flush=True)
    atomic_json(out_dir / ("run_" + tag + ".json"), {
        "dataset": args.dataset, "split": args.split, "shard": args.shard, "num_shards": args.num_shards,
        "config_sha256": config_id, "selected": len(selected), "resumed": len(selected) - len(pending),
        "new_successes": completed, "new_failures": failures, "seconds": time.monotonic() - start,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__, "opencv_version": cv2.__version__, "finished_at": utc_now(),
    })
    return failures


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--split", choices=("test", "all"), default="test")
    parser.add_argument("--manifest", type=Path, help="Explicit inventory subset: newline paths or JSON image_relpaths + optional excluded audit")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score-thr", type=float, default=0.30)
    parser.add_argument("--iou-thr", type=float, default=0.45)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, help="First N images of this shard; does not relax finalization coverage")
    parser.add_argument("--preview-count", type=int, default=0, help="Optional previews per shard; default none")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--finalize", action="store_true", help="Strictly validate all images and export heads.csv/index/meta")
    parser.add_argument("--list-only", action="store_true", help="Print inventory without inference or output writes")
    args = parser.parse_args(argv)
    if args.num_shards <= 0 or not 0 <= args.shard < args.num_shards:
        parser.error("Require num-shards > 0 and 0 <= shard < num-shards")
    if not 0 <= args.score_thr <= 1 or not 0 < args.iou_thr <= 1:
        parser.error("Require 0 <= score-thr <= 1 and 0 < iou-thr <= 1")
    if args.img_size <= 0 or args.img_size % 32 or args.torch_threads <= 0 or args.log_every <= 0:
        parser.error("img-size must be a positive multiple of 32; threads/log-every must be positive")
    if (args.limit is not None and args.limit <= 0) or args.preview_count < 0:
        parser.error("limit must be positive and preview-count nonnegative")
    return args


def main(argv=None):
    args = parse_args(argv)
    dataset_root = (args.dataset_root or PROJECT_ROOT / DATASETS[args.dataset]).resolve()
    out_dir = (args.out_dir or dataset_root / "priors/heads_yolov5m_crowdhuman").resolve()
    relpaths = collect_image_relpaths(args.dataset, dataset_root, args.split)
    if args.manifest is not None:
        relpaths, args.manifest_metadata = select_manifest_images(args.manifest, dataset_root, relpaths)
    if args.list_only:
        print(json.dumps({"dataset": args.dataset, "split": args.split, "dataset_root": str(dataset_root),
                          "num_images": len(relpaths), "selection_sha256": content_hash(relpaths),
                          "first_paths": relpaths[:5], "out_dir": str(out_dir),
                          "manifest": getattr(args, "manifest_metadata", None)}, indent=2))
        return 0
    config = build_config(args, dataset_root, relpaths)
    config_id = prepare_run(out_dir, config)
    if args.finalize:
        meta = finalize(out_dir, dataset_root, relpaths, config)
        print("Finalized {} images / {} heads / {} zero-head images at {}".format(
            meta["num_successful_images"], meta["num_heads"], meta["num_zero_head_images"], out_dir))
        return 0
    return 2 if run_generation(args, dataset_root, out_dir, relpaths, config_id) else 0


if __name__ == "__main__":
    raise SystemExit(main())
