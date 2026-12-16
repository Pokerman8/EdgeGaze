#!/usr/bin/env python
"""Generate training saliency maps with a local DeepGaze installation."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image, PngImagePlugin

REPO_ROOT = Path(__file__).resolve().parents[1]
DEEPGAZE_DIR = REPO_ROOT / "third_party" / "DeepGaze"

MODEL_NAME = "DeepGazeIIE"
READOUT_WEIGHTS_URL = "https://github.com/matthias-k/DeepGaze/releases/download/v1.0.0/deepgaze2e.pth"
BACKBONES = [
    "ShapeNet-C (ResNet50 trained on SIN+IN then IN, bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models)",
    "EfficientNet-B5 (github.com/lukemelas/EfficientNet-PyTorch)",
    "DenseNet-201 (torch.hub pytorch/vision:v0.6.0)",
    "ResNeXt-50 32x4d (torch.hub pytorch/vision:v0.6.0)",
]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
INDEX_FIELDS = [
    "image_relpath",
    "prior_relpath",
    "logd_min",
    "logd_max",
    "orig_width",
    "orig_height",
    "pred_width",
    "pred_height",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, required=True, help="e.g. data/gazefollow_extended")
    parser.add_argument("--image-dirs", nargs="+", help="image sub-directories to scan; optional with --manifest, otherwise required")
    parser.add_argument("--manifest", type=Path, help="UTF-8 text, one unique dataset-root-relative image path per nonempty line")
    parser.add_argument("--prior-name", default="saliency_deepgaze2e")
    parser.add_argument("--max-side", type=int, default=1024, help="downscale images whose long side exceeds this")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="only process the first N images of this shard")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8, help="images of identical size are batched up to this")
    parser.add_argument("--torch-threads", type=int, default=4, help="CPU threads per process (several processes share a node)")
    parser.add_argument("--overwrite", action="store_true", help="regenerate priors that already exist")
    parser.add_argument("--vis-dir", type=Path, default=None, help="save original/heatmap/overlay panels here")
    parser.add_argument("--vis-count", type=int, default=12, help="number of panels to save per shard")
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--finalize", action="store_true", help="merge shard indices, verify coverage, write meta.json")
    args = parser.parse_args(argv)
    if not args.image_dirs and args.manifest is None:
        parser.error("Provide --image-dirs or --manifest")
    if args.manifest is not None and args.overwrite:
        parser.error("Manifest mode preserves existing PNGs; use a separate --prior-name instead of --overwrite")
    if args.num_shards <= 0 or not 0 <= args.shard < args.num_shards:
        parser.error("Require num-shards > 0 and 0 <= shard < num-shards")
    if args.max_side <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("Require positive max-side and limit")
    return args


def list_images(dataset_root, image_dirs):
    relpaths = []
    for image_dir in image_dirs:
        base = dataset_root / image_dir
        if not base.is_dir():
            raise FileNotFoundError(f"image dir not found: {base}")
        for dirpath, _, filenames in os.walk(base):
            for name in filenames:
                if name.lower().endswith(IMAGE_EXTENSIONS):
                    relpaths.append(Path(dirpath, name).relative_to(dataset_root))
    relpaths.sort()
    return relpaths


def _safe_manifest_path(value):
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in value or "\x00" in value:
        raise ValueError("Unsafe manifest path: {!r}".format(value))
    return Path(path.as_posix())


def load_manifest(dataset_root, manifest, image_dirs=None):
    """Resolve an explicit selection without walking/decoding unrelated images."""
    dataset_root = Path(dataset_root).resolve()
    allowed = [_safe_manifest_path(value) for value in (image_dirs or [])]
    for directory in allowed:
        if not (dataset_root / directory).is_dir():
            raise FileNotFoundError("Image directory does not exist: " + str(dataset_root / directory))
    selected, prior_owners = set(), {}
    with Path(manifest).open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            value = line.strip()
            if not value:
                continue
            path = _safe_manifest_path(value)
            if path in selected:
                raise ValueError("Duplicate manifest image at line {}: {}".format(number, path))
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError("Unsupported manifest image extension: " + str(path))
            if allowed and not any(path.parts[:len(directory.parts)] == directory.parts for directory in allowed):
                raise ValueError("Manifest image is outside --image-dirs: " + str(path))
            absolute = dataset_root / path
            try:
                absolute.resolve().relative_to(dataset_root)
            except ValueError as error:
                raise ValueError("Manifest symlink/path escapes dataset root: " + str(path)) from error
            if not absolute.is_file():
                raise FileNotFoundError("Manifest image does not exist: " + str(absolute))
            prior = path.with_suffix(".png")
            if prior in prior_owners:
                raise ValueError("Manifest images map to the same prior PNG: {} and {}".format(prior_owners[prior], path))
            selected.add(path)
            prior_owners[prior] = path
    if not selected:
        raise ValueError("Manifest contains no images: " + str(manifest))
    return sorted(selected)


def selected_images(args, dataset_root):
    manifest = getattr(args, "manifest", None)
    return load_manifest(dataset_root, manifest, args.image_dirs) if manifest is not None else list_images(dataset_root, args.image_dirs)


def selection_metadata(args, image_relpaths):
    manifest = getattr(args, "manifest", None)
    canonical = "\n".join(path.as_posix() for path in image_relpaths) + "\n"
    return {
        "mode": "manifest" if manifest is not None else "directory_scan",
        "manifest_path": str(Path(manifest).resolve()) if manifest is not None else None,
        "manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest() if manifest is not None else None,
        "image_selection_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "expected_image_count": len(image_relpaths),
        "ordering": "sorted dataset-root-relative paths before shard slicing",
        "finalized_index_scope": "exactly selected images; unrelated existing PNGs are retained",
    }


def prior_relpath_for(image_relpath):
    return image_relpath.with_suffix(".png")


def list_existing_priors(prior_root):
    """One directory walk instead of a stat() per image: far faster on NFS."""
    existing = set()
    for dirpath, _, filenames in os.walk(prior_root):
        for name in filenames:
            if name.endswith(".png"):
                existing.add(Path(dirpath, name).relative_to(prior_root).as_posix())
    return existing


class _ImageDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_root, relpaths, max_side):
        self.dataset_root = dataset_root
        self.relpaths = relpaths
        self.max_side = max_side

    def __len__(self):
        return len(self.relpaths)

    def __getitem__(self, index):
        relpath = self.relpaths[index]
        with Image.open(self.dataset_root / relpath) as image:
            image = image.convert("RGB")
            orig_width, orig_height = image.size
            scale = min(1.0, self.max_side / max(orig_width, orig_height))
            if scale < 1.0:
                size = (max(1, round(orig_width * scale)), max(1, round(orig_height * scale)))
                image = image.resize(size, Image.BICUBIC)
            array = np.asarray(image, dtype=np.uint8).copy()
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        return str(relpath), tensor, orig_width, orig_height


def build_model(device):
    sys.path.insert(0, str(DEEPGAZE_DIR))
    import deepgaze_pytorch

    model = deepgaze_pytorch.DeepGazeIIE(pretrained=True).to(device)
    model.eval()
    return model


@torch.inference_mode()
def predict_log_density(model, images, device):
    """images: uint8 tensor (B, 3, H, W) with values 0-255; returns float32 array (B, H, W) of log density."""
    x = images.to(device, non_blocking=True).float()
    batch, _, height, width = x.shape
    # Uniform centerbias: a log density that is constant and sums (in prob space) to one.
    centerbias = torch.full((batch, height, width), -math.log(height * width), device=device, dtype=torch.float32)
    log_density = model(x, centerbias)
    return log_density[:, 0].float().cpu().numpy()


def encode_log_density(log_density):
    logd_min = float(log_density.min())
    logd_max = float(log_density.max())
    if logd_max > logd_min:
        quantised = np.round((log_density - logd_min) / (logd_max - logd_min) * 255.0).astype(np.uint8)
    else:
        quantised = np.zeros(log_density.shape, dtype=np.uint8)
    return quantised, logd_min, logd_max


def save_prior_png(path, quantised, row):
    info = PngImagePlugin.PngInfo()
    for key in ("logd_min", "logd_max", "orig_width", "orig_height"):
        info.add_text(key, str(row[key]))
    info.add_text("model", MODEL_NAME)
    info.add_text("centerbias", "uniform")
    info.add_text("encoding", "logd = png / 255 * (logd_max - logd_min) + logd_min")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    Image.fromarray(quantised, mode="L").save(tmp_path, format="PNG", pnginfo=info)
    os.replace(tmp_path, path)


def save_vis_panel(vis_path, image_tensor, quantised):
    image = Image.fromarray(image_tensor.permute(1, 2, 0).numpy(), mode="RGB")
    heat = Image.fromarray(quantised, mode="L").resize(image.size, Image.BILINEAR)
    try:
        import matplotlib

        cmap = matplotlib.colormaps["inferno"]
        colored = Image.fromarray((cmap(np.asarray(heat) / 255.0)[..., :3] * 255).astype(np.uint8))
    except Exception:  # matplotlib unavailable: fall back to grayscale
        colored = heat.convert("RGB")
    overlay = Image.blend(image, colored, alpha=0.55)
    panel = Image.new("RGB", (image.width * 3, image.height))
    for i, part in enumerate((image, colored, overlay)):
        panel.paste(part, (i * image.width, 0))
    vis_path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(vis_path, quality=90)


def run_generation(args):
    dataset_root = args.dataset_root.resolve()
    prior_root = dataset_root / "priors" / args.prior_name
    prior_root.mkdir(parents=True, exist_ok=True)

    all_relpaths = selected_images(args, dataset_root)
    relpaths = all_relpaths[args.shard :: args.num_shards]
    if not args.overwrite:
        existing = list_existing_priors(prior_root)
        relpaths = [p for p in relpaths if prior_relpath_for(p).as_posix() not in existing]
    if args.limit is not None:
        relpaths = relpaths[: args.limit]
    print(
        f"[shard {args.shard}/{args.num_shards}] {len(all_relpaths)} images total, "
        f"{len(relpaths)} to process on {args.device}",
        flush=True,
    )
    if getattr(args, "manifest", None) is not None:
        print("manifest selection:", json.dumps(selection_metadata(args, all_relpaths)), flush=True)
    if not relpaths:
        return

    # Several shard processes share one node; without a cap each spawns a full set of OpenMP threads.
    torch.set_num_threads(args.torch_threads)
    model = build_model(args.device)
    loader = torch.utils.data.DataLoader(
        _ImageDataset(dataset_root, relpaths, args.max_side),
        batch_size=None,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )

    index_path = prior_root / f"index_shard{args.shard:02d}of{args.num_shards:02d}.csv"
    write_header = not index_path.exists() or index_path.stat().st_size == 0
    start = time.time()
    count = 0
    next_log = args.log_every
    with open(index_path, "a", newline="") as index_file:
        writer = csv.DictWriter(index_file, fieldnames=INDEX_FIELDS)
        if write_header:
            writer.writeheader()

        def flush(batch):
            nonlocal count, next_log
            images = torch.stack([item[1] for item in batch])
            log_densities = predict_log_density(model, images, args.device)
            for (relpath, image, orig_width, orig_height), log_density in zip(batch, log_densities):
                relpath = Path(relpath)
                quantised, logd_min, logd_max = encode_log_density(log_density)
                prior_relpath = prior_relpath_for(relpath)
                row = {
                    "image_relpath": relpath.as_posix(),
                    "prior_relpath": prior_relpath.as_posix(),
                    "logd_min": repr(logd_min),
                    "logd_max": repr(logd_max),
                    "orig_width": int(orig_width),
                    "orig_height": int(orig_height),
                    "pred_width": int(quantised.shape[1]),
                    "pred_height": int(quantised.shape[0]),
                }
                save_prior_png(prior_root / prior_relpath, quantised, row)
                writer.writerow(row)
                count += 1
                if args.vis_dir is not None and count <= args.vis_count:
                    vis_name = f"shard{args.shard:02d}_{count:03d}_{relpath.stem}.jpg"
                    save_vis_panel(args.vis_dir / vis_name, image, quantised)
            index_file.flush()
            if count >= next_log or count == len(relpaths):
                next_log += args.log_every
                elapsed = time.time() - start
                rate = count / elapsed
                eta_min = (len(relpaths) - count) / rate / 60 if rate > 0 else float("nan")
                print(f"[shard {args.shard}] {count}/{len(relpaths)}  {rate:.2f} img/s  ETA {eta_min:.1f} min", flush=True)

        # Only images of identical size can share a batch, so buffer per size and flush full buckets.
        buckets = {}
        for item in loader:
            key = tuple(item[1].shape[-2:])
            bucket = buckets.setdefault(key, [])
            bucket.append(item)
            if len(bucket) >= args.batch_size:
                flush(buckets.pop(key))
        for bucket in buckets.values():
            flush(bucket)
    print(f"[shard {args.shard}] done in {(time.time() - start) / 60:.1f} min", flush=True)


def _row_from_png(prior_root, prior_relpath, image_relpath):
    with Image.open(prior_root / prior_relpath) as png:
        text = png.text
        pred_width, pred_height = png.size
    return {
        "image_relpath": image_relpath.as_posix(),
        "prior_relpath": prior_relpath.as_posix(),
        "logd_min": text["logd_min"],
        "logd_max": text["logd_max"],
        "orig_width": int(text["orig_width"]),
        "orig_height": int(text["orig_height"]),
        "pred_width": pred_width,
        "pred_height": pred_height,
    }


def _validated_manifest_row(dataset_root, prior_root, image_relpath, max_side):
    """PNG is authoritative when historical shard assignments overlap."""
    prior_relpath = prior_relpath_for(image_relpath)
    with Image.open(prior_root / prior_relpath) as png:
        png.load()
        if png.mode != "L" or png.text.get("model") != MODEL_NAME or png.text.get("centerbias") != "uniform":
            raise ValueError("Incompatible saliency PNG metadata: " + str(prior_relpath))
    row = _row_from_png(prior_root, prior_relpath, image_relpath)
    lo, hi = float(row["logd_min"]), float(row["logd_max"])
    if not math.isfinite(lo) or not math.isfinite(hi) or hi < lo:
        raise ValueError("Invalid PNG log-density range: " + str(prior_relpath))
    with Image.open(dataset_root / image_relpath) as original:
        original_size = original.size
    if original_size != (row["orig_width"], row["orig_height"]) or min(original_size) <= 0:
        raise ValueError("Original/PNG image dimensions disagree: " + str(image_relpath))
    scale = min(1., max_side / max(original_size))
    expected_size = tuple(max(1, round(value * scale)) for value in original_size)
    if expected_size != (row["pred_width"], row["pred_height"]):
        raise ValueError("Cached PNG does not match requested --max-side: " + str(image_relpath))
    return row


def _git_commit(path):
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
    except Exception:
        return None


def run_finalize(args):
    dataset_root = args.dataset_root.resolve()
    prior_root = dataset_root / "priors" / args.prior_name
    image_relpaths = selected_images(args, dataset_root)
    manifest_mode = getattr(args, "manifest", None) is not None
    # Stale/unrelated *.tmp files are not completed PNGs. Do not delete another
    # active shard's temporary output during finalization.

    rows = {}
    selected_keys = {prior_relpath_for(path).as_posix() for path in image_relpaths}
    duplicate_rows, ignored_rows = 0, 0
    for shard_csv in sorted(prior_root.glob("index_shard*.csv")):
        with open(shard_csv, newline="") as f:
            for row in csv.DictReader(f):
                if manifest_mode and row.get("prior_relpath") not in selected_keys:
                    ignored_rows += 1
                    continue
                if row["prior_relpath"] in rows:
                    duplicate_rows += 1
                rows[row["prior_relpath"]] = row

    existing = list_existing_priors(prior_root)
    missing, recovered = [], 0
    for image_relpath in image_relpaths:
        prior_relpath = prior_relpath_for(image_relpath)
        key = prior_relpath.as_posix()
        if key not in existing:
            missing.append(key)
            rows.pop(key, None)
        elif manifest_mode:
            if key not in rows:
                recovered += 1
            rows[key] = _validated_manifest_row(dataset_root, prior_root, image_relpath, args.max_side)
        elif key not in rows:
            rows[key] = _row_from_png(prior_root, prior_relpath, image_relpath)
            recovered += 1

    if manifest_mode and missing:
        raise RuntimeError("Cannot finalize manifest: {} selected priors missing; first: {}".format(len(missing), missing[:10]))

    ordered = [rows[prior_relpath_for(p).as_posix()] for p in image_relpaths if prior_relpath_for(p).as_posix() in rows]
    index_path = prior_root / "index.csv"
    with open(index_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(ordered)

    logd_ranges = np.array([[float(r["logd_min"]), float(r["logd_max"])] for r in ordered]) if ordered else np.zeros((0, 2))
    meta = {
        "prior_name": args.prior_name,
        "model": MODEL_NAME,
        "model_source": {
            "repo": "https://github.com/matthias-k/DeepGaze",
            "commit": _git_commit(DEEPGAZE_DIR),
            "local_path": str(DEEPGAZE_DIR.relative_to(REPO_ROOT)),
        },
        "weights": {"readout": READOUT_WEIGHTS_URL, "backbones": BACKBONES},
        "centerbias": "uniform: log density = -log(H*W) everywhere (no MIT1003 centerbias)",
        "encoding": {
            "format": "8-bit grayscale PNG, one file per image, mirrors the image directory (suffix .png)",
            "quantity": "per-image affine-normalised log density",
            "decode": "logd = png / 255 * (logd_max - logd_min) + logd_min; prob = softmax(logd) over pixels",
            "range_storage": "logd_min/logd_max in index.csv and in each PNG's text metadata",
        },
        "preprocessing": {
            "max_side": args.max_side,
            "downscale_filter": "bicubic",
            "prediction_stored_at_inference_resolution": True,
            "color": "RGB (grayscale inputs converted to RGB)",
        },
        "dataset_root": str(dataset_root),
        "image_dirs": args.image_dirs or sorted({path.parts[0] for path in image_relpaths}),
        "selection": selection_metadata(args, image_relpaths),
        "finalization": {
            "rows_authority": "validated PNG metadata" if manifest_mode else "shard indices with PNG recovery",
            "duplicate_selected_shard_rows": duplicate_rows,
            "ignored_out_of_selection_shard_rows": ignored_rows,
            "extra_cached_pngs_retained": len(existing - selected_keys),
        },
        "num_images": len(image_relpaths),
        "num_priors": len(ordered),
        "num_missing": len(missing),
        "logd_range_stats": {
            "min_of_logd_min": float(logd_ranges[:, 0].min()) if len(logd_ranges) else None,
            "max_of_logd_max": float(logd_ranges[:, 1].max()) if len(logd_ranges) else None,
            "mean_span": float((logd_ranges[:, 1] - logd_ranges[:, 0]).mean()) if len(logd_ranges) else None,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "numpy": np.__version__,

        },
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "tools/generate_saliency_deepgaze2e.py",
    }
    with open(prior_root / "meta.json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"index.csv: {len(ordered)} rows ({recovered} recovered from PNG metadata)")
    print(f"images: {len(image_relpaths)}  priors: {len(ordered)}  missing: {len(missing)}")
    if missing:
        print("first missing:", *missing[:10], sep="\n  ")
        sys.exit(1)


def main():
    args = parse_args()
    if args.finalize:
        run_finalize(args)
    else:
        run_generation(args)


if __name__ == "__main__":
    main()
