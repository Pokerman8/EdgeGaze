#!/usr/bin/env python
"""Generate object supervision with a local Co-DETR installation."""
import argparse
import csv
import hashlib
import json
import os
import pickle
import platform
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[1]
CODETR_ROOT = REPO_ROOT / "third_party" / "Co-DETR"
DEFAULT_CONFIG = CODETR_ROOT / "projects" / "configs" / "co_dino_vit" / "co_dino_5scale_vit_large_coco.py"
DEFAULT_CHECKPOINT = CODETR_ROOT / "weights" / "co_dino_5scale_vit_large_coco.pth"

# path_base: CSV paths are written relative to this directory (dataset root for GazeFollow, images/ for VAT).
DATASETS = {
    "gazefollow": dict(root="data/gazefollow_extended", image_dirs=["train", "test2"], path_base="."),
    "vat": dict(root="data/videoattentiontarget", image_dirs=["images"], path_base="images"),
    "childplay": dict(root="data/ChildPlay-gaze", image_dirs=["images"], path_base="."),
    "goo_real": dict(
        root="data/GOO-Real",
        image_dirs=["finalrealdatasetImgsV3", "finalrealdatasetImgsV3Sparsed"],
        path_base=".",
    ),
}
GOO_SPLITS = {
    "oneshot": ("oneshotrealhumansNew.pickle", "finalrealdatasetImgsV3"),
    "val": ("valrealhumansNew.pickle", "finalrealdatasetImgsV3"),
    "testdense": ("testrealhumansNew.pickle", "finalrealdatasetImgsV3"),
    "testsparse": ("testrealhumansSparsedNew.pickle", "finalrealdatasetImgsV3Sparsed"),
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
CSV_COLUMNS = ["path", "conf", "class", "x_min", "y_min", "x_max", "y_max", "class_name"]
VIS_SCORE_THR = 0.3


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--dataset-root", type=Path, default=None, help="override the preset dataset root")
    parser.add_argument("--prior-name", default="objects_codetr_vitl_coco")
    parser.add_argument("--out-dir", type=Path, default=None, help="override <dataset-root>/priors/<prior-name>")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="exact image selection: one dataset-root-relative path per line; reuse for resume/finalize")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--score-thr", type=float, default=0.1, help="keep boxes with score >= this")
    parser.add_argument("--max-per-img", type=int, default=100)
    parser.add_argument("--fp16", action="store_true", help="wrap the model with mmcv's fp16 helpers")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="only process the first N images of this shard")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers for decoding + resizing")
    parser.add_argument("--torch-threads", type=int, default=4, help="CPU threads per process (several share a node)")
    parser.add_argument("--vis-dir", type=Path, default=None, help="save images with boxes (score >= 0.3) here")
    parser.add_argument("--vis-count", type=int, default=12, help="number of visualisations per shard")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--finalize", action="store_true", help="merge shard CSVs, verify coverage, write meta.json")
    parser.add_argument("--allow-missing", action="store_true", help="finalize a partial cache (never bypass unresolved errors)")
    return parser.parse_args()


def resolve_paths(args):
    preset = DATASETS[args.dataset]
    dataset_root = args.dataset_root or (REPO_ROOT / preset["root"])
    dataset_root = dataset_root.resolve()
    out_dir = args.out_dir or (dataset_root / "priors" / args.prior_name)
    return dataset_root, preset["image_dirs"], dataset_root / preset["path_base"], out_dir


def list_images(dataset_root, image_dirs):
    """All images under the image dirs, as paths relative to the dataset root, sorted."""
    relpaths = []
    for image_dir in image_dirs:
        base = dataset_root / image_dir
        if not base.is_dir():
            raise FileNotFoundError(base)
        for dirpath, _, filenames in os.walk(base):
            for name in filenames:
                if Path(name).suffix.lower() in IMAGE_SUFFIXES:
                    relpaths.append(Path(dirpath, name).relative_to(dataset_root))
    return sorted(set(relpaths))


def csv_path_for(relpath, dataset_root, path_base):
    return (dataset_root / relpath).relative_to(path_base).as_posix()


def select_images(dataset_root, image_dirs, manifest=None):
    """Enumerate available images, optionally restricted to an exact, validated manifest."""
    available = list_images(dataset_root, image_dirs)
    selected = available
    selection = {
        "mode": "all_available", "dataset_root": str(dataset_root.resolve()),
        "manifest_path": None, "manifest_sha256": None,
        "available_images": len(available), "image_dirs": list(image_dirs),
        "manifest_overrides_directory_enumeration": manifest is not None,
        "path_convention": "dataset-root-relative paths (including images/ for VAT)",
    }
    if manifest is not None:
        manifest = Path(manifest).resolve()
        payload = manifest.read_bytes()
        content = payload.decode("utf-8")
        known, seen, selected = set(available), set(), []
        resolved_root = dataset_root.resolve()
        for line_number, line in enumerate(content.splitlines(), 1):
            value = line.strip()
            if not value:
                continue
            path = PurePosixPath(value)
            if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in value or ":" in path.parts[0]:
                raise ValueError("unsafe/non-relative manifest path at line {}: {!r}".format(line_number, value))
            normalized = Path(path.as_posix())
            if normalized in seen:
                raise ValueError("duplicate manifest image: {}".format(normalized))
            seen.add(normalized)
            try:
                (dataset_root / normalized).resolve().relative_to(resolved_root)
            except ValueError:
                raise ValueError("manifest image resolves outside dataset root: {}".format(value))
            if normalized not in known or not (dataset_root / normalized).is_file():
                raise ValueError("manifest image is not locally available in the dataset image directories: {}".format(value))
            selected.append(normalized)
        if not selected:
            raise ValueError("manifest selects no images: {}".format(manifest))
        selected.sort()
        selection.update(mode="manifest", manifest_path=str(manifest),
                         manifest_sha256=hashlib.sha256(payload).hexdigest())
    selection.update(
        num_images=len(selected),
        selected_images_sha256=hashlib.sha256("\n".join(path.as_posix() for path in selected).encode("utf-8")).hexdigest(),
        selected_image_dirs=sorted({path.parts[0] for path in selected}),
    )
    return selected, selection


def check_selection_binding(path, selection, require=False):
    """Refuse accidentally resuming/finalizing the same cache with a changed image selection."""
    if not path.exists():
        if require:
            raise ValueError("manifest cache lacks its original selection binding: {}".format(path))
        return
    with path.open() as stream:
        previous = json.load(stream)
    keys = ("mode", "dataset_root", "manifest_sha256", "selected_images_sha256", "num_images")
    if any(previous.get(key) != selection.get(key) for key in keys):
        raise ValueError("manifest/selection differs from cached shard; use the original manifest or a new out-dir: {}".format(path))


def _add_split(members, key, split):
    previous = members.setdefault(key, split)
    if previous != split:
        raise ValueError("conflicting splits for {!r}: {!r} and {!r}".format(key, previous, split))


def normalize_goo_filename(filename, image_dir):
    """Normalize official/root-prefixed GOO filenames without interpreting arbitrary paths."""
    if isinstance(filename, bytes):
        filename = filename.decode("utf-8")
    value = str(filename).strip().replace("\\", "/")
    parts = [part for part in value.split("/") if part not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError("unsafe or empty GOO filename: {!r}".format(filename))
    image_dirs = {entry[1] for entry in GOO_SPLITS.values()}
    markers = [index for index, part in enumerate(parts) if part in image_dirs]
    if markers:
        parts = parts[markers[-1]:]
        if parts[0] != image_dir:
            raise ValueError("GOO split/image directory mismatch: {!r}".format(filename))
    elif len(parts) == 1:
        parts.insert(0, image_dir)
    else:
        raise ValueError("GOO filename has no known image directory: {!r}".format(filename))
    return "/".join(parts)


def load_split_lookup(dataset, dataset_root):
    """Return a lookup of the native split; unknown local images are reported as 'other'."""
    if dataset == "gazefollow":
        def lookup(csv_path):
            head = csv_path.split("/", 1)[0]
            return {"train": "train", "test2": "test"}.get(head, "other")
        return lookup
    if dataset == "childplay":
        clips = {}
        split_csv = dataset_root / "splits.csv"
        if split_csv.exists():
            with open(split_csv, newline="") as f:
                for row in csv.DictReader(f):
                    split, clip = row["split"].strip(), row["clip"].strip()
                    if split not in ("train", "val", "test"):
                        raise ValueError("unknown ChildPlay split: {!r}".format(split))
                    _add_split(clips, clip, split)
        for split in ("train", "val", "test"):
            for annotation in sorted((dataset_root / "annotations" / split).glob("*.csv")):
                _add_split(clips, annotation.stem, split)
        if not clips:
            raise FileNotFoundError("ChildPlay needs splits.csv or annotations/<split>/*.csv")

        def lookup(csv_path):
            parts = csv_path.split("/")
            return clips.get(parts[1], "other") if len(parts) >= 3 and parts[0] == "images" else "other"
        return lookup
    if dataset == "goo_real":
        members = {}
        for split, (pickle_name, image_dir) in GOO_SPLITS.items():
            # These are trusted, locally unpacked official annotations, never downloaded here.
            with open(dataset_root / pickle_name, "rb") as f:
                annotations = pickle.load(f)
            for record in annotations:
                key = normalize_goo_filename(record["filename"], image_dir)
                _add_split(members, key, split)
        return lambda csv_path: members.get(csv_path, "other")
    if dataset != "vat":
        raise ValueError("unknown dataset: {!r}".format(dataset))
    # VAT: train.csv / test.csv (no header) list every annotated frame relative to images/.
    members = {}
    for split in ("train", "test"):
        with open(dataset_root / f"{split}.csv", newline="") as f:
            for row in csv.reader(f):
                if row:
                    members.setdefault(row[0].strip(), split)
    return lambda csv_path: members.get(csv_path, "other")


def shard_files(out_dir, shard, num_shards):
    tag = f"shard{shard:02d}of{num_shards:02d}"
    return {
        "csv": out_dir / f"objects_{tag}.csv",
        "processed": out_dir / f"processed_{tag}.txt",
        "successful": out_dir / f"successful_{tag}.txt",
        "errors": out_dir / f"errors_{tag}.txt",
        "run": out_dir / f"run_{tag}.json",
        "selection": out_dir / f"selection_{tag}.json",
    }


def read_lines(path):
    if not path.exists():
        return []
    with open(path) as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def load_shard_progress(files):
    """Support legacy processed files that included failures, while allowing successful retries."""
    processed = set(read_lines(files["processed"]))
    successful = set(read_lines(files["successful"]))
    failed = {line.split("\t", 1)[0] for line in read_lines(files["errors"])}
    return (processed - failed) | successful, failed - successful


def discard_uncommitted_rows(csv_path, successful):
    """Remove only rows lacking an image success marker before retrying interrupted images.

    A timestamped backup preserves the original shard if any cleanup is necessary. This is
    needed when a process stops after writing some boxes but before committing the image.
    """
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return
    temporary = csv_path.with_name(csv_path.name + ".resume-tmp-{}".format(os.getpid()))
    dropped = 0
    try:
        with open(csv_path, newline="") as src, open(temporary, "w", newline="") as dst:
            reader, writer = csv.reader(src), csv.writer(dst)
            if next(reader, None) != CSV_COLUMNS:
                raise ValueError("invalid object CSV header: {}".format(csv_path))
            writer.writerow(CSV_COLUMNS)
            for row in reader:
                if not row or row[0] not in successful:
                    dropped += 1
                    continue
                if len(row) != len(CSV_COLUMNS):
                    raise ValueError("malformed committed object row in {}".format(csv_path))
                writer.writerow(row)
        if dropped:
            backup = csv_path.with_name(csv_path.name + ".before-resume-{}-{}".format(
                datetime.now().strftime("%Y%m%dT%H%M%S%f"), os.getpid()))
            os.replace(str(csv_path), str(backup))
            os.replace(str(temporary), str(csv_path))
            print("removed {} uncommitted rows; backup: {}".format(dropped, backup), flush=True)
    finally:
        if temporary.exists():
            temporary.unlink()


# --------------------------------------------------------------------------- model


def build_model(args, device):
    sys.path.insert(0, str(CODETR_ROOT))
    import projects  # noqa: F401  (registers the CoDETR / CoDINOHead / ViT modules)
    import torch
    from mmcv import Config
    from mmdet.apis import init_detector

    cfg = Config.fromfile(str(args.config))
    # Activation checkpointing only saves memory during training; skip the wrappers for inference.
    if "use_act_checkpoint" in cfg.model.backbone:
        cfg.model.backbone.use_act_checkpoint = False
    encoder = cfg.model.query_head.transformer.encoder
    if "with_cp" in encoder:
        encoder.with_cp = 0
    model = init_detector(cfg, str(args.checkpoint), device=device)
    if args.fp16:
        from mmcv.runner import wrap_fp16_model
        wrap_fp16_model(model)
    classes = list(model.CLASSES)
    assert len(classes) == 80 and classes[0] == "person" and classes[-1] == "toothbrush", classes[:3]
    model.eval()
    return model, cfg, classes


class ImageListDataset:
    """Applies the mmdet test pipeline (resize to 1280/2048, normalise, pad) in DataLoader workers."""

    def __init__(self, dataset_root, relpaths, pipeline):
        self.dataset_root = dataset_root
        self.relpaths = relpaths
        self.pipeline = pipeline

    def __len__(self):
        return len(self.relpaths)

    def __getitem__(self, index):
        import cv2
        cv2.setNumThreads(1)
        relpath = self.relpaths[index]
        try:
            data = self.pipeline(dict(img_info=dict(filename=str(self.dataset_root / relpath)), img_prefix=None))
            return relpath, data, None
        except Exception as exc:  # corrupt file etc.; reported and skipped by the main loop
            return relpath, None, repr(exc)


def detections_from_result(result, ori_shape, score_thr, max_per_img):
    """result: list of 80 arrays (n, 5) in original pixel coords -> rows [conf, cls, x1, y1, x2, y2] normalised."""
    height, width = ori_shape[:2]
    rows = []
    for cls_id, boxes in enumerate(result):
        if len(boxes) == 0:
            continue
        keep = boxes[:, 4] >= score_thr
        for x1, y1, x2, y2, score in boxes[keep]:
            rows.append((float(score), cls_id, x1 / width, y1 / height, x2 / width, y2 / height))
    rows.sort(key=lambda r: -r[0])
    rows = rows[:max_per_img]
    return [(s, c, *[min(max(v, 0.0), 1.0) for v in box]) for s, c, *box in rows]


def save_vis(vis_path, image_path, rows, classes):
    import cv2
    img = cv2.imread(str(image_path))
    if img is None:
        return
    h, w = img.shape[:2]
    for score, cls_id, x1, y1, x2, y2 in rows:
        if score < VIS_SCORE_THR:
            continue
        p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
        cv2.rectangle(img, p1, p2, (0, 200, 0), 2)
        label = f"{classes[cls_id]} {score:.2f}"
        cv2.putText(img, label, (p1[0], max(p1[1] - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)
    vis_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(vis_path), img)


# --------------------------------------------------------------------------- generation


def run_generation(args):
    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards:
        raise ValueError("require --num-shards >= 1 and 0 <= --shard < --num-shards")
    if args.limit is not None and args.limit < 0:
        raise ValueError("--limit must be nonnegative")
    import torch
    from mmcv.parallel import collate, scatter
    from mmdet.datasets.pipelines import Compose

    torch.set_num_threads(args.torch_threads)
    dataset_root, image_dirs, path_base, out_dir = resolve_paths(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = shard_files(out_dir, args.shard, args.num_shards)

    all_relpaths, selection = select_images(dataset_root, image_dirs, getattr(args, "manifest", None))
    has_existing_progress = any(files[key].exists() and files[key].stat().st_size
                                for key in ("csv", "processed", "successful", "errors"))
    check_selection_binding(files["selection"], selection,
                            require=selection["mode"] == "manifest" and has_existing_progress)
    if selection["mode"] == "manifest" and not files["selection"].exists():
        with files["selection"].open("x") as stream:
            json.dump(selection, stream, indent=2)
    relpaths = all_relpaths[args.shard :: args.num_shards]
    processed, unresolved_errors = load_shard_progress(files)
    shard_keys = {csv_path_for(path, dataset_root, path_base) for path in relpaths}
    if selection["mode"] == "manifest" and ((processed | unresolved_errors) - shard_keys):
        raise ValueError("existing shard progress includes images outside the selected manifest/shard")
    todo = [p for p in relpaths if csv_path_for(p, dataset_root, path_base) not in processed]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(
        f"[shard {args.shard}/{args.num_shards}] {len(all_relpaths)} images total, {len(relpaths)} in this shard, "
        f"{len(processed)} already done, {len(todo)} to do",
        flush=True,
    )
    if not todo:
        if unresolved_errors:
            raise RuntimeError("shard has unresolved failures; retry without --limit 0")
        return

    discard_uncommitted_rows(files["csv"], processed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, classes = build_model(args, device)
    pipeline = Compose(cfg.data.test.pipeline)
    loader = torch.utils.data.DataLoader(
        ImageListDataset(dataset_root, todo, pipeline),
        batch_size=1,
        num_workers=args.num_workers,
        collate_fn=lambda batch: batch[0],
        pin_memory=False,
    )

    if args.vis_dir is not None:
        args.vis_dir.mkdir(parents=True, exist_ok=True)
    write_header = not files["csv"].exists() or files["csv"].stat().st_size == 0
    csv_file = open(files["csv"], "a", newline="", buffering=1)
    writer = csv.writer(csv_file)
    if write_header:
        writer.writerow(CSV_COLUMNS)
    processed_file = open(files["processed"], "a", buffering=1)
    successful_file = open(files["successful"], "a", buffering=1)
    errors_file = open(files["errors"], "a", buffering=1)

    start = time.time()
    count = n_boxes = n_errors = n_vis = 0
    with torch.no_grad():
        for relpath, data, error in loader:
            csv_path = csv_path_for(relpath, dataset_root, path_base)
            if error is None:
                try:
                    data = collate([data], samples_per_gpu=1)
                    if device != "cpu":
                        data = scatter(data, [torch.cuda.current_device()])[0]
                    else:
                        data["img_metas"] = [m.data[0] for m in data["img_metas"]]
                    result = model(return_loss=False, rescale=True, **data)[0]
                    ori_shape = data["img_metas"][0][0]["ori_shape"]
                    rows = detections_from_result(result, ori_shape, args.score_thr, args.max_per_img)
                except Exception as exc:  # keep the shard alive; the image is reported in errors_*.txt
                    error = repr(exc)
            if error is not None:
                errors_file.write(f"{csv_path}\t{error}\n")
                n_errors += 1
                rows = []
            for score, cls_id, x1, y1, x2, y2 in rows:
                writer.writerow([csv_path, f"{score:.6f}", cls_id, f"{x1:.6f}", f"{y1:.6f}", f"{x2:.6f}", f"{y2:.6f}", classes[cls_id]])
            if error is None:
                # Commit only after all detections were flushed. Failed images stay retryable.
                csv_file.flush()
                successful_file.write(csv_path + "\n")
                processed_file.write(csv_path + "\n")
            count += 1
            n_boxes += len(rows)
            if args.vis_dir is not None and n_vis < args.vis_count and error is None:
                save_vis(args.vis_dir / f"shard{args.shard:02d}_{n_vis:03d}_{Path(relpath).stem}.jpg", dataset_root / relpath, rows, classes)
                n_vis += 1
            if count % args.log_every == 0 or count == len(todo):
                elapsed = time.time() - start
                rate = count / elapsed
                eta_min = (len(todo) - count) / rate / 60 if rate > 0 else float("nan")

                print(
                    f"[shard {args.shard}] {count}/{len(todo)}  {rate:.2f} img/s  ETA {eta_min:.1f} min  "
                    f"boxes/img {n_boxes / count:.1f}  errors {n_errors}",
                    flush=True,
                )
    csv_file.close()
    processed_file.close()
    successful_file.close()
    errors_file.close()

    elapsed = time.time() - start
    run_info = {
        "shard": args.shard,
        "num_shards": args.num_shards,


        "fp16": args.fp16,
        "images_processed_this_run": count,
        "images_successful_this_run": count - n_errors,
        "boxes_written_this_run": n_boxes,
        "errors_this_run": n_errors,
        "elapsed_sec": round(elapsed, 1),
        "img_per_sec": round(count / elapsed, 3) if elapsed > 0 else None,

        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "class_names": classes,
        "selection": selection,
    }
    with open(files["run"], "w") as f:
        json.dump(run_info, f, indent=2)
    print(f"[shard {args.shard}] done: {count} images, {n_boxes} boxes, {n_errors} errors in {elapsed / 60:.1f} min", flush=True)
    if n_errors:
        raise RuntimeError("{} images failed; rerun the same shard to retry".format(n_errors))


# --------------------------------------------------------------------------- finalize


def _git_commit(path):
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(path), stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def _sha256(path):
    sidecar = Path(str(path) + ".sha256")
    if sidecar.exists():
        token = sidecar.read_text().split()[0]
        if len(token) == 64:
            return token
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _output_splits(dataset, native_split):
    if dataset == "goo_real" and native_split in ("testdense", "testsparse"):
        return (native_split, "test")
    return (native_split,)


def collect_finalization_state(dataset, dataset_root, image_dirs, path_base, out_dir, allow_missing=False, manifest=None):
    """Validate successful image coverage and shard ownership before writing any merged CSV."""
    relpaths, selection = select_images(dataset_root, image_dirs, manifest)
    all_csv_paths = [csv_path_for(p, dataset_root, path_base) for p in relpaths]
    split_of = load_split_lookup(dataset, dataset_root)
    all_paths = set(all_csv_paths)
    unknown_splits = [p for p in all_csv_paths if split_of(p) == "other"]
    if dataset in ("childplay", "goo_real") and unknown_splits:
        raise ValueError("local images missing official split assignments: {}".format(unknown_splits[:5]))
    tags = set()
    pattern = re.compile(r"(?:objects|processed|successful|errors)_(shard\d+of\d+)\.(?:csv|txt)$")
    for path in out_dir.iterdir():
        match = pattern.fullmatch(path.name)
        if match:
            tags.add(match.group(1))
    owners, shard_successes, errors, explicit_successes, shard_csvs = {}, {}, set(), set(), []
    for tag in sorted(tags):
        check_selection_binding(out_dir / ("selection_" + tag + ".json"), selection,
                                require=selection["mode"] == "manifest")
        files = {
            "csv": out_dir / ("objects_" + tag + ".csv"),
            "processed": out_dir / ("processed_" + tag + ".txt"),
            "successful": out_dir / ("successful_" + tag + ".txt"),
            "errors": out_dir / ("errors_" + tag + ".txt"),
        }
        done, failed = load_shard_progress(files)
        errors.update(failed)
        explicit_successes.update(read_lines(files["successful"]))
        for key in done:
            if key in owners:
                raise ValueError("image processed by multiple shards: {} ({}, {})".format(key, owners[key], tag))
            owners[key] = tag
        if done and not files["csv"].exists():
            raise ValueError("successful images have no shard CSV: {}".format(files["csv"]))
        if files["csv"].exists():
            shard_csvs.append(files["csv"])
            shard_successes[files["csv"]] = done
    processed = set(owners)
    errors.difference_update(explicit_successes)
    missing = all_paths - processed
    extra = processed - all_paths
    print("images: {}  successful: {}  missing: {}  unresolved errors: {}  extra: {}".format(
        len(all_csv_paths), len(processed), len(missing), len(errors), len(extra)), flush=True)
    if errors:
        raise ValueError("unresolved failed images; rerun their shards: {}".format(sorted(errors)[:5]))
    if extra:
        raise ValueError("success markers include images outside the dataset: {}".format(sorted(extra)[:5]))
    if missing and not allow_missing:
        raise ValueError("images have no successful inference; rerun missing shards: {}".format(sorted(missing)[:5]))

    rows_per_split, images_per_split = {}, {}
    for shard_csv in shard_csvs:
        with open(shard_csv, newline="") as f:
            reader = csv.reader(f)
            if next(reader, None) != CSV_COLUMNS:
                raise ValueError("invalid object CSV header: {}".format(shard_csv))
            for row in reader:
                if len(row) != len(CSV_COLUMNS) or row[0] not in shard_successes[shard_csv]:
                    raise ValueError("uncommitted or malformed object row in {}; resume the shard first".format(shard_csv))
                split = split_of(row[0])
                rows_per_split[split] = rows_per_split.get(split, 0) + 1
                images_per_split.setdefault(split, set()).add(row[0])
    return all_csv_paths, split_of, processed, shard_csvs, rows_per_split, images_per_split


def merge_validated_shards(dataset, out_dir, all_csv_paths, split_of, shard_csvs):
    """Write native split CSVs plus GOO test union; only objects_shard*.csv are inputs."""
    splits = {split_of(key) for key in all_csv_paths}
    if dataset == "goo_real":
        splits.update(GOO_SPLITS)
        splits.add("test")
    elif dataset == "childplay":
        splits.update(("train", "val", "test"))
    else:
        splits.update(("train", "test", "other"))
    writers, handles, counts, temporary_paths = {}, {}, {}, {}
    try:
        for split in sorted(splits):
            temporary = out_dir / ("{}.objects-merge-tmp-{}".format(split, os.getpid()))
            temporary_paths[split] = temporary
            handles[split] = open(temporary, "w", newline="")
            writers[split] = csv.writer(handles[split])
            writers[split].writerow(CSV_COLUMNS)
            counts[split] = 0
        for shard_csv in shard_csvs:
            with open(shard_csv, newline="") as f:
                reader = csv.reader(f)
                next(reader)
                for row in reader:
                    for split in _output_splits(dataset, split_of(row[0])):
                        writers[split].writerow(row)
                        counts[split] += 1
        for handle in handles.values():
            handle.close()
        for split, temporary in temporary_paths.items():
            target = out_dir / (split + "_objects.csv")
            if counts[split] or dataset in ("childplay", "goo_real"):
                os.replace(str(temporary), str(target))
            elif target.exists():
                target.unlink()
    finally:
        for handle in handles.values():
            handle.close()
        for temporary in temporary_paths.values():
            if temporary.exists():
                temporary.unlink()
    return counts


def run_finalize(args):
    dataset_root, image_dirs, path_base, out_dir = resolve_paths(args)
    (all_csv_paths, split_of, processed, shard_csvs, rows_per_split, images_per_split) = collect_finalization_state(
        args.dataset, dataset_root, image_dirs, path_base, out_dir, args.allow_missing, getattr(args, "manifest", None))
    _, selection = select_images(dataset_root, image_dirs, getattr(args, "manifest", None))
    output_csv_rows = merge_validated_shards(args.dataset, out_dir, all_csv_paths, split_of, shard_csvs)

    split_counts = {}
    for csv_path in all_csv_paths:
        split_counts[split_of(csv_path)] = split_counts.get(split_of(csv_path), 0) + 1

    runs = []
    for path in sorted(out_dir.glob("run_shard*.json")):
        with open(path) as f:
            runs.append(json.load(f))

    from mmdet.datasets import CocoDataset
    import mmcv
    import mmdet
    import torch

    # Prefer the names stored in the checkpoint (as written to the CSVs) over mmdet's default table.
    class_names = next((r["class_names"] for r in runs if r.get("class_names")), list(CocoDataset.CLASSES))
    runs = [{k: v for k, v in r.items() if k != "class_names"} for r in runs]

    meta = {
        "prior_name": args.prior_name,
        "dataset": args.dataset,
        "dataset_root": str(dataset_root),
        "selection": selection,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "generator": "tools/generate_objects_codetr.py",
        "project_commit": _git_commit(REPO_ROOT),
        "model": {
            "name": "Co-DETR (Co-DINO) ViT-L, COCO 80 classes, single-scale test (65.4 COCO val box AP; 66.0 test-dev only with TTA)",
            "paper": "Zong et al., DETRs with Collaborative Hybrid Assignments Training, ICCV 2023 (arXiv 2211.12860)",
            "repo": "https://github.com/Sense-X/Co-DETR",
            "repo_commit": _git_commit(CODETR_ROOT),
            "config": str(args.config.relative_to(REPO_ROOT)) if str(args.config).startswith(str(REPO_ROOT)) else str(args.config),
            "checkpoint": args.checkpoint.name,
            "checkpoint_source": "https://huggingface.co/zongzhuofan/co-detr-vit-large-coco (pytorch_model.pth)",
            "checkpoint_sha256": _sha256(args.checkpoint) if args.checkpoint.exists() else None,
            "test_scale": "Resize img_scale=(2048, 1280) keep_ratio (short side 1280, long side <= 2048), no flip, no multi-scale",
            "fp16": any(r.get("fp16") for r in runs),
            "software": {"torch": torch.__version__, "mmcv": mmcv.__version__, "mmdet": mmdet.__version__, "python": platform.python_version()},
        },
        "csv": {
            "columns": CSV_COLUMNS,
            "path_convention": "GazeFollow/ChildPlay/GOO-Real: relative to dataset root; VAT: relative to images/",
            "box_format": "xyxy normalised to [0,1] in original image coordinates",
            "score_thr_stored": args.score_thr,
            "max_per_img": args.max_per_img,
            "note": "DETR-style sigmoid scores are lower than YOLO's; 0.3 is a typical operating point. Apply training-time thresholds on top.",
            "class_id_convention": "COCO 80-class index (0=person … 79=toothbrush), identical to YOLO / Tonini et al. ICCV 2023",
            "class_names": class_names,
        },
        "counts": {
            "images_total": len(all_csv_paths),
            "images_per_split": split_counts,
            "images_processed": len(processed),
            "images_with_errors": 0,
            "images_missing": len(all_csv_paths) - len(processed),
            "rows_per_split": {k: v for k, v in rows_per_split.items() if v},
            "images_with_boxes_per_split": {k: len(v) for k, v in images_per_split.items() if v},
            "output_csv_rows": output_csv_rows,
            "aggregate_outputs": {"test": ["testdense", "testsparse"]} if args.dataset == "goo_real" else {},
        },
        "runs": runs,
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("rows per split:", meta["counts"]["rows_per_split"])
    print("wrote", out_dir / "meta.json")


def main():
    args = parse_args()
    if args.finalize:
        run_finalize(args)
    else:
        run_generation(args)


if __name__ == "__main__":
    main()
