"""Create image-disjoint training and validation lists from original annotations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _paths(path):
    with Path(path).open(newline="") as handle:
        return {row[0] for row in csv.reader(handle) if row}


def _tree_record(root):
    root = Path(root)
    return [{"path": str(path.relative_to(root)), "sha256": sha256(path)}
            for path in sorted(root.glob("*/*/*.txt"))]


def _vat_paths(root):
    result = set()
    for path in sorted(Path(root).glob("*/*/*.txt")):
        show, clip = path.parts[-3:-1]
        with path.open(newline="") as handle:
            result.update(f"{show}/{clip}/{row[0]}" for row in csv.reader(handle) if row)
    return result


def manifest(dataset, root, validation_list):
    source = {"sha256": sha256(validation_list)}
    if dataset == "gf":
        training = root / "train_annotations_release.txt"
        testing = root / "test_annotations_release.txt"
        train_ids, test_ids = _paths(training), _paths(testing)
        if validation_list.suffix == ".npy":
            held_out = set(np.load(validation_list, allow_pickle=False).astype(str).tolist())
            if len(held_out) != 3997:
                raise ValueError("Expected 3,997 unique validation images")
        else:
            held_out = train_ids & _paths(validation_list)
            source["selection"] = "last"
        sources = {"train": {"sha256": sha256(training)}, "test": {"sha256": sha256(testing)}}
        name = "gazefollow"
    else:
        training, testing = root / "annotations/train", root / "annotations/test"
        train_ids, test_ids = _vat_paths(training), _vat_paths(testing)
        shows = set(np.load(validation_list, allow_pickle=False).astype(str).tolist())
        train_shows = {path.split("/")[0] for path in train_ids}
        test_shows = {path.split("/")[0] for path in test_ids}
        if len(shows) != 6 or shows - train_shows or train_shows & test_shows:
            raise ValueError("Expected six training shows and no train/test show overlap")
        held_out = {path for path in train_ids if path.split("/")[0] in shows}
        sources = {"train": {"files": _tree_record(training)}, "test": {"files": _tree_record(testing)}}
        name = "videoattentiontarget"
    if not test_ids or not held_out or not held_out < train_ids or train_ids & test_ids:
        raise ValueError("Expected nonempty disjoint training, validation and test partitions")
    return {"dataset": name, "annotation_sources": sources, "validation_source": source,
            "train_images": sorted(train_ids - held_out), "validation_images": sorted(held_out),
            "official_test_images": sorted(test_ids)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("gf", "vat"), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--validation-list", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = manifest(args.dataset, args.data_dir, args.validation_list)
    output = args.output or Path("splits") / f"{args.dataset}_split.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        json.dump(result, handle, sort_keys=True)
    print({key: len(value) for key, value in result.items() if key.endswith("_images")})


if __name__ == "__main__":
    main()
