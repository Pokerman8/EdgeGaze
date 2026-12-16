"""Measure gaze on another head with explicit exclusion of the gazer's own region."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.detection import box_iou


def contains(boxes, points):
    lower = points[:, None, :] >= boxes[None, :, :2]
    upper = points[:, None, :] <= boxes[None, :, 2:]
    return (lower & upper).all(axis=-1).any(axis=1)


def other_head_hits(own_box, head_boxes, gaze_points):
    own = np.asarray(own_box, dtype=float).reshape(1, 4)
    heads = np.asarray(head_boxes, dtype=float).reshape(-1, 4)
    points = np.asarray(gaze_points, dtype=float).reshape(-1, 2)
    boxes = np.concatenate([own, heads])
    if not np.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError("Expected finite positive-extent head boxes")
    if not np.isfinite(points).all() or (points < 0).any() or (points > 1).any():
        raise ValueError("Only normalized in-frame points are eligible")
    duplicates = box_iou(own, heads)[0] >= 0.5
    excluded = contains(np.concatenate([own, heads[duplicates]]), points)
    return contains(heads[~duplicates], points) & ~excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    args = parser.parse_args()
    hits = total = 0
    with args.observations.open() as handle:
        for line in handle:
            row = json.loads(line)
            values = other_head_hits(row["own_box"], row["head_boxes"], row["gaze_points"])
            hits += int(values.sum())
            total += len(values)
    print(json.dumps({"other_head_hits": hits, "points": total, "rate": hits / total if total else None}))


if __name__ == "__main__":
    main()
