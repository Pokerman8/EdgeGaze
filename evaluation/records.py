"""Convert normalized model predictions and dataset targets to head-first records."""
from __future__ import annotations

import torch

from engine.gaze.hgttr.utils.box_ops import box_cxcywh_to_xyxy


def _bool_at(target, key, index, default):
    if key not in target:
        return default
    return bool(target[key][index].reshape(-1)[0].item())


def target_record(target, dataset=None):
    boxes = box_cxcywh_to_xyxy(target["boxes"])
    targets = []
    for index, box in enumerate(boxes):
        points = target["gaze_points"][index]
        padding = target["gaze_points_padding"][index].bool()
        targets.append({
            "bbox_xyxy": box.tolist(),
            "gaze_points": points[~padding].tolist(),
            "inside": not _bool_at(target, "gaze_watch_outside", index, False),
            "gaze_valid": _bool_at(target, "has_gaze_gt", index, bool((~padding).any())),
            "outside_valid": _bool_at(target, "has_outside_gt", index, False),
            "is_aux": _bool_at(target, "is_aux", index, False),
            "head_valid": not _bool_at(target, "is_aux", index, False),
            "head_annotation_source": "pseudo_aux_face" if _bool_at(target, "is_aux", index, False) else "official_gaze_annotation",
            "target_id": index,
        })
    ignore_boxes = target.get("gaze_ignore_boxes", torch.zeros((0, 4)))
    height, width = target["orig_size"].tolist()
    if dataset is not None and type(dataset).__name__ == "ChildPlayGazeDataset":
        # The legacy dataset's is_aux flag includes official unscored people;
        # it also discards overlapping aux boxes and caps them at num_queries.
        # Restore all official persons for head evaluation in the exported
        # gaze-evaluable frames, independently of the legacy raw_target.
        persons = dataset.frames[int(target["image_id"])][1]
        targets = []
        scale = torch.tensor([width, height, width, height], dtype=torch.float32)
        for index, person in enumerate(persons):
            gaze = person["gaze"]
            scored = bool(person["scored"])
            targets.append({
                "bbox_xyxy": (person["box"] / scale).tolist(),
                "gaze_points": [[gaze[0] / width, gaze[1] / height]] if scored and gaze is not None else [],
                "inside": not bool(person["watch_outside"]),
                "gaze_valid": scored and gaze is not None and not bool(person["watch_outside"]),
                "outside_valid": scored, "is_aux": not scored,
                "head_valid": True, "head_annotation_source": "official_person_annotation",
                "target_id": index, "gaze_class": person["gaze_class"],
            })
    return {
        "image_id": str(target.get("path", int(target["image_id"]))),
        "dataset_index": int(target["image_id"]),
        "image_size": [int(width), int(height)],
        "targets": targets,
        "ignore_boxes": box_cxcywh_to_xyxy(ignore_boxes.reshape(-1, 4)).tolist(),
        "ignore_annotation_source": "fixed_auxiliary_face_detector_boxes",
    }


def predictions(outputs):
    boxes = box_cxcywh_to_xyxy(outputs["pred_boxes"].detach().float().cpu())
    scores = outputs["pred_logits"].detach().float().cpu().sigmoid().squeeze(-1)
    inside = 1 - outputs["pred_gaze_watch_outside"].detach().float().cpu().sigmoid().reshape_as(scores)
    heatmaps = outputs["pred_gaze_heatmap"].detach().float().cpu().reshape(*scores.shape, 64, 64)
    for batch_idx, image_scores in enumerate(scores):
        yield [
            {"bbox_xyxy": boxes[batch_idx, index].tolist(), "score": float(score),
             "inout_score": float(inside[batch_idx, index]),
             "gaze_heatmap": heatmaps[batch_idx, index].numpy()}
            for index, score in enumerate(image_scores)
        ]
