"""GazeHTA-list membership with complete image/show training exclusion.

Both partitions read *training-format* annotations. Validation is deterministic,
contains every annotated person, and has no auxiliary/prior supervision.
"""
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image

from engine.core import register
from engine.gaze.dataset import GazeFollowDataset, VideoAttentionTargetDataset


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class _PartitionMixin:
    def _load_partition(self, subset, split_manifest, dataset):
        subset = "validation" if subset == "holdout" else subset
        if subset not in ("train", "validation"):
            raise ValueError("subset must be train or validation")
        self.holdout_subset = subset
        self.holdout_split_manifest = str(split_manifest)
        self.holdout_manifest = json.loads(Path(split_manifest).read_text())
        if self.holdout_manifest["dataset"] != dataset:
            raise ValueError("Manifest dataset mismatch")
        self.holdout_members = set(self.holdout_manifest[f"{subset}_images"])
        opposite = set(self.holdout_manifest["validation_images" if subset == "train" else "train_images"])
        official = set(self.holdout_manifest["official_test_images"])
        if not self.holdout_members or not opposite or not official:
            raise ValueError("All three partitions must be nonempty")
        if self.holdout_members & opposite or (self.holdout_members | opposite) & official:
            raise ValueError("Partition overlap")

    def _partition_annotations(self):
        frame = self.X.obj
        frame = frame.loc[frame["path"].isin(self.holdout_members)].copy()
        self.X = frame.groupby("path")
        self.keys = list(self.X.groups)
        self.length = len(self.keys)
        if not self.length:
            raise RuntimeError("No valid annotations in partition")
        if self.holdout_subset == "validation" and set(self.keys) != self.holdout_members:
            raise RuntimeError("Validation lost images during annotation filtering")

    def _prepare_aux_dataset(self):
        super()._prepare_aux_dataset()
        frame = self.X_aux.obj
        frame = frame.loc[frame["path"].isin(set(self.keys))].copy()
        self.X_aux = frame.groupby("path")
        self.aux_keys = list(self.X_aux.groups)

    def _init_priors(self, *args, **kwargs):
        super()._init_priors(*args, **kwargs)
        active = set(self.keys)
        for name in ("prior_object_boxes", "prior_head_boxes"):
            values = getattr(self, name, None)
            if values is not None:
                setattr(self, name, {key: value for key, value in values.items() if key in active})

    def _finish_partition(self, image_size):
        if self.holdout_subset == "validation":
            self.transforms = self._build_transforms(is_train=False, image_size=image_size)
        self.holdout_audit = {
            "subset": self.holdout_subset, "manifest_sha256": sha256(self.holdout_split_manifest),
            "images": self.length, "annotation_rows": len(self.X.obj),
            "inside_rows": int(self.X.obj["inout"].eq(1).sum()) if "inout" in self.X.obj
                           else int(((self.X.obj["gaze_x"] != -1) & (self.X.obj["gaze_y"] != -1)).sum()),
            "aux_images": len(getattr(self, "aux_keys", [])),
            "prior_object_images": len(getattr(self, "prior_object_boxes", None) or {}),
            "prior_head_images": len(getattr(self, "prior_head_boxes", None) or {}),
        }
        self.holdout_audit["outside_rows"] = self.holdout_audit["annotation_rows"] - self.holdout_audit["inside_rows"]
        print("[Holdout split] " + json.dumps(self.holdout_audit, sort_keys=True), flush=True)


@register()
class HoldoutGazeFollowDataset(_PartitionMixin, GazeFollowDataset):
    def __init__(self, data_dir, subset, split_manifest, is_train=True, num_queries=20,
                 gaze_heatmap_size=64, gaze_heatmap_default_value=1.0,
                 use_aux_heads_dataset=False, use_aux_faces_as_gaze_ignore=False,
                 use_gaze_inside_only=False, bbox_overflow_coeff=0.0, min_aux_faces_score=0.9,
                 image_size=640, outside_heatmap_empty=True, photometric_distort_p=0.0,
                 prior_saliency_dir=None, prior_objects_dir=None, prior_use_heads=False,
                 prior_object_score_threshold=0.3, prior_head_score_threshold=0.7, prior_map_size=None):
        subset = "validation" if subset == "holdout" else subset
        self._load_partition(subset, split_manifest, "gazefollow")
        if not is_train or use_aux_faces_as_gaze_ignore or use_gaze_inside_only:
            raise ValueError("Use all original training-format annotations without pseudo-ignore")
        source = self.holdout_manifest["annotation_sources"]["train"]
        if sha256(Path(data_dir) / "train_annotations_release.txt") != source["sha256"]:
            raise RuntimeError("GF training annotation hash changed")
        if subset == "validation" and (use_aux_heads_dataset or prior_saliency_dir or prior_objects_dir or prior_use_heads):
            raise ValueError("Validation has no auxiliary or prior targets")
        super().__init__(data_dir, True, num_queries, gaze_heatmap_size, gaze_heatmap_default_value,
                         use_aux_heads_dataset, False, False, bbox_overflow_coeff, min_aux_faces_score,
                         image_size, outside_heatmap_empty, photometric_distort_p, prior_saliency_dir,
                         prior_objects_dir, prior_use_heads, prior_object_score_threshold,
                         prior_head_score_threshold, prior_map_size)
        self._finish_partition(image_size)

    def _prepare_dataset(self, use_gaze_inside_only):
        super()._prepare_dataset(use_gaze_inside_only)
        self._partition_annotations()


@register()
class HoldoutVideoAttentionTargetDataset(_PartitionMixin, VideoAttentionTargetDataset):
    def __init__(self, data_dir, subset, split_manifest, is_train=True, num_queries=20,
                 gaze_heatmap_size=64, gaze_heatmap_default_value=0.0, use_aux_heads_dataset=False,
                 use_gaze_inside_only=False, bbox_overflow_coeff=0.1, bbox_jitter_prob=0.5,
                 bbox_jitter_max=0.2, min_aux_faces_score=0.9, image_size=640,
                 outside_heatmap_empty=True, photometric_distort_p=0.0,
                 prior_saliency_dir=None, prior_objects_dir=None, prior_use_heads=False,
                 prior_object_score_threshold=0.3, prior_head_score_threshold=0.7, prior_map_size=None):
        subset = "validation" if subset == "holdout" else subset
        self._load_partition(subset, split_manifest, "videoattentiontarget")
        if not is_train or use_gaze_inside_only:
            raise ValueError("Use all original VAT training-format annotations")
        for record in self.holdout_manifest["annotation_sources"]["train"]["files"]:
            if sha256(Path(data_dir) / "annotations/train" / record["path"]) != record["sha256"]:
                raise RuntimeError("VAT training annotation hash changed")
        if subset == "validation" and (use_aux_heads_dataset or prior_saliency_dir or prior_objects_dir or prior_use_heads):
            raise ValueError("Validation has no auxiliary or prior targets")
        if subset == "validation":
            bbox_jitter_prob = bbox_jitter_max = bbox_overflow_coeff = 0.0
        super().__init__(data_dir, True, num_queries, gaze_heatmap_size, gaze_heatmap_default_value,
                         use_aux_heads_dataset, False, bbox_overflow_coeff, bbox_jitter_prob, bbox_jitter_max,
                         min_aux_faces_score, image_size, outside_heatmap_empty, photometric_distort_p,
                         prior_saliency_dir, prior_objects_dir, prior_use_heads,
                         prior_object_score_threshold, prior_head_score_threshold, prior_map_size)
        self._finish_partition(image_size)

    def _prepare_dataset(self, use_gaze_inside_only):
        super()._prepare_dataset(use_gaze_inside_only)
        self._partition_annotations()

    def _get_train_item(self, index):
        if self.holdout_subset == "train":
            return super()._get_train_item(index)
        # The parent training reader contains unconditional random color jitter.
        # Read every original row directly, without grouping persons by eye_x.
        with Image.open(self._image_path(index)) as original:
            img = original.convert("RGB")
        width, height = img.size
        rows = self.X.get_group(self.keys[index])
        boxes = torch.as_tensor(rows[["x_min", "y_min", "x_max", "y_max"]].to_numpy(copy=True), dtype=torch.float32)
        points = torch.as_tensor(rows[["gaze_x", "gaze_y"]].to_numpy(copy=True), dtype=torch.float32).unsqueeze(1)
        outside = points[:, 0].eq(-1).all(dim=1)
        target = {"path": self.keys[index], "img_size": torch.tensor([height, width], dtype=torch.float32),
                  "boxes": boxes, "gaze_points": points, "gaze_points_padding": outside[:, None],
                  "gaze_watch_outside": outside.long(), "is_aux": torch.zeros(len(rows), dtype=torch.bool),
                  "has_gaze_gt": ~outside, "has_outside_gt": torch.ones(len(rows), dtype=torch.bool)}
        img, target = self.transforms(img, target)
        return self._finalize_target(img, target, gaze_points_width=1)
