import glob
import os
import pickle

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data.dataset import Dataset
from torchvision.ops import box_iou
from torchvision.transforms.functional import (
    adjust_brightness,
    adjust_contrast,
    adjust_saturation,
)

from ..core import register
from ..data.dataset.coco_utils import get_coco_api_from_dataset
from .hgttr.GazeFollow import GazeFollow as HGTTRGazeFollow
from .hgttr import transforms as T
from .hgttr.utils.gaze_ops import get_label_map


def _read_aux_head_boxes(rows, overflow_coeff=0.0):
    boxes = []
    for _, row in rows.iterrows():
        x_min = row["head_bbox_x_min"]
        y_min = row["head_bbox_y_min"]
        x_max = row["head_bbox_x_max"]
        y_max = row["head_bbox_y_max"]
        width = x_max - x_min
        height = y_max - y_min
        boxes.append(
            torch.tensor(
                [
                    x_min - width * overflow_coeff,
                    y_min - height * overflow_coeff,
                    x_max + width * overflow_coeff,
                    y_max + height * overflow_coeff,
                ],
                dtype=torch.float32,
            )
        )
    return boxes


def _select_nonoverlapping_aux_boxes(primary_boxes, aux_boxes, limit=None):
    if not aux_boxes or (limit is not None and limit <= 0):
        return []
    if primary_boxes:
        ious = box_iou(torch.stack(primary_boxes), torch.stack(aux_boxes))
        aux_boxes = [
            box for idx, box in enumerate(aux_boxes) if ious[:, idx].max() == 0
        ]
    return aux_boxes if limit is None else aux_boxes[:limit]


# Channel order of the Scene-Attention-Field prior maps (target["prior_maps"]).
PRIOR_CHANNELS = ("saliency", "objects", "heads")
_PRIOR_BOX_KEYS = ("prior_object_boxes", "prior_head_boxes")


def _read_prior_boxes(csv_path, score_column, score_threshold):
    """Map image path -> float32 [n, 4] xyxy boxes (in the CSV's own coordinate
    convention) for rows with score >= threshold."""
    columns = ["path", score_column, "x_min", "y_min", "x_max", "y_max"]
    df = pd.read_csv(csv_path, usecols=columns)
    df = df[df[score_column] >= score_threshold]
    paths = df["path"].to_numpy()
    boxes = df[["x_min", "y_min", "x_max", "y_max"]].to_numpy(dtype=np.float32)
    order = np.argsort(paths, kind="stable")
    paths, boxes = paths[order], boxes[order]
    unique_paths, starts = np.unique(paths, return_index=True)
    ends = np.append(starts[1:], len(paths))
    return {
        path: boxes[start:end]
        for path, start, end in zip(unique_paths.tolist(), starts.tolist(), ends.tolist())
    }


def _load_saliency_density(png_path, size):
    """DeepGaze prior PNG (affine-quantised log density, range in the PNG text
    chunk) -> PIL 'F' image of the probability density at the image size."""
    try:
        png = Image.open(png_path)
    except FileNotFoundError:
        return None
    text = png.text
    logd_min, logd_max = float(text["logd_min"]), float(text["logd_max"])
    logd = np.asarray(png, dtype=np.float32) / 255.0 * (logd_max - logd_min) + logd_min
    density = np.exp(logd - logd.max())
    density /= density.sum()
    saliency = Image.fromarray(density, mode="F")
    if saliency.size != tuple(size):
        saliency = saliency.resize(tuple(size), Image.BILINEAR)
    return saliency


def _rasterize_boxes(boxes_cxcywh, size):
    """Normalised cxcywh boxes -> [size, size] occupancy map: a cell is 1 when
    its centre lies inside any box (boxes partly outside the image are clipped)."""
    grid = torch.zeros((size, size), dtype=torch.float32)
    if boxes_cxcywh is None or boxes_cxcywh.numel() == 0:
        return grid
    cx, cy, w, h = boxes_cxcywh.unbind(-1)
    x_min, x_max = (cx - w / 2).unsqueeze(1), (cx + w / 2).unsqueeze(1)
    y_min, y_max = (cy - h / 2).unsqueeze(1), (cy + h / 2).unsqueeze(1)
    centres = ((torch.arange(size, dtype=torch.float32) + 0.5) / size).unsqueeze(0)
    inside_x = (centres >= x_min) & (centres <= x_max)
    inside_y = (centres >= y_min) & (centres <= y_max)
    inside = inside_y.unsqueeze(2) & inside_x.unsqueeze(1)
    return inside.any(dim=0).to(grid.dtype)


def _validate_target_alignment(target):
    num_faces = len(target["boxes"])
    for key in (
        "labels",
        "gaze_points",
        "gaze_points_padding",
        "gaze_watch_outside",
        "is_aux",
        "has_gaze_gt",
        "has_outside_gt",
    ):
        if len(target[key]) != num_faces:
            raise ValueError(
                f"target[{key!r}] has {len(target[key])} entries for {num_faces} faces"
            )


class _GazeDatasetMixin:
    @staticmethod
    def _build_transforms(
        is_train: bool,
        image_size: int,
        photometric_distort_p: float = 0.0,
    ):
        normalize = T.Compose(
            [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        )
        if not is_train:
            return T.Compose([T.RandomResize([(image_size, image_size)]), normalize])

        transforms = []
        if photometric_distort_p > 0:
            transforms.append(T.RandomPhotometricDistort(p=photometric_distort_p))
        transforms.extend(
            [
                T.RandomHorizontalFlip(),
                T.RandomSelect(
                    T.RandomResize([(image_size, image_size)]),
                    T.Compose(
                        [
                            T.RandomResize([400, 500, 600]),
                            T.RandomCrop(p=0.5),
                            T.RandomResize([(image_size, image_size)]),
                        ]
                    ),
                ),
                normalize,
            ]
        )
        return T.Compose(transforms)

    def __getitem__(self, index):
        get_item = self._get_train_item if self.is_train_set else self._get_test_item
        image, target = get_item(index)
        target = target.copy()
        target["image_id"] = torch.tensor(index, dtype=torch.int64)
        target["orig_size"] = self._get_orig_size(index)

        if self.outside_heatmap_empty and len(target["gaze_heatmaps"]) > 0:
            outside_mask = target["gaze_watch_outside"].squeeze(-1).bool()
            if outside_mask.any():
                target["gaze_heatmaps"] = target["gaze_heatmaps"].clone()
                target["gaze_heatmaps"][outside_mask] = 0

        return image, target

    def _empty_target(self, gaze_points_width: int):
        return {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
            "img_size": torch.zeros((0, 2), dtype=torch.float32),
            "gaze_points": torch.zeros((0, gaze_points_width, 2), dtype=torch.float32),
            "gaze_points_padding": torch.zeros((0, gaze_points_width), dtype=torch.bool),
            "gaze_watch_outside": torch.zeros((0, 1), dtype=torch.long),
            "is_aux": torch.zeros((0,), dtype=torch.bool),
            "has_gaze_gt": torch.zeros((0,), dtype=torch.bool),
            "has_outside_gt": torch.zeros((0,), dtype=torch.bool),
            "gaze_heatmaps": torch.zeros(
                (0, self.gaze_heatmap_size, self.gaze_heatmap_size),
                dtype=torch.float32,
            ),
        }

    def _build_heatmaps(self, gaze_points, gaze_points_padding, gaze_watch_outside):
        heatmaps = []
        for points, points_padding, watch_outside in zip(
            gaze_points,
            gaze_points_padding,
            gaze_watch_outside.squeeze(-1),
        ):
            valid_points = points[~points_padding]
            if watch_outside or len(valid_points) == 0:
                heatmap = torch.full(
                    (self.gaze_heatmap_size, self.gaze_heatmap_size),
                    self.gaze_heatmap_default_value,
                )
            else:
                heatmap = torch.stack(
                    [
                        get_label_map(
                            torch.zeros(
                                (self.gaze_heatmap_size, self.gaze_heatmap_size)
                            ),
                            [
                                gaze_x * self.gaze_heatmap_size,
                                gaze_y * self.gaze_heatmap_size,
                            ],
                            3,
                            pdf="Gaussian",
                        )
                        for gaze_x, gaze_y in valid_points
                    ]
                )
                if len(heatmap) == 1:
                    heatmap = heatmap[0]
                else:
                    heatmap = heatmap.sum(dim=0)
                    heatmap = heatmap / heatmap.max().clamp_min(1e-6)
            heatmaps.append(heatmap)

        if not heatmaps:
            return torch.zeros(
                (0, self.gaze_heatmap_size, self.gaze_heatmap_size),
                dtype=torch.float32,
            )
        return torch.stack(heatmaps)

    # ------------------------------------------------------------------
    # Scene-Attention-Field priors (training-time dense targets)
    # ------------------------------------------------------------------

    def _init_priors(
        self,
        data_dir,
        is_train,
        prior_saliency_dir=None,
        prior_objects_dir=None,
        prior_use_heads=False,
        prior_object_score_threshold=0.3,
        prior_head_score_threshold=0.7,
        prior_map_size=None,
        prior_image_subdir="",
        heads_csv=None,
    ):
        self.use_priors = bool(prior_saliency_dir or prior_objects_dir or prior_use_heads)
        self.prior_map_size = prior_map_size or self.gaze_heatmap_size
        self.prior_saliency_dir = None
        if prior_saliency_dir:
            self.prior_saliency_dir = os.path.join(
                data_dir, prior_saliency_dir, prior_image_subdir
            )
        self.prior_object_boxes = None
        if prior_objects_dir:
            split = "train" if is_train else "test"
            self.prior_object_boxes = _read_prior_boxes(
                os.path.join(data_dir, prior_objects_dir, f"{split}_objects.csv"),
                "conf",
                prior_object_score_threshold,
            )
        self.prior_head_boxes = None
        if prior_use_heads:
            if heads_csv is None:
                heads_csv = os.path.join(
                    data_dir, "train_heads.csv" if is_train else "test_heads.csv"
                )
            self.prior_head_boxes = _read_prior_boxes(
                heads_csv, "score", prior_head_score_threshold
            )

    def _attach_priors(self, target, key, img):
        """Attach the raw priors in *pixel* coordinates before the transforms, so
        they undergo exactly the same crop / flip / resize as the image."""
        if not getattr(self, "use_priors", False):
            return
        width, height = img.size
        if self.prior_saliency_dir is not None:
            png_path = os.path.join(
                self.prior_saliency_dir, os.path.splitext(key)[0] + ".png"
            )
            saliency = _load_saliency_density(png_path, (width, height))
            if saliency is not None:
                target["prior_saliency"] = saliency
        if self.prior_object_boxes is not None:
            boxes = self.prior_object_boxes.get(key)
            boxes = (
                torch.from_numpy(boxes) if boxes is not None else torch.zeros((0, 4))
            )
            # The object CSV stores boxes normalised to the original image.
            target["prior_object_boxes"] = boxes * torch.tensor(
                [width, height, width, height], dtype=torch.float32
            )
        if self.prior_head_boxes is not None:
            boxes = self.prior_head_boxes.get(key)
            head_boxes = [target["boxes"]]
            if boxes is not None:
                head_boxes.append(torch.from_numpy(boxes))
            target["prior_head_boxes"] = torch.cat(head_boxes, dim=0)

    def _build_prior_maps(self, target):
        """Pop the transformed raw priors and return ([K, S, S] maps, [K] valid)."""
        size = self.prior_map_size
        maps = torch.zeros((len(PRIOR_CHANNELS), size, size), dtype=torch.float32)
        valid = torch.zeros((len(PRIOR_CHANNELS),), dtype=torch.bool)

        saliency = target.pop("prior_saliency", None)
        if saliency is not None:
            density = torch.from_numpy(np.asarray(saliency, dtype=np.float32).copy())
            pooled = torch.nn.functional.adaptive_avg_pool2d(
                density[None, None], (size, size)
            )[0, 0].clamp_min(0)
            total = pooled.sum()
            if total > 0:
                maps[0] = pooled / total
                valid[0] = True

        for channel, key in zip((1, 2), _PRIOR_BOX_KEYS):
            boxes = target.pop(key, None)
            if boxes is not None:
                maps[channel] = _rasterize_boxes(boxes, size)
                valid[channel] = True
        return maps, valid

    def _finalize_target(self, image, target, gaze_points_width):
        prior_maps = None
        if getattr(self, "use_priors", False):
            prior_maps = self._build_prior_maps(target)

        num_boxes = len(target["boxes"])
        if num_boxes == 0:
            empty_target = self._empty_target(gaze_points_width)
            if "gaze_ignore_boxes" in target:
                empty_target["gaze_ignore_boxes"] = target["gaze_ignore_boxes"]
            if prior_maps is not None:
                empty_target["prior_maps"], empty_target["prior_maps_valid"] = prior_maps
            return image, empty_target
        if prior_maps is not None:
            target["prior_maps"], target["prior_maps_valid"] = prior_maps

        target["labels"] = torch.zeros((num_boxes,), dtype=torch.int64)
        target["img_size"] = target["img_size"].repeat(num_boxes, 1)
        target["gaze_watch_outside"] = target["gaze_watch_outside"].view(-1, 1).long()
        target["gaze_heatmaps"] = self._build_heatmaps(
            target["gaze_points"],
            target["gaze_points_padding"],
            target["gaze_watch_outside"],
        )
        _validate_target_alignment(target)
        return image, target

    def _get_orig_size(self, index):
        with Image.open(self._image_path(index)) as image:
            width, height = image.size
        return torch.tensor([height, width], dtype=torch.int64)

    @staticmethod
    def _build_coco_target(index, boxes):
        if boxes:
            boxes = torch.stack(boxes)
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            area = torch.zeros((0,), dtype=torch.float32)
        num_boxes = len(boxes)
        return {
            "boxes": boxes,
            "labels": torch.zeros((num_boxes,), dtype=torch.int64),
            "image_id": torch.tensor(index, dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros((num_boxes,), dtype=torch.int64),
        }


@register()
class GazeFollowDataset(_GazeDatasetMixin, HGTTRGazeFollow):
    def __init__(
        self,
        data_dir: str,
        is_train: bool = True,
        num_queries: int = 20,
        gaze_heatmap_size: int = 64,
        gaze_heatmap_default_value: float = 1.0,
        use_aux_heads_dataset: bool = False,
        use_aux_faces_as_gaze_ignore: bool = False,
        use_gaze_inside_only: bool = False,
        bbox_overflow_coeff: float = 0.0,
        min_aux_faces_score: float = 0.9,
        image_size: int = 640,
        outside_heatmap_empty: bool = True,
        photometric_distort_p: float = 0.0,
        prior_saliency_dir: str = None,
        prior_objects_dir: str = None,
        prior_use_heads: bool = False,
        prior_object_score_threshold: float = 0.3,
        prior_head_score_threshold: float = 0.7,
        prior_map_size: int = None,
    ):
        if use_aux_faces_as_gaze_ignore and is_train:
            raise ValueError(
                "use_aux_faces_as_gaze_ignore is only supported for "
                "validation/test data"
            )

        transforms = self._build_transforms(
            is_train=is_train,
            image_size=image_size,
            photometric_distort_p=photometric_distort_p,
        )
        super().__init__(
            data_dir=data_dir,
            transforms=transforms,
            is_train=is_train,
            num_queries=num_queries,
            gaze_heatmap_size=gaze_heatmap_size,
            gaze_heatmap_default_value=gaze_heatmap_default_value,
            use_aux_heads_dataset=use_aux_heads_dataset,
            use_gaze_inside_only=use_gaze_inside_only,
            bbox_overflow_coeff=bbox_overflow_coeff,
            min_aux_faces_score=min_aux_faces_score,
        )
        self.use_aux_faces_as_gaze_ignore = use_aux_faces_as_gaze_ignore
        if use_aux_faces_as_gaze_ignore and not use_aux_heads_dataset:
            self._prepare_aux_dataset()
        self.image_size = image_size
        self.outside_heatmap_empty = outside_heatmap_empty
        self.has_gaze_watch_outside_label = is_train
        self._epoch = -1
        self._init_priors(
            data_dir,
            is_train,
            prior_saliency_dir=prior_saliency_dir,
            prior_objects_dir=prior_objects_dir,
            prior_use_heads=prior_use_heads,
            prior_object_score_threshold=prior_object_score_threshold,
            prior_head_score_threshold=prior_head_score_threshold,
            prior_map_size=prior_map_size,
        )

    def _get_train_item(self, index):
        image_path = self._image_path(index)
        img = Image.open(image_path).convert("RGB")
        img_width, img_height = img.size

        boxes = []
        gaze_points = []
        gaze_watch_outside = []
        has_gaze_gt = []
        has_outside_gt = []
        for _, row in self.X.get_group(self.keys[index]).iterrows():
            boxes.append(
                torch.tensor(
                    [
                        row["bbox_x_min"],
                        row["bbox_y_min"],
                        row["bbox_x_max"],
                        row["bbox_y_max"],
                    ],
                    dtype=torch.float32,
                )
            )
            gaze_points.append(
                torch.tensor(
                    [row["gaze_x"] * img_width, row["gaze_y"] * img_height],
                    dtype=torch.float32,
                ).view(1, 2)
            )
            watch_outside = row["inout"] == 0
            gaze_watch_outside.append(watch_outside)
            has_gaze_gt.append(not watch_outside)
            has_outside_gt.append(True)

        is_aux = [False] * len(boxes)

        if self.use_aux_heads_dataset and self.keys[index] in self.aux_keys:
            aux_head_boxes = _read_aux_head_boxes(
                self.X_aux.get_group(self.keys[index])
            )
            aux_head_boxes = _select_nonoverlapping_aux_boxes(
                boxes,
                aux_head_boxes,
                self.num_queries - len(boxes),
            )
            for aux_box in aux_head_boxes:
                boxes.append(aux_box)
                gaze_points.append(torch.zeros(1, 2))
                gaze_watch_outside.append(False)
                is_aux.append(True)
                has_gaze_gt.append(False)
                has_outside_gt.append(False)

        is_aux = torch.tensor(is_aux, dtype=torch.bool)
        has_gaze_gt = torch.tensor(has_gaze_gt, dtype=torch.bool)
        target = {
            "path": self.keys[index],
            "img_size": torch.tensor([img_height, img_width], dtype=torch.float32),
            "boxes": torch.stack(boxes),
            "gaze_points": torch.stack(gaze_points),
            "gaze_points_padding": (~has_gaze_gt).view(-1, 1),
            "gaze_watch_outside": torch.tensor(gaze_watch_outside, dtype=torch.long),
            "is_aux": is_aux,
            "has_gaze_gt": has_gaze_gt,
            "has_outside_gt": torch.tensor(has_outside_gt, dtype=torch.bool),
        }
        self._attach_priors(target, self.keys[index], img)

        img, target = self.transforms(img, target)
        return self._finalize_target(img, target, gaze_points_width=1)

    def _get_test_item(self, index):
        image_path = self._image_path(index)
        img = Image.open(image_path).convert("RGB")
        img_width, img_height = img.size

        boxes = []
        gaze_points = []
        gaze_points_padding = []
        gaze_watch_outside = []
        is_aux = []
        has_gaze_gt = []
        has_outside_gt = []

        for _, same_person_annotations in self.X.get_group(self.keys[index]).groupby("eye_x"):
            person_gaze_points = []
            for _, row in same_person_annotations.iterrows():
                person_gaze_points.append(
                    torch.tensor(
                        [row["gaze_x"] * img_width, row["gaze_y"] * img_height],
                        dtype=torch.float32,
                    )
                )

            row = same_person_annotations.iloc[-1]
            boxes.append(
                torch.tensor(
                    [
                        row["bbox_x_min"],
                        row["bbox_y_min"],
                        row["bbox_x_max"],
                        row["bbox_y_max"],
                    ],
                    dtype=torch.float32,
                )
            )

            padded_gaze_points = torch.full((20, 2), -1.0, dtype=torch.float32)
            padded_gaze_points[: len(person_gaze_points)] = torch.stack(person_gaze_points)
            points_padding = torch.ones((20,), dtype=torch.bool)
            points_padding[: len(person_gaze_points)] = False

            gaze_points.append(padded_gaze_points)
            gaze_points_padding.append(points_padding)
            gaze_watch_outside.append(False)
            is_aux.append(False)
            has_gaze_gt.append(True)
            has_outside_gt.append(False)

        primary_boxes = list(boxes)
        aux_head_boxes = []
        if (
            self.use_aux_heads_dataset or self.use_aux_faces_as_gaze_ignore
        ) and self.keys[index] in self.aux_keys:
            aux_head_boxes = _read_aux_head_boxes(
                self.X_aux.get_group(self.keys[index])
            )
        aux_head_boxes = _select_nonoverlapping_aux_boxes(
            primary_boxes,
            aux_head_boxes,
        )

        gaze_ignore_boxes = None
        if self.use_aux_faces_as_gaze_ignore:
            gaze_ignore_boxes = list(aux_head_boxes)

        if self.use_aux_heads_dataset:
            for aux_box in aux_head_boxes:
                boxes.append(aux_box)
                gaze_points.append(torch.full((20, 2), -1.0))
                gaze_points_padding.append(torch.ones((20,), dtype=torch.bool))
                gaze_watch_outside.append(False)
                is_aux.append(True)
                has_gaze_gt.append(False)
                has_outside_gt.append(False)

        target = {
            "path": self.keys[index],
            "img_size": torch.tensor([img_height, img_width], dtype=torch.float32),
            "boxes": torch.stack(boxes),
            "gaze_points": torch.stack(gaze_points),
            "gaze_points_padding": torch.stack(gaze_points_padding),
            "gaze_watch_outside": torch.tensor(gaze_watch_outside, dtype=torch.long),
            "is_aux": torch.tensor(is_aux, dtype=torch.bool),
            "has_gaze_gt": torch.tensor(has_gaze_gt, dtype=torch.bool),
            "has_outside_gt": torch.tensor(has_outside_gt, dtype=torch.bool),
        }
        if gaze_ignore_boxes is not None:
            target["gaze_ignore_boxes"] = (
                torch.stack(gaze_ignore_boxes)
                if gaze_ignore_boxes
                else torch.zeros((0, 4), dtype=torch.float32)
            )
        self._attach_priors(target, self.keys[index], img)

        img, target = self.transforms(img, target)
        return self._finalize_target(img, target, gaze_points_width=20)

    def _image_path(self, index):
        return os.path.join(self.data_dir, self.keys[index])

    def load_item(self, index):
        image_path = self._image_path(index)
        image = Image.open(image_path).convert("RGB")

        boxes = []
        if self.is_train_set:
            rows = self.X.get_group(self.keys[index])
            for _, row in rows.iterrows():
                boxes.append(
                    torch.tensor(
                        [
                            row["bbox_x_min"],
                            row["bbox_y_min"],
                            row["bbox_x_max"],
                            row["bbox_y_max"],
                        ],
                        dtype=torch.float32,
                    )
                )
        else:
            rows = self.X.get_group(self.keys[index])
            for _, same_person_annotations in rows.groupby("eye_x"):
                row = same_person_annotations.iloc[-1]
                boxes.append(
                    torch.tensor(
                        [
                            row["bbox_x_min"],
                            row["bbox_y_min"],
                            row["bbox_x_max"],
                            row["bbox_y_max"],
                        ],
                        dtype=torch.float32,
                    )
                )

        if self.use_aux_heads_dataset and self.keys[index] in self.aux_keys:
            aux_boxes = _read_aux_head_boxes(self.X_aux.get_group(self.keys[index]))
            limit = self.num_queries - len(boxes) if self.is_train_set else None
            boxes.extend(
                _select_nonoverlapping_aux_boxes(
                    boxes,
                    aux_boxes,
                    limit,
                )
            )

        return image, self._build_coco_target(index, boxes)


@register()
class VideoAttentionTargetDataset(_GazeDatasetMixin, Dataset):
    def __init__(
        self,
        data_dir: str,
        is_train: bool = True,
        num_queries: int = 20,
        gaze_heatmap_size: int = 64,
        gaze_heatmap_default_value: float = 0.0,
        use_aux_heads_dataset: bool = False,
        use_gaze_inside_only: bool = False,
        bbox_overflow_coeff: float = 0.1,
        bbox_jitter_prob: float = 0.5,
        bbox_jitter_max: float = 0.2,
        min_aux_faces_score: float = 0.9,
        image_size: int = 640,
        outside_heatmap_empty: bool = True,
        photometric_distort_p: float = 0.0,
        prior_saliency_dir: str = None,
        prior_objects_dir: str = None,
        prior_use_heads: bool = False,
        prior_object_score_threshold: float = 0.3,
        prior_head_score_threshold: float = 0.7,
        prior_map_size: int = None,
    ):
        self.data_dir = data_dir
        self.is_train_set = is_train
        self.num_queries = num_queries
        self.gaze_heatmap_size = gaze_heatmap_size
        self.gaze_heatmap_default_value = gaze_heatmap_default_value
        self.use_aux_heads_dataset = use_aux_heads_dataset
        self.bbox_overflow_coeff = bbox_overflow_coeff
        self.bbox_jitter_prob = bbox_jitter_prob
        self.bbox_jitter_max = bbox_jitter_max
        self.min_aux_faces_score = min_aux_faces_score
        self.image_size = image_size
        self.outside_heatmap_empty = outside_heatmap_empty
        self.has_gaze_watch_outside_label = is_train

        self.transforms = self._build_transforms(
            is_train=is_train,
            image_size=image_size,
            photometric_distort_p=photometric_distort_p,
        )

        self._prepare_dataset(use_gaze_inside_only)

        if self.use_aux_heads_dataset:
            self._prepare_aux_dataset()
        # VAT keys are relative to images/, and the saliency prior mirrors that tree.
        self._init_priors(
            data_dir,
            is_train,
            prior_saliency_dir=prior_saliency_dir,
            prior_objects_dir=prior_objects_dir,
            prior_use_heads=prior_use_heads,
            prior_object_score_threshold=prior_object_score_threshold,
            prior_head_score_threshold=prior_head_score_threshold,
            prior_map_size=prior_map_size,
            prior_image_subdir="images",
        )

    def set_epoch(self, epoch) -> None:
        self._epoch = epoch

    @property
    def epoch(self):
        return self._epoch

    # ------------------------------------------------------------------
    # Dataset preparation (ported from HGTTR VideoAttentionTarget.py)
    # ------------------------------------------------------------------

    def _prepare_dataset(self, use_gaze_inside_only: bool):
        labels_dir = os.path.join(
            self.data_dir,
            "annotations",
            "train" if self.is_train_set else "test",
        )

        frames = []
        for show_dir in sorted(glob.glob(os.path.join(labels_dir, "*"))):
            for sequence_path in sorted(glob.glob(os.path.join(show_dir, "*", "*.txt"))):
                df = pd.read_csv(
                    sequence_path,
                    header=None,
                    index_col=False,
                    names=[
                        "path",
                        "x_min",
                        "y_min",
                        "x_max",
                        "y_max",
                        "gaze_x",
                        "gaze_y",
                    ],
                )

                show_name = sequence_path.split("/")[-3]
                clip = sequence_path.split("/")[-2]

                df["path"] = df["path"].apply(
                    lambda p: os.path.join(show_name, clip, p)
                )

                if use_gaze_inside_only:
                    df = df[(df["gaze_x"] != -1) & (df["gaze_y"] != -1)]

                df["eye_x"] = (df["x_min"] + df["x_max"]) / 2
                df["eye_y"] = (df["y_min"] + df["y_max"]) / 2

                frames.extend(df.values.tolist())

        df = pd.DataFrame(
            frames,
            columns=[
                "path",
                "x_min",
                "y_min",
                "x_max",
                "y_max",
                "gaze_x",
                "gaze_y",
                "eye_x",
                "eye_y",
            ],
        )

        coords = torch.tensor(
            np.array(
                (
                    df["x_min"].values,
                    df["y_min"].values,
                    df["x_max"].values,
                    df["y_max"].values,
                )
            ).transpose(1, 0)
        )
        valid_bboxes = (coords[:, 2:] > coords[:, :2]).all(dim=1)
        df = df.loc[valid_bboxes.tolist(), :]

        df.reset_index(inplace=True)
        df = df.groupby("path")

        self.keys = list(df.groups.keys())
        self.X = df
        self.length = len(self.keys)

    def _prepare_aux_dataset(self):
        labels_path = os.path.join(
            self.data_dir,
            "train_heads.csv" if self.is_train_set else "test_heads.csv",
        )

        column_names = [
            "path",
            "score",
            "head_bbox_x_min",
            "head_bbox_y_min",
            "head_bbox_x_max",
            "head_bbox_y_max",
        ]

        df = pd.read_csv(
            labels_path,
            sep=",",
            names=column_names,
            usecols=column_names,
            skiprows=[0],
            index_col=False,
        )

        df = df[df["score"] >= self.min_aux_faces_score]

        coords = torch.tensor(
            np.array(
                (
                    df["head_bbox_x_min"].values,
                    df["head_bbox_y_min"].values,
                    df["head_bbox_x_max"].values,
                    df["head_bbox_y_max"].values,
                )
            ).transpose(1, 0)
        )
        valid_bboxes = (coords[:, 2:] > coords[:, :2]).all(dim=1)
        df = df.loc[valid_bboxes.tolist(), :]

        df.reset_index(inplace=True)
        df = df.groupby("path")

        self.X_aux = df
        self.aux_keys = list(df.groups.keys())

    def __len__(self):
        return self.length

    def _image_path(self, index):
        return os.path.join(self.data_dir, "images", self.keys[index])

    # ------------------------------------------------------------------
    # Train item (ported from HGTTR, adapted to edgegaze no-padding)
    # ------------------------------------------------------------------

    def _get_train_item(self, index):
        image_path = self._image_path(index)
        img = Image.open(image_path).convert("RGB")
        img_width, img_height = img.size

        boxes = []
        gaze_points = []
        gaze_points_padding = []
        gaze_watch_outside = []
        is_aux = []
        has_gaze_gt = []
        has_outside_gt = []
        for _, row in self.X.get_group(self.keys[index]).iterrows():
            box_x_min = row["x_min"]
            box_y_min = row["y_min"]
            box_x_max = row["x_max"]
            box_y_max = row["y_max"]

            box_width = box_x_max - box_x_min
            box_height = box_y_max - box_y_min
            box_x_min -= box_width * self.bbox_overflow_coeff
            box_y_min -= box_height * self.bbox_overflow_coeff
            box_x_max += box_width * self.bbox_overflow_coeff
            box_y_max += box_height * self.bbox_overflow_coeff

            if (
                self.bbox_jitter_prob > 0
                and self.bbox_jitter_max > 0
                and np.random.random_sample() <= self.bbox_jitter_prob
            ):
                jitter = np.random.random_sample() * self.bbox_jitter_max
                box_x_min -= box_width * jitter
                box_y_min -= box_height * jitter
                box_x_max += box_width * jitter
                box_y_max += box_height * jitter

            boxes.append(
                torch.FloatTensor([box_x_min, box_y_min, box_x_max, box_y_max])
            )

            gaze_x = row["gaze_x"]
            gaze_y = row["gaze_y"]
            # VAT gaze coords are already in pixel space
            gaze_points.append(torch.FloatTensor([gaze_x, gaze_y]).view(1, 2))
            watch_outside = gaze_x == -1 and gaze_y == -1
            gaze_points_padding.append(torch.tensor([watch_outside], dtype=torch.bool))
            gaze_watch_outside.append(watch_outside)
            is_aux.append(False)
            has_gaze_gt.append(not watch_outside)
            has_outside_gt.append(True)

        if self.use_aux_heads_dataset and self.keys[index] in self.aux_keys:
            aux_head_boxes = _read_aux_head_boxes(
                self.X_aux.get_group(self.keys[index]),
                overflow_coeff=self.bbox_overflow_coeff,
            )
            aux_head_boxes = _select_nonoverlapping_aux_boxes(
                boxes,
                aux_head_boxes,
                self.num_queries - len(boxes),
            )
            for aux_box in aux_head_boxes:
                boxes.append(aux_box)
                gaze_points.append(torch.zeros((1, 2), dtype=torch.float32))
                gaze_points_padding.append(torch.ones((1,), dtype=torch.bool))
                gaze_watch_outside.append(False)
                is_aux.append(True)
                has_gaze_gt.append(False)
                has_outside_gt.append(False)

        if np.random.random_sample() <= 0.5:
            img = adjust_brightness(img, brightness_factor=np.random.uniform(0.5, 1.5))
            img = adjust_contrast(img, contrast_factor=np.random.uniform(0.5, 1.5))
            img = adjust_saturation(img, saturation_factor=np.random.uniform(0, 1.5))

        target = {
            "path": self.keys[index],
            "img_size": torch.FloatTensor([img_height, img_width]),
            "boxes": torch.stack(boxes),
            "gaze_points": torch.stack(gaze_points),
            "gaze_points_padding": torch.stack(gaze_points_padding),
            "gaze_watch_outside": torch.tensor(gaze_watch_outside, dtype=torch.long),
            "is_aux": torch.tensor(is_aux, dtype=torch.bool),
            "has_gaze_gt": torch.tensor(has_gaze_gt, dtype=torch.bool),
            "has_outside_gt": torch.tensor(has_outside_gt, dtype=torch.bool),
        }

        self._attach_priors(target, self.keys[index], img)
        img, target = self.transforms(img, target)
        return self._finalize_target(img, target, gaze_points_width=1)

    # ------------------------------------------------------------------
    # Test item (ported from HGTTR, adapted to edgegaze convention)
    # ------------------------------------------------------------------

    def _get_test_item(self, index):
        image_path = self._image_path(index)
        img = Image.open(image_path).convert("RGB")
        img_width, img_height = img.size

        boxes = []
        gaze_points = []
        gaze_points_padding = []
        gaze_watch_outside = []
        is_aux = []
        has_gaze_gt = []
        has_outside_gt = []

        for _, same_person in self.X.get_group(self.keys[index]).groupby("eye_x"):
            sp_gaze_points = []
            sp_gaze_outside = []
            for _, row in same_person.iterrows():
                sp_gaze_points.append(
                    torch.FloatTensor([row["gaze_x"], row["gaze_y"]])
                )
                sp_gaze_outside.append(row["gaze_x"] == -1 and row["gaze_y"] == -1)

            row = same_person.iloc[-1]
            boxes.append(
                torch.FloatTensor(
                    [row["x_min"], row["y_min"], row["x_max"], row["y_max"]]
                )
            )

            padded = torch.full((20, 2), -1.0, dtype=torch.float32)
            padded[: len(sp_gaze_points)] = torch.stack(sp_gaze_points)
            p_padding = torch.ones((20,), dtype=torch.bool)
            p_padding[: len(sp_gaze_points)] = torch.tensor(
                sp_gaze_outside,
                dtype=torch.bool,
            )

            gaze_points.append(padded)
            gaze_points_padding.append(p_padding)
            watch_outside = (
                torch.tensor(sp_gaze_outside, dtype=torch.bool).sum()
                > len(sp_gaze_outside) / 2
            )
            gaze_watch_outside.append(watch_outside.item())
            is_aux.append(False)
            has_gaze_gt.append(not watch_outside.item() and (~p_padding).any().item())
            has_outside_gt.append(True)

        if self.use_aux_heads_dataset and self.keys[index] in self.aux_keys:
            aux_head_boxes = _read_aux_head_boxes(
                self.X_aux.get_group(self.keys[index])
            )
            aux_head_boxes = _select_nonoverlapping_aux_boxes(
                boxes,
                aux_head_boxes,
                self.num_queries - len(boxes),
            )
            for aux_box in aux_head_boxes:
                boxes.append(aux_box)
                gaze_points.append(torch.full((20, 2), -1.0))
                gaze_points_padding.append(torch.ones((20,), dtype=torch.bool))
                gaze_watch_outside.append(False)
                is_aux.append(True)
                has_gaze_gt.append(False)
                has_outside_gt.append(False)

        target = {
            "path": self.keys[index],
            "img_size": torch.FloatTensor([img_height, img_width]),
            "boxes": torch.stack(boxes),
            "gaze_points": torch.stack(gaze_points),
            "gaze_points_padding": torch.stack(gaze_points_padding),
            "gaze_watch_outside": torch.tensor(gaze_watch_outside, dtype=torch.long),
            "is_aux": torch.tensor(is_aux, dtype=torch.bool),
            "has_gaze_gt": torch.tensor(has_gaze_gt, dtype=torch.bool),
            "has_outside_gt": torch.tensor(has_outside_gt, dtype=torch.bool),
        }

        self._attach_priors(target, self.keys[index], img)
        img, target = self.transforms(img, target)
        return self._finalize_target(img, target, gaze_points_width=20)

    def load_item(self, index):
        image_path = self._image_path(index)
        image = Image.open(image_path).convert("RGB")

        boxes = []
        if self.is_train_set:
            rows = self.X.get_group(self.keys[index])
            for _, row in rows.iterrows():
                boxes.append(
                    torch.tensor(
                        [
                            row["x_min"],
                            row["y_min"],
                            row["x_max"],
                            row["y_max"],
                        ],
                        dtype=torch.float32,
                    )
                )
        else:
            rows = self.X.get_group(self.keys[index])
            for _, same_person in rows.groupby("eye_x"):
                row = same_person.iloc[-1]
                boxes.append(
                    torch.tensor(
                        [
                            row["x_min"],
                            row["y_min"],
                            row["x_max"],
                            row["y_max"],
                        ],
                        dtype=torch.float32,
                    )
                )

        if self.use_aux_heads_dataset and self.keys[index] in self.aux_keys:
            aux_boxes = _read_aux_head_boxes(self.X_aux.get_group(self.keys[index]))
            boxes.extend(
                _select_nonoverlapping_aux_boxes(
                    boxes,
                    aux_boxes,
                    self.num_queries - len(boxes),
                )
            )

        return image, self._build_coco_target(index, boxes)


class _SinglePointGazeEvalDataset(_GazeDatasetMixin, Dataset):
    """Shared machinery for evaluation-only gaze datasets in which every
    annotated person carries at most one gaze point plus an inside/outside
    label (GOO-Real, ChildPlay-Gaze).

    Sub-classes implement ``_load_frames`` and return a list of
    ``(relative_image_path, persons)``; each person is a dict with

    ``box``            xyxy head box in image pixels (float tensor [4])
    ``gaze``           (x, y) gaze point in image pixels, or ``None``
    ``watch_outside``  True when the target lies outside the frame
    ``scored``         True when the person carries a standard in/out label and
                       therefore participates in matching and in the metrics

    Target construction mirrors ``VideoAttentionTargetDataset._get_test_item``
    so that ``GazeCocoEvaluation`` can consume both datasets unchanged. Persons
    with ``scored=False`` (e.g. ChildPlay ``gaze_shift``) are either dropped or
    kept as auxiliary heads (``is_aux=True`` with both supervision flags off):
    the evaluator then excludes them from the Hungarian matching and from every
    gaze metric, exactly as it treats pseudo-labelled auxiliary faces. Frames
    without any scored person are skipped.
    """

    gaze_points_width = 20

    def __init__(
        self,
        data_dir: str,
        is_train: bool = False,
        num_queries: int = 20,
        gaze_heatmap_size: int = 64,
        gaze_heatmap_default_value: float = 1.0,
        image_size: int = 640,
        outside_heatmap_empty: bool = True,
        include_unscored_heads_as_aux: bool = True,
        max_images: int = None,
    ):
        if is_train:
            raise ValueError(
                f"{type(self).__name__} is an evaluation-only dataset "
                "(is_train must be False)"
            )
        self.data_dir = data_dir
        self.is_train_set = False
        self.num_queries = num_queries
        self.gaze_heatmap_size = gaze_heatmap_size
        self.gaze_heatmap_default_value = gaze_heatmap_default_value
        self.image_size = image_size
        self.outside_heatmap_empty = outside_heatmap_empty
        self.include_unscored_heads_as_aux = include_unscored_heads_as_aux
        self.use_priors = False
        self.transforms = self._build_transforms(is_train=False, image_size=image_size)

        frames, skipped = self._load_frames()
        if max_images is not None:
            frames = frames[: int(max_images)]
        if not frames:
            raise ValueError(f"{type(self).__name__}: no evaluable frames under {data_dir}")
        self.frames = frames
        self.num_frames_without_scored_person = skipped
        self.keys = [path for path, _ in frames]
        self.length = len(frames)

    # -- to be provided by sub-classes ------------------------------------
    def _load_frames(self):
        raise NotImplementedError

    # -- Dataset protocol --------------------------------------------------
    def __len__(self):
        return self.length

    def _image_path(self, index):
        return os.path.join(self.data_dir, self.keys[index])

    def set_epoch(self, epoch) -> None:
        self._epoch = epoch

    def _split_persons(self, persons):
        scored = [person for person in persons if person["scored"]]
        unscored = [person for person in persons if not person["scored"]]
        primary_boxes = [person["box"] for person in scored]
        aux_boxes = []
        if self.include_unscored_heads_as_aux and unscored:
            aux_boxes = _select_nonoverlapping_aux_boxes(
                primary_boxes,
                [person["box"] for person in unscored],
                self.num_queries - len(primary_boxes),
            )
        return scored, aux_boxes

    def _get_train_item(self, index):
        raise RuntimeError("evaluation-only dataset")

    def _get_test_item(self, index):
        path, persons = self.frames[index]
        img = Image.open(self._image_path(index)).convert("RGB")
        img_width, img_height = img.size
        scored, aux_boxes = self._split_persons(persons)

        width = self.gaze_points_width
        boxes, gaze_points, gaze_points_padding = [], [], []
        gaze_watch_outside, is_aux, has_gaze_gt, has_outside_gt = [], [], [], []
        for person in scored:
            boxes.append(person["box"].clone())
            padded = torch.full((width, 2), -1.0, dtype=torch.float32)
            padding = torch.ones((width,), dtype=torch.bool)
            watch_outside = bool(person["watch_outside"])
            if person["gaze"] is not None and not watch_outside:
                padded[0] = torch.tensor(person["gaze"], dtype=torch.float32)
                padding[0] = False
            gaze_points.append(padded)
            gaze_points_padding.append(padding)
            gaze_watch_outside.append(watch_outside)
            is_aux.append(False)
            has_gaze_gt.append(bool((~padding).any()))
            has_outside_gt.append(True)
        for box in aux_boxes:
            boxes.append(box.clone())
            gaze_points.append(torch.full((width, 2), -1.0, dtype=torch.float32))
            gaze_points_padding.append(torch.ones((width,), dtype=torch.bool))
            gaze_watch_outside.append(False)
            is_aux.append(True)
            has_gaze_gt.append(False)
            has_outside_gt.append(False)

        target = {
            "path": path,
            "img_size": torch.FloatTensor([img_height, img_width]),
            "boxes": torch.stack(boxes),
            "gaze_points": torch.stack(gaze_points),
            "gaze_points_padding": torch.stack(gaze_points_padding),
            "gaze_watch_outside": torch.tensor(gaze_watch_outside, dtype=torch.long),
            "is_aux": torch.tensor(is_aux, dtype=torch.bool),
            "has_gaze_gt": torch.tensor(has_gaze_gt, dtype=torch.bool),
            "has_outside_gt": torch.tensor(has_outside_gt, dtype=torch.bool),
        }
        img, target = self.transforms(img, target)
        return self._finalize_target(img, target, gaze_points_width=width)

    def load_item(self, index):
        # Only ``.size`` is consumed by the COCO converter; ``Image.open`` reads
        # the header lazily, so the pixels are never decoded here.
        image = Image.open(self._image_path(index))
        scored, aux_boxes = self._split_persons(self.frames[index][1])
        boxes = [person["box"].clone() for person in scored] + [
            box.clone() for box in aux_boxes
        ]
        return image, self._build_coco_target(index, boxes)


@register()
class GOORealDataset(_SinglePointGazeEvalDataset):
    """GOO-Real (Tomas et al., CVPRW 2021) in the official pickle layout
    (``upeee/GOO-GAZE2021`` ``dataset/gooreal-download.txt``).

    Every image shows one person whose head box is the last entry of
    ``ann.bboxes`` (label -1) and whose gaze point is ``(gaze_cx, gaze_cy)``.
    All annotations live in a 640x480 frame while the images are 1920x1080,
    so coordinates are rescaled per image by ``width/640`` and ``height/480``.
    Every target is inside the frame, hence ``gaze_watch_outside`` is always 0
    and the in/out AP is degenerate on this dataset (leave it disabled).
    """

    SPLIT_PICKLES = {
        "testdense": "testrealhumansNew.pickle",
        "testsparse": "testrealhumansSparsedNew.pickle",
        "val": "valrealhumansNew.pickle",
        "oneshot": "oneshotrealhumansNew.pickle",
    }
    ANNOTATION_SIZE = (640.0, 480.0)

    def __init__(self, data_dir: str, split: str = "testdense", **kwargs):
        if split not in self.SPLIT_PICKLES:
            raise ValueError(
                f"split must be one of {tuple(self.SPLIT_PICKLES)}, got {split!r}"
            )
        self.split = split
        super().__init__(data_dir, **kwargs)

    def _load_frames(self):
        pickle_path = os.path.join(self.data_dir, self.SPLIT_PICKLES[self.split])
        with open(pickle_path, "rb") as handle:
            records = pickle.load(handle)

        ann_w, ann_h = self.ANNOTATION_SIZE
        frames = []
        for record in records:
            scale_x = float(record["width"]) / ann_w
            scale_y = float(record["height"]) / ann_h
            bboxes = record["ann"]["bboxes"]
            labels = record["ann"]["labels"]
            if not bboxes or labels[-1] not in (-1, 25):
                raise ValueError(
                    f"{record['filename']}: last box is not the head (label {labels[-1]})"
                )
            x_min, y_min, x_max, y_max = bboxes[-1]
            box = torch.tensor(
                [x_min * scale_x, y_min * scale_y, x_max * scale_x, y_max * scale_y],
                dtype=torch.float32,
            )
            if not (box[2] > box[0] and box[3] > box[1]):
                raise ValueError(f"{record['filename']}: degenerate head box {bboxes[-1]}")
            gaze = (float(record["gaze_cx"]) * scale_x, float(record["gaze_cy"]) * scale_y)
            frames.append(
                (
                    record["filename"],
                    [dict(box=box, gaze=gaze, watch_outside=False, scored=True)],
                )
            )
        frames.sort(key=lambda item: item[0])
        return frames, 0


@register()
class ChildPlayGazeDataset(_SinglePointGazeEvalDataset):
    """ChildPlay-Gaze (Tafasca et al., ICCV 2023) in the official layout:
    ``annotations/<split>/<clip>.csv`` and ``images/<clip>/<video>_<frame>.jpg``
    produced by the dataset's ``extract-clips-from-videos.py``.

    ``gaze_class`` has six values. Only ``inside_visible`` (gaze point present)
    and ``outside_frame`` correspond to the standard in/out label; they are the
    default ``scored_gaze_classes``. The remaining classes (``gaze_shift``,
    ``inside_occluded``, ``inside_uncertain``, ``eyes_closed``) carry neither a
    gaze point nor an in/out label and are excluded from matching and metrics,
    following the ChildPlay evaluation practice of e.g. GazeMoE.
    """

    STANDARD_CLASSES = ("inside_visible", "outside_frame")

    def __init__(
        self,
        data_dir: str,
        split: str = "test",
        scored_gaze_classes=STANDARD_CLASSES,
        **kwargs,
    ):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be train/val/test, got {split!r}")
        self.split = split
        self.scored_gaze_classes = tuple(scored_gaze_classes)
        for name in self.scored_gaze_classes:
            if name not in self.STANDARD_CLASSES:
                raise ValueError(
                    f"scored_gaze_classes may only contain {self.STANDARD_CLASSES}, "
                    f"got {name!r} (other classes have no gaze point / in-out label)"
                )
        super().__init__(data_dir, **kwargs)

    @staticmethod
    def _frame_relative_path(clip, frame_number):
        video_id, interval = clip.rsplit("_", 1)
        interval = interval.replace("-downsampled", "")
        frame_start = int(interval.split("-")[0])
        return f"images/{clip}/{video_id}_{frame_start + int(frame_number) - 1}.jpg"

    def _load_frames(self):
        annotation_dir = os.path.join(self.data_dir, "annotations", self.split)
        csv_paths = sorted(glob.glob(os.path.join(annotation_dir, "*.csv")))
        if not csv_paths:
            raise FileNotFoundError(f"no annotation csv under {annotation_dir}")

        frames = []
        skipped = 0
        for csv_path in csv_paths:
            df = pd.read_csv(csv_path)
            for (clip, frame_number), rows in df.groupby(["clip", "frame"], sort=True):
                persons = []
                for row in rows.itertuples(index=False):
                    x_min = float(row.bbox_x)
                    y_min = float(row.bbox_y)
                    x_max = x_min + float(row.bbox_width)
                    y_max = y_min + float(row.bbox_height)
                    if not (x_max > x_min and y_max > y_min):
                        continue
                    gaze_class = str(row.gaze_class)
                    scored = gaze_class in self.scored_gaze_classes
                    watch_outside = gaze_class == "outside_frame"
                    gaze = None
                    if gaze_class == "inside_visible":
                        if float(row.gaze_x) < 0 or float(row.gaze_y) < 0:
                            raise ValueError(
                                f"{clip} frame {frame_number}: inside_visible without gaze point"
                            )
                        gaze = (float(row.gaze_x), float(row.gaze_y))
                    persons.append(
                        dict(
                            box=torch.tensor([x_min, y_min, x_max, y_max], dtype=torch.float32),
                            gaze=gaze,
                            watch_outside=watch_outside,
                            scored=scored,
                            is_child=bool(int(row.is_child)),
                            gaze_class=gaze_class,
                        )
                    )
                if not any(person["scored"] for person in persons):
                    skipped += 1
                    continue
                frames.append((self._frame_relative_path(clip, frame_number), persons))
        frames.sort(key=lambda item: item[0])
        return frames, skipped
