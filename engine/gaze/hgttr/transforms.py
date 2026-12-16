# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Transforms and data augmentation for both image + bbox.
"""

import random

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.v2 as TV2
import torchvision.transforms.functional as F

from .utils.box_ops import box_xyxy_to_cxcywh

# Every box-like target key that must follow the image through crop / resize /
# flip / normalise. The prior_* keys are training-time Scene-Attention-Field
# priors (see engine/gaze/dataset.py) and stay image-level (not per face).
BOX_KEYS = ["boxes", "gaze_ignore_boxes", "prior_object_boxes", "prior_head_boxes"]
# Dense image-like prior (PIL 'F' image) that gets the same geometric ops as the image.
DENSE_KEYS = ["prior_saliency"]


class RandomPhotometricDistort(object):
    def __init__(
        self,
        brightness=(0.875, 1.125),
        contrast=(0.5, 1.5),
        saturation=(0.5, 1.5),
        hue=(-0.05, 0.05),
        p=0.5,
    ):
        self.transform = TV2.RandomPhotometricDistort(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue,
            p=p,
        )

    def __call__(self, img, target):
        return self.transform(img), target


def crop(image, target, p=0.5):
    if np.random.random_sample() > p:
        return image, target

    if target["boxes"] is None or target["gaze_points"] is None:
        return image, target

    w, h = image.size
    gaze_points = target["gaze_points"]
    boxes = target["boxes"]

    gaze_points_padding = target.get("gaze_points_padding")
    if gaze_points_padding is None:
        valid_gaze_points = gaze_points.reshape(-1, 2)
    else:
        valid_gaze_points = gaze_points[~gaze_points_padding.bool()]

    x_coord_parts = [boxes[:, 0], boxes[:, 2]]
    y_coord_parts = [boxes[:, 1], boxes[:, 3]]
    if valid_gaze_points.numel() > 0:
        x_coord_parts.insert(0, valid_gaze_points[:, 0])
        y_coord_parts.insert(0, valid_gaze_points[:, 1])

    x_coords = torch.cat(x_coord_parts, dim=0)
    y_coords = torch.cat(y_coord_parts, dim=0)

    crop_x_min = x_coords.min().item()
    crop_y_min = y_coords.min().item()
    crop_x_max = x_coords.max().item()
    crop_y_max = y_coords.max().item()

    if crop_x_min >= 0:
        crop_x_min = np.random.uniform(0, crop_x_min)
    if crop_y_min >= 0:
        crop_y_min = np.random.uniform(0, crop_y_min)

    crop_width_min = crop_x_max - crop_x_min
    crop_height_min = crop_y_max - crop_y_min
    crop_width_max = w - crop_x_min
    crop_height_max = h - crop_y_min

    crop_width = np.random.uniform(crop_width_min, crop_width_max)
    crop_height = np.random.uniform(crop_height_min, crop_height_max)

    cropped_image = F.crop(image, crop_y_min, crop_x_min, crop_height, crop_width)

    offset_x, offset_y = crop_x_min, crop_y_min

    target = target.copy()
    for dense_name in DENSE_KEYS:
        if dense_name in target:
            target[dense_name] = F.crop(
                target[dense_name], crop_y_min, crop_x_min, crop_height, crop_width
            )

    for box_name in BOX_KEYS:
        if box_name in target:
            boxes = target[box_name]
            boxes = boxes - torch.FloatTensor(
                [offset_x, offset_y, offset_x, offset_y]
            ).to(boxes.device)
            target[box_name] = boxes

    for point_name in ["gaze_points"]:
        if point_name in target:
            points = target[point_name]
            points = points - torch.FloatTensor([offset_x, offset_y]).to(points.device)
            target[point_name] = points

    h, w = crop_height, crop_width
    target["img_size"] = torch.tensor([h, w])

    return cropped_image, target


def resize(image, target, size, max_size=None):
    def get_size_with_aspect_ratio(image_size, size, max_size=None):
        w, h = image_size
        if max_size is not None:
            min_original_size = float(min((w, h)))
            max_original_size = float(max((w, h)))
            if max_original_size / min_original_size * size > max_size:
                size = int(round(max_size * min_original_size / max_original_size))

        if (w <= h and w == size) or (h <= w and h == size):
            return h, w

        if w < h:
            ow = size
            oh = int(size * h / w)
        else:
            oh = size
            ow = int(size * w / h)

        return oh, ow

    def get_size(image_size, size, max_size=None):
        if isinstance(size, (list, tuple)):
            return size[::-1]
        return get_size_with_aspect_ratio(image_size, size, max_size)

    size = get_size(image.size, size, max_size)
    rescaled_image = F.resize(image, size)

    if target is None:
        return rescaled_image, None

    ratios = tuple(
        float(s) / float(s_orig) for s, s_orig in zip(rescaled_image.size, image.size)
    )
    ratio_width, ratio_height = ratios

    target = target.copy()
    for dense_name in DENSE_KEYS:
        if dense_name in target:
            target[dense_name] = F.resize(target[dense_name], size)

    if target["boxes"] is not None and target["gaze_points"] is not None:
        for box_name in BOX_KEYS:
            if box_name in target:
                boxes = target[box_name]
                boxes = boxes * torch.FloatTensor(
                    [ratio_width, ratio_height, ratio_width, ratio_height]
                ).to(boxes.device)
                target[box_name] = boxes

        for point_name in ["gaze_points"]:
            if point_name in target:
                points = target[point_name]
                points = points * torch.FloatTensor([ratio_width, ratio_height]).to(
                    points.device
                )
                target[point_name] = points

    h, w = size
    target["img_size"] = torch.tensor([h, w])

    return rescaled_image, target


def hflip(image, target):
    flipped_image = F.hflip(image)

    if target["boxes"] is None or target["gaze_points"] is None:
        return flipped_image, target

    w, h = image.size

    target = target.copy()
    for dense_name in DENSE_KEYS:
        if dense_name in target:
            target[dense_name] = F.hflip(target[dense_name])
    for box_name in BOX_KEYS:
        if box_name in target:
            boxes = target[box_name]
            boxes = boxes[:, [2, 1, 0, 3]] * torch.as_tensor(
                [-1, 1, -1, 1]
            ) + torch.as_tensor([w, 0, w, 0])
            target[box_name] = boxes

    for point_name in ["gaze_points"]:
        if point_name in target:
            points = target[point_name]
            points = points[:, :, [0, 1]] * torch.as_tensor([-1, 1]) + torch.as_tensor(
                [w, 0]
            )
            target[point_name] = points

    return flipped_image, target


class RandomResize(object):
    def __init__(self, sizes, max_size=None):
        assert isinstance(sizes, (list, tuple))
        self.sizes = sizes
        self.max_size = max_size

    def __call__(self, img, target=None):
        size = random.choice(self.sizes)
        return resize(img, target, size, self.max_size)


class RandomCrop(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img, target=None):
        return crop(img, target, p=self.p)


class RandomErasing(object):
    def __init__(self, *args, **kwargs):
        self.eraser = T.RandomErasing(*args, **kwargs)

    def __call__(self, img, target):
        return self.eraser(img), target


class RandomHorizontalFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img, target):
        if random.random() < self.p:
            return hflip(img, target)
        return img, target


class ToTensor(object):
    def __call__(self, img, target):
        return F.to_tensor(img), target


class Normalize(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, image, target=None):
        image = F.normalize(image, mean=self.mean, std=self.std)
        if target is None:
            return image, None

        if target["boxes"] is None or target["gaze_points"] is None:
            return image, target

        target = target.copy()
        h, w = image.shape[-2:]
        for box_name in BOX_KEYS:
            if box_name in target:
                boxes = target[box_name]
                boxes = boxes / torch.FloatTensor([w, h, w, h]).to(boxes.device)
                boxes = box_xyxy_to_cxcywh(boxes)
                target[box_name] = boxes

        for point_name in ["gaze_points"]:
            if point_name in target:
                points = target[point_name]
                points = points / torch.FloatTensor([w, h]).to(points.device)
                target[point_name] = points

        return image, target


class RandomSelect(object):
    """
    Randomly selects between transforms1 and transforms2,
    with probability p for transforms1 and (1 - p) for transforms2
    """

    def __init__(self, transforms1, transforms2, p=0.5):
        self.transforms1 = transforms1
        self.transforms2 = transforms2
        self.p = p

    def __call__(self, img, target):
        if random.random() < self.p:
            return self.transforms1(img, target)
        return self.transforms2(img, target)


class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target

    def __repr__(self):
        format_string = self.__class__.__name__ + "("
        for t in self.transforms:
            format_string += "\n"
            format_string += "    {0}".format(t)
        format_string += "\n)"
        return format_string
