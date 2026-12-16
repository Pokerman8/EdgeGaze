import math

import torch
from torchmetrics.functional import average_precision

from .....core import register
from ._records import synchronize_image_records


@register()
class GazeWatchOutsideAP:
    def __init__(self, metric_name: str = "gaze_watch_outside_ap"):
        super().__init__()

        self.metric_name = metric_name
        self.records = {}

    def reset_metrics(self):
        self.records = {}

    def synchronize_between_processes(self):
        self.records = synchronize_image_records(self.records)

    def get_metrics(self):
        scores = []
        targets = []
        for image_records in self.records.values():
            for score, target in image_records:
                scores.append(score)
                targets.append(target)
        if not targets or not any(targets):
            value = math.nan
        else:
            value = average_precision(
                torch.tensor(scores),
                torch.tensor(targets),
                task="binary",
            ).item()
        return {self.metric_name: value}

    @torch.no_grad()
    def __call__(self, outputs, targets, indices, **kwargs):
        for batch_idx, (target, (src_indices, target_indices)) in enumerate(
            zip(targets, indices)
        ):
            image_records = []
            for src_idx, target_idx in zip(src_indices, target_indices):
                score = outputs["pred_gaze_watch_outside"][batch_idx, src_idx]
                label = target["gaze_watch_outside"][target_idx]
                image_records.append((float(score.item()), int(label.item())))
            self.records[int(target["image_id"].item())] = image_records
