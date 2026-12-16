"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""


from collections import Counter

import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

from ..core import register

__all__ = [
    'AdamW',
    'SGD',
    'Adam',
    'MultiStepLR',
    'CosineAnnealingLR',
    'OneCycleLR',
    'LambdaLR',
    'SelectiveMultiStepLR',
    'SelectiveFreezeMultiStepLR',
]



SGD = register()(optim.SGD)
Adam = register()(optim.Adam)
AdamW = register()(optim.AdamW)


MultiStepLR = register()(lr_scheduler.MultiStepLR)
CosineAnnealingLR = register()(lr_scheduler.CosineAnnealingLR)
OneCycleLR = register()(lr_scheduler.OneCycleLR)
LambdaLR = register()(lr_scheduler.LambdaLR)


@register()
class SelectiveMultiStepLR(lr_scheduler.LRScheduler):
    def __init__(
        self,
        optimizer,
        milestones,
        gamma=0.1,
        group_names=None,
        last_epoch=-1,
    ):
        self.milestones = Counter(milestones)
        self.gamma = gamma
        self.group_names = set(group_names or [])
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch not in self.milestones:
            return [group["lr"] for group in self.optimizer.param_groups]

        factor = self.gamma ** self.milestones[self.last_epoch]
        updated_lrs = []
        for group in self.optimizer.param_groups:
            if not self.group_names or group.get("name") in self.group_names:
                updated_lrs.append(group["lr"] * factor)
            else:
                updated_lrs.append(group["lr"])
        return updated_lrs


@register()
class SelectiveFreezeMultiStepLR(lr_scheduler.LRScheduler):
    def __init__(
        self,
        optimizer,
        milestones,
        gamma=0.1,
        decay_group_names=None,
        freeze_group_names=None,
        last_epoch=-1,
    ):
        self.milestones = Counter(milestones)
        self.gamma = gamma
        self.decay_group_names = set(decay_group_names or [])
        self.freeze_group_names = set(freeze_group_names or [])
        self._frozen_group_ids = set()
        super().__init__(optimizer, last_epoch)

    def _freeze_group(self, group_id, group):
        if group_id in self._frozen_group_ids:
            return
        group["lr"] = 0.0
        group["weight_decay"] = 0.0
        for param in group["params"]:
            param.requires_grad_(False)
        self._frozen_group_ids.add(group_id)

    def get_lr(self):
        if self.last_epoch not in self.milestones:
            return [group["lr"] for group in self.optimizer.param_groups]

        factor = self.gamma ** self.milestones[self.last_epoch]
        updated_lrs = []
        for group_id, group in enumerate(self.optimizer.param_groups):
            group_name = group.get("name")
            if group_name in self.freeze_group_names:
                self._freeze_group(group_id, group)
                updated_lrs.append(0.0)
            elif group_name in self.decay_group_names:
                updated_lrs.append(group["lr"] * factor)
            else:
                updated_lrs.append(group["lr"])
        return updated_lrs
