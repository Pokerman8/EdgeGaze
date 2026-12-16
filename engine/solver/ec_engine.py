"""
EdgeCrafter: Compact ViTs for Edge Dense Prediction via Task-Specialized Distillation
Copyright (c) 2026 The EdgeCrafter Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DETR (https://github.com/facebookresearch/detr/blob/main/engine.py)
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
"""


import math
from typing import Iterable

import torch
from torch.cuda.amp.grad_scaler import GradScaler

from ..gaze.reporting import (
    CORE_LOSS_KEYS,
    named_learning_rates,
    select_step_wandb_losses,
)
from ..misc import MetricLogger, SmoothedValue, dist_utils
from ..optim import ModelEMA


def train_one_epoch(self_lr_scheduler, lr_scheduler, model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, **kwargs):
    model.train()
    criterion.train()
    metric_logger = MetricLogger(
        delimiter="  ",
        display_keys=("lr", "loss", *CORE_LOSS_KEYS),
    )
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)

    print_freq = kwargs.get('print_freq', 10)
    writer = kwargs.get('writer', None)

    ema :ModelEMA = kwargs.get('ema', None)
    scaler :GradScaler = kwargs.get('scaler', None)
    lr_warmup_scheduler = kwargs.get('lr_warmup_scheduler', None)

    limit_train_batches = kwargs.get('limit_train_batches', 1.0)
    total_batches = len(data_loader)
    max_batches = max(1, int(total_batches * limit_train_batches))

    cur_iters = epoch * total_batches

    for i, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        if i >= max_batches:
            break
        samples = samples.to(device)
        targets = [
            {k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()}
            for t in targets
        ]
        global_step = epoch * len(data_loader) + i
        metas = dict(epoch=epoch, step=i, global_step=global_step, epoch_step=len(data_loader))

        if scaler is not None:
            with torch.autocast(device_type=str(device), cache_enabled=True):
                outputs = model(samples, targets=targets)

            with torch.autocast(device_type=str(device), enabled=False):
                loss_dict = criterion(outputs, targets, **metas)
        else:
            outputs = model(samples, targets=targets)
            loss_dict = criterion(outputs, targets, **metas)

        loss = sum(loss_dict.values())
        loss_dict_reduced = dist_utils.reduce_dict(loss_dict)
        loss_value = sum(loss_dict_reduced.values())
        if not math.isfinite(loss_value):
            raise FloatingPointError(
                f"Non-finite training loss {loss_value}: {loss_dict_reduced}"
            )

        optimizer.zero_grad()
        if scaler is None:
            loss.backward()
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            if max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            scaler.step(optimizer)
            scaler.update()

        # ema
        if ema is not None:
            ema.update(model)

        if self_lr_scheduler:
            optimizer = lr_scheduler.step(cur_iters + i, optimizer)
        else:
            if lr_warmup_scheduler is not None:
                lr_warmup_scheduler.step()

        metric_logger.update(loss=loss_value, **loss_dict_reduced)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        if writer and dist_utils.is_main_process() and global_step % 10 == 0:
            writer.log_scalars(
                select_step_wandb_losses(loss_value, loss_dict_reduced),
                prefix='Loss',
                step=global_step,
                step_metric='train/global_step',
            )
            writer.log_scalars(
                named_learning_rates(optimizer.param_groups),
                prefix='Lr',
                step=global_step,
                step_metric='train/global_step',
            )

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
