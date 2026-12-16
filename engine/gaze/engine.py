import math

import torch

from ..misc import MetricLogger, SmoothedValue, dist_utils
from .reporting import CORE_LOSS_KEYS
from .visualization import (
    load_fixed_visualization_samples,
    render_gaze_heatmap_predictions,
    render_gaze_prediction_panels,
)


@torch.no_grad()
def _log_fixed_validation_images(
    model,
    evaluator,
    data_loader,
    device,
    writer,
    epoch,
    visualization_cfg,
):
    gazefollow_paths = visualization_cfg["val_gazefollow_image_paths"]
    web_image_paths = visualization_cfg["val_web_image_paths"]
    groups = load_fixed_visualization_samples(
        data_loader.dataset,
        gazefollow_paths,
        web_image_paths,
    )
    model = dist_utils.de_model(model)
    titles = {
        "gazefollow": [
            f"GazeFollow example {index + 1}"
            for index in range(len(gazefollow_paths))
        ],
        "web": [
            f"Web example {index + 1}"
            for index in range(len(web_image_paths))
        ],
    }

    for group_name, (samples, targets) in groups.items():
        samples = samples.to(device)
        if targets is not None:
            targets = [
                {
                    key: value.to(device) if torch.is_tensor(value) else value
                    for key, value in target.items()
                }
                for target in targets
            ]
        outputs = model(samples)
        gaze_heatmap_size = int(
            round(outputs["pred_gaze_heatmap"].shape[-1] ** 0.5)
        )
        rendered_images = render_gaze_prediction_panels(
            samples,
            outputs,
            targets=targets,
            matcher=evaluator.matcher if targets is not None else None,
            titles=titles[group_name],
            gaze_heatmap_size=gaze_heatmap_size,
            score_threshold=visualization_cfg.get("image_score_threshold", 0.4),
            max_faces_per_image=visualization_cfg.get("max_faces_per_image", 6),
        )
        writer.log_images(
            f"Validation/{group_name}_examples",
            rendered_images,
            step=epoch,
            step_metric="epoch",
        )


@torch.no_grad()
def evaluate(
    model,
    criterion,
    evaluator,
    data_loader,
    device,
    writer=None,
    epoch=None,
    visualization_cfg=None,
    log_visualizations=False,
    header="Validation:",
):
    model.eval()
    criterion.eval()
    evaluator.reset()

    metric_logger = MetricLogger(
        delimiter="  ",
        display_keys=("loss", *CORE_LOSS_KEYS),
    )
    metric_logger.add_meter("loss", SmoothedValue(window_size=1, fmt="{value:.6f}"))
    visualization_cfg = visualization_cfg or {}
    use_fixed_visualizations = bool(
        visualization_cfg.get("val_gazefollow_image_paths")
        and visualization_cfg.get("val_web_image_paths")
    )
    remaining_visualizations = (
        int(visualization_cfg.get("num_val_images_to_log", 0))
        if log_visualizations and not use_fixed_visualizations
        else 0
    )
    rendered_images = []

    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [
            {k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()}
            for t in targets
        ]

        outputs = model(samples)
        criterion_kwargs = {"epoch": epoch} if epoch is not None else {}
        loss_dict = criterion(outputs, targets, **criterion_kwargs)

        loss_dict_reduced = dist_utils.reduce_dict(loss_dict)
        loss_value = sum(loss_dict_reduced.values())
        if not math.isfinite(loss_value):
            raise FloatingPointError(
                f"Non-finite evaluation loss {loss_value}: {loss_dict_reduced}"
            )

        metric_logger.update(loss=loss_value, **loss_dict_reduced)
        evaluator(outputs, targets)

        if (
            writer
            and dist_utils.is_main_process()
            and remaining_visualizations > 0
            and "pred_gaze_heatmap" in outputs
        ):
            gaze_heatmap_size = int(round(outputs["pred_gaze_heatmap"].shape[-1] ** 0.5))
            batch_rendered_images = render_gaze_heatmap_predictions(
                samples,
                outputs,
                targets,
                max_images=remaining_visualizations,
                gaze_heatmap_size=gaze_heatmap_size,
                score_threshold=visualization_cfg.get("image_score_threshold", 0.4),
                max_faces_per_image=visualization_cfg.get("max_faces_per_image", 3),
            )
            if batch_rendered_images:
                batch_rendered_images = batch_rendered_images[:remaining_visualizations]
                rendered_images.extend(batch_rendered_images)
                remaining_visualizations -= len(batch_rendered_images)

    metric_logger.synchronize_between_processes()
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    evaluator.summarize()

    if (
        writer
        and dist_utils.is_main_process()
        and log_visualizations
        and use_fixed_visualizations
    ):
        _log_fixed_validation_images(
            model,
            evaluator,
            data_loader,
            device,
            writer,
            epoch,
            visualization_cfg,
        )
    elif writer and dist_utils.is_main_process() and rendered_images:
        writer.log_images(
            "Validation/gaze_predictions",
            rendered_images,
            step=epoch,
            step_metric="epoch",
        )

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    stats.update(evaluator.get_metrics())
    return stats
