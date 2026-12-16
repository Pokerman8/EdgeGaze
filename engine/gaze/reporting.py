CORE_LOSS_KEYS = (
    "loss_bbox",
    "loss_giou",
    "loss_mal",
    "loss_fgl",
    "loss_face_class",
    "loss_gaze_coord",
    "loss_gaze_heatmap",
    "loss_gaze_watch_outside",
    "loss_gaze_quality",
    "loss_saf_saliency",
    "loss_saf_objects",
    "loss_saf_heads",
)

VAL_WANDB_KEYS = (
    "loss",
    "gaze_map",
    "gaze_map_det",
    "gaze_map_pair",
    "gaze_heatmap_auc",
    "gaze_point_avg_distance",
    "gaze_point_min_distance",
    "gaze_watch_outside_ap",
    "gaze_heatmap_auc_coco",
    "gaze_point_avg_distance_coco",
    "gaze_point_min_distance_coco",
    "gaze_watch_outside_ap_coco",
    "gazehta_auc",
    "gazehta_avg_distance",
    "gazehta_min_distance",
    "gazehta_map",
    "gazehta_watch_outside_ap",
    "L2_distance_coco",
    "bbox_ap",
    "bbox_ap50",
    "bbox_ar100",
)


def select_step_wandb_losses(total_loss, loss_dict):
    metrics = {"total": total_loss.item()}
    metrics.update(
        {key: loss_dict[key].item() for key in CORE_LOSS_KEYS if key in loss_dict}
    )
    return metrics


def named_learning_rates(param_groups):
    return {
        group.get("name", f"pg_{index}"): group["lr"]
        for index, group in enumerate(param_groups)
    }


def select_train_wandb_metrics(metrics):
    return {"loss": metrics["loss"]}


def select_val_wandb_metrics(metrics, best_metric=None):
    selected = {key: metrics[key] for key in VAL_WANDB_KEYS if key in metrics}
    for key, value in metrics.items():
        if key.startswith("gaze_map_ignore_aux") and not key.endswith(
            ("_ignored_predictions", "_ignore_boxes")
        ):
            selected[key] = value
    if best_metric in metrics:
        selected[best_metric] = metrics[best_metric]
    return selected


def select_wandb_summary_metrics(metrics):
    return {
        key: value
        for key, value in metrics.items()
        if key.endswith("_ignore_boxes")
    }


def should_log_validation_images(epoch, total_epochs, config):
    completed_epoch = epoch + 1
    interval = int(config.get("val_image_log_interval", 5))
    has_images = (
        int(config.get("num_val_images_to_log", 0)) > 0
        or bool(
            config.get("val_gazefollow_image_paths")
            and config.get("val_web_image_paths")
        )
    )
    return (
        has_images
        and completed_epoch < total_epochs
        and completed_epoch % interval == 0
    )
