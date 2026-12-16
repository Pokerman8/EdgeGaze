import math
from pathlib import Path

from matplotlib import patches
from matplotlib import pyplot as plt
from PIL import Image
import torch
import torchvision.transforms.functional as TF
from mpl_toolkits.axes_grid1 import make_axes_locatable

from .hgttr.utils.box_ops import box_cxcywh_to_xyxy, box_iou
from .hgttr.utils.gaze_ops import get_heatmap_peak_coords
from .hgttr.utils.misc import fig2img, unnorm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_TARGET_ALIGNED_KEYS = (
    "boxes",
    "labels",
    "img_size",
    "gaze_points",
    "gaze_points_padding",
    "gaze_watch_outside",
    "is_aux",
    "has_gaze_gt",
    "has_outside_gt",
    "gaze_heatmaps",
)


def _select_face_indices(
    pred_logits,
    score_threshold=0.4,
    max_faces_per_image=3,
    fallback_topk=None,
    pred_face_logits=None,
):
    if pred_logits.numel() == 0:
        return []

    max_faces = None if max_faces_per_image is None else max(0, int(max_faces_per_image))
    if max_faces == 0:
        return []

    if pred_face_logits is None:
        scores = pred_logits.squeeze(-1).sigmoid()
        face_indices = (scores >= score_threshold).nonzero().flatten()
    else:
        scores = pred_face_logits[..., 0]
        face_indices = (pred_face_logits.argmax(dim=-1) == 0).nonzero().flatten()
    if face_indices.numel() == 0 and pred_face_logits is None:
        fallback_count = (
            max_faces or scores.shape[0]
            if fallback_topk is None
            else fallback_topk
        )
        top_k = min(scores.shape[0], fallback_count)
        face_indices = torch.topk(scores, k=top_k).indices

    order = torch.argsort(scores[face_indices], descending=True)
    face_indices = face_indices[order]
    if max_faces is not None:
        face_indices = face_indices[:max_faces]
    return face_indices.tolist()


def load_fixed_visualization_samples(dataset, gazefollow_paths, web_image_paths):
    path_to_index = {path: index for index, path in enumerate(dataset.keys)}

    gazefollow_samples = []
    gazefollow_targets = []
    for path in gazefollow_paths:
        sample, target = dataset[path_to_index[path]]
        gazefollow_samples.append(sample)
        gazefollow_targets.append(target)

    web_samples = []
    for path in web_image_paths:
        image_path = Path(path)
        if not image_path.is_absolute():
            image_path = PROJECT_ROOT / image_path
        with Image.open(image_path) as image:
            sample, _ = dataset.transforms(image.convert("RGB"), None)
        web_samples.append(sample)

    return {
        "gazefollow": (torch.stack(gazefollow_samples), gazefollow_targets),
        "web": (torch.stack(web_samples), None),
    }


def _select_gaze_targets(targets):
    selected_targets = []
    for target in targets:
        mask = target["has_gaze_gt"].bool()
        selected = dict(target)
        for key in _TARGET_ALIGNED_KEYS:
            if key in selected:
                selected[key] = selected[key][mask]
        selected_targets.append(selected)
    return selected_targets


def _match_visualization_targets(outputs, targets, matcher):
    selected_targets = _select_gaze_targets(targets)
    matcher_outputs = matcher(
        {
            key: value
            for key, value in outputs.items()
            if key not in ("aux_outputs", "enc_aux_outputs", "pre_outputs")
        },
        selected_targets,
    )
    indices = (
        matcher_outputs["indices"]
        if isinstance(matcher_outputs, dict)
        else matcher_outputs
    )
    matches = [
        dict(zip(source_indices.tolist(), target_indices.tolist()))
        for source_indices, target_indices in indices
    ]
    return selected_targets, matches


def _draw_prediction(
    axis,
    box,
    gaze_point,
    query_index,
    score,
    color,
    gaze_in_probability,
):
    x_min, y_min, x_max, y_max = box
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2
    axis.add_patch(
        patches.Rectangle(
            (x_min, y_min),
            x_max - x_min,
            y_max - y_min,
            linewidth=2,
            edgecolor=color,
            facecolor="none",
        )
    )
    if gaze_in_probability >= 0.5:
        axis.annotate(
            "",
            xy=gaze_point,
            xytext=(center_x, center_y),
            arrowprops={"arrowstyle": "->", "color": color, "linewidth": 2},
        )
        axis.scatter(*gaze_point, color=[color], marker="x", s=28)
    axis.text(
        x_min,
        max(0, y_min - 3),
        f"q{query_index}  face {score:.2f}  in {gaze_in_probability:.2f}",
        color="white",
        fontsize=7,
        va="bottom",
        bbox={"facecolor": color, "edgecolor": "none", "alpha": 0.85, "pad": 2},
    )


def _draw_target(axis, target, target_index, scale, draw_arrow=True):
    box = (
        box_cxcywh_to_xyxy(target["boxes"][target_index]) * scale
    ).detach().cpu().numpy()
    padding = target["gaze_points_padding"][target_index].bool()
    gaze_point = target["gaze_points"][target_index][~padding].mean(dim=0)
    gaze_point = (gaze_point * scale[:2]).detach().cpu().numpy()

    axis.add_patch(
        patches.Rectangle(
            (box[0], box[1]),
            box[2] - box[0],
            box[3] - box[1],
            linewidth=2,
            edgecolor=(0, 0.8, 0),
            facecolor="none",
            linestyle="--",
        )
    )
    if draw_arrow:
        axis.annotate(
            "",
            xy=gaze_point,
            xytext=((box[0] + box[2]) / 2, (box[1] + box[3]) / 2),
            arrowprops={
                "arrowstyle": "->",
                "color": (0, 0.8, 0),
                "linewidth": 2,
                "linestyle": "--",
            },
        )
    axis.scatter(*gaze_point, color=[(0, 0.8, 0)], marker="+", s=34)


def render_gaze_prediction_panels(
    samples,
    outputs,
    targets=None,
    matcher=None,
    titles=None,
    gaze_heatmap_size=64,
    score_threshold=0.4,
    max_faces_per_image=6,
):
    matched_targets = targets
    matches = [{} for _ in range(len(samples))]
    if targets is not None:
        matched_targets, matches = _match_visualization_targets(
            outputs,
            targets,
            matcher,
        )

    rendered_images = []
    heatmap_rows = max(1, math.ceil(max_faces_per_image / 2))
    for batch_index, sample in enumerate(samples):
        image_height, image_width = sample.shape[1:]
        image = unnorm(sample).permute(1, 2, 0).detach().cpu().numpy()
        scale = sample.new_tensor(
            [image_width, image_height, image_width, image_height]
        )
        pred_face_logits = outputs.get("pred_face_logits")
        if pred_face_logits is None:
            scores = outputs["pred_logits"][batch_index].squeeze(-1).sigmoid()
        else:
            scores = pred_face_logits[batch_index].softmax(dim=-1)[..., 0]
        face_indices = _select_face_indices(
            outputs["pred_logits"][batch_index],
            score_threshold=score_threshold,
            max_faces_per_image=max_faces_per_image,
            fallback_topk=1,
            pred_face_logits=(
                None if pred_face_logits is None else pred_face_logits[batch_index]
            ),
        )
        colors = plt.cm.tab10(torch.linspace(0, 1, max(1, len(face_indices))).numpy())

        fig = plt.figure(
            figsize=(3 * (heatmap_rows + 2), 3 * heatmap_rows),
            dpi=120,
            constrained_layout=True,
        )
        grid = fig.add_gridspec(
            heatmap_rows,
            3,
            width_ratios=(heatmap_rows, 1, 1),
        )
        overview_axis = fig.add_subplot(grid[:, 0])
        overview_axis.imshow(image, vmin=0, vmax=1)
        overview_axis.axis("off")
        title = titles[batch_index] if titles else f"sample {batch_index}"
        target = matched_targets[batch_index] if matched_targets is not None else None
        legend = (
            "prediction: solid/color  |  GT: dashed/green"
            if target is not None
            else "prediction: solid/color  |  no GT"
        )
        overview_axis.set_title(
            f"{title} | {len(face_indices)} selected queries\n{legend}"
        )

        if target is not None:
            for target_index in range(len(target["boxes"])):
                _draw_target(overview_axis, target, target_index, scale)

        query_axes = [
            fig.add_subplot(grid[row, column])
            for row in range(heatmap_rows)
            for column in (1, 2)
        ]
        for axis, query_index, color in zip(query_axes, face_indices, colors):
            box = (
                box_cxcywh_to_xyxy(outputs["pred_boxes"][batch_index][query_index])
                * scale
            ).detach().cpu().numpy()
            heatmap = outputs["pred_gaze_heatmap"][batch_index][query_index].reshape(
                gaze_heatmap_size,
                gaze_heatmap_size,
            )
            resized_heatmap = TF.resize(
                heatmap.unsqueeze(0),
                (image_height, image_width),
            ).squeeze(0)
            gaze_x, gaze_y = get_heatmap_peak_coords(resized_heatmap)
            gaze_point = (gaze_x, gaze_y)
            gaze_in_probability = 1.0
            if "pred_gaze_watch_outside" in outputs:
                gaze_in_probability = 1.0 - outputs[
                    "pred_gaze_watch_outside"
                ][batch_index][query_index].sigmoid().item()
            score = scores[query_index].item()

            _draw_prediction(
                overview_axis,
                box,
                gaze_point,
                query_index,
                score,
                color,
                gaze_in_probability,
            )

            axis.imshow(image, vmin=0, vmax=1)
            axis.imshow(
                resized_heatmap.detach().cpu().numpy(),
                cmap="jet",
                alpha=0.35,
                vmin=0,
                vmax=1,
            )
            _draw_prediction(
                axis,
                box,
                gaze_point,
                query_index,
                score,
                color,
                gaze_in_probability,
            )
            matched_target_index = matches[batch_index].get(query_index)
            if target is not None and matched_target_index is not None:
                _draw_target(
                    axis,
                    target,
                    matched_target_index,
                    scale,
                    draw_arrow=False,
                )
                match_label = f"matched GT {matched_target_index}"
            else:
                match_label = "unmatched" if target is not None else "web"
            axis.set_title(f"q{query_index} | {match_label}", fontsize=9)
            axis.axis("off")

        for axis in query_axes[len(face_indices):]:
            axis.axis("off")

        rendered_images.append(fig2img(fig))
        plt.close(fig)

    return rendered_images


def _match_gaze_target(pred_box, target):
    target_indices = target["has_gaze_gt"].bool().nonzero().flatten()
    if target_indices.numel() == 0:
        return None

    target_boxes = target["boxes"][target_indices]
    ious, _ = box_iou(
        box_cxcywh_to_xyxy(pred_box.unsqueeze(0)),
        box_cxcywh_to_xyxy(target_boxes),
    )
    best_iou, best_index = ious[0].max(dim=0)
    if best_iou < 0.5:
        return None
    target_idx = target_indices[best_index]
    padding = target["gaze_points_padding"][target_idx].bool()
    gaze_point = target["gaze_points"][target_idx][~padding].mean(dim=0)
    return target["boxes"][target_idx], gaze_point


def render_gaze_heatmap_predictions(
    samples: torch.Tensor,
    outputs: dict,
    targets: list[dict],
    max_images: int = 4,
    gaze_heatmap_size: int = 64,
    score_threshold: float = 0.4,
    max_faces_per_image: int = 3,
):
    rendered_images = []
    batch_size = min(max_images, samples.shape[0])

    for batch_idx in range(batch_size):
        sample = samples[batch_idx]
        image_height, image_width = sample.shape[1:]
        image = unnorm(sample).permute(1, 2, 0).cpu().numpy()
        scale = sample.new_tensor(
            [image_width, image_height, image_width, image_height]
        )
        face_indices = _select_face_indices(
            outputs["pred_logits"][batch_idx],
            score_threshold=score_threshold,
            max_faces_per_image=max_faces_per_image,
            pred_face_logits=(
                outputs["pred_face_logits"][batch_idx]
                if "pred_face_logits" in outputs
                else None
            ),
        )

        for face_idx in face_indices:
            pred_box = outputs["pred_boxes"][batch_idx][face_idx]
            head_box = (box_cxcywh_to_xyxy(pred_box) * scale).cpu().numpy()
            matched_target = _match_gaze_target(pred_box, targets[batch_idx])
            target_box = target_gaze = None
            if matched_target is not None:
                target_box, target_gaze = matched_target
                target_box = (box_cxcywh_to_xyxy(target_box) * scale).cpu().numpy()
                target_gaze = (
                    target_gaze * target_gaze.new_tensor([image_width, image_height])
                ).cpu().numpy()

            gaze_heatmap = outputs["pred_gaze_heatmap"][batch_idx][face_idx].reshape(
                gaze_heatmap_size,
                gaze_heatmap_size,
            )
            gaze_heatmap = TF.resize(
                gaze_heatmap.unsqueeze(0),
                (image_height, image_width),
            ).squeeze(0)
            pred_gaze_x, pred_gaze_y = get_heatmap_peak_coords(gaze_heatmap)

            fig, (ax_bbox, ax_heatmap) = plt.subplots(
                1,
                2,
                figsize=((image_width * 2) / 96, image_height / 96),
                dpi=96,
                constrained_layout=True,
            )

            ax_bbox.axis("off")
            ax_bbox.imshow(image, vmin=0, vmax=1)
            ax_bbox.add_patch(
                patches.Rectangle(
                    (head_box[0], head_box[1]),
                    head_box[2] - head_box[0],
                    head_box[3] - head_box[1],
                    linewidth=2,
                    edgecolor="r",
                    facecolor="none",
                )
            )
            ax_bbox.arrow(
                (head_box[0] + head_box[2]) / 2,
                (head_box[1] + head_box[3]) / 2,
                pred_gaze_x - (head_box[0] + head_box[2]) / 2,
                pred_gaze_y - (head_box[1] + head_box[3]) / 2,
                head_width=10,
                head_length=10,
                width=0.1,
                color="r",
            )
            if target_box is not None:
                ax_bbox.add_patch(
                    patches.Rectangle(
                        (target_box[0], target_box[1]),
                        target_box[2] - target_box[0],
                        target_box[3] - target_box[1],
                        linewidth=2,
                        edgecolor=(0, 0.8, 0),
                        facecolor="none",
                    )
                )
                ax_bbox.arrow(
                    (target_box[0] + target_box[2]) / 2,
                    (target_box[1] + target_box[3]) / 2,
                    target_gaze[0] - (target_box[0] + target_box[2]) / 2,
                    target_gaze[1] - (target_box[1] + target_box[3]) / 2,
                    head_width=10,
                    head_length=10,
                    width=0.1,
                    color=(0, 0.8, 0),
                )
            ax_bbox.set_title("Prediction (red) / GT (green)")

            ax_heatmap.axis("off")
            ax_heatmap.imshow(image, vmin=0, vmax=1)
            heatmap_image = ax_heatmap.imshow(
                gaze_heatmap.cpu().numpy(),
                cmap="jet",
                alpha=0.3,
                vmin=0,
                vmax=1,
            )
            ax_heatmap.scatter(pred_gaze_x, pred_gaze_y, c="r", marker="x", s=25)
            if target_gaze is not None:
                ax_heatmap.scatter(
                    target_gaze[0],
                    target_gaze[1],
                    c=[(0, 0.8, 0)],
                    marker="+",
                    s=30,
                )
            divider = make_axes_locatable(ax_heatmap)
            colorbar_axis = divider.append_axes("right", size="3%", pad=0.05)
            plt.colorbar(heatmap_image, cax=colorbar_axis)
            ax_heatmap.set_title("Gaze heatmap")

            rendered_images.append(fig2img(fig))
            plt.close(fig)

    return rendered_images
