import hashlib
from collections import Counter
from pathlib import Path
from typing import Mapping

import torch


_DENOISING_CLASS_EMBED = "decoder.denoising_class_embed.weight"
_SCORE_HEAD_PREFIXES = (
    "decoder.enc_score_head.",
    "decoder.dec_score_head.",
)
_DERIVED_BUFFER_KEYS = {
    "decoder.anchors",
    "decoder.valid_mask",
}
_GAZE_PREFIX = "decoder.gaze_"


def checkpoint_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_reset_key(name: str) -> bool:
    return name == _DENOISING_CLASS_EMBED or name.startswith(
        _SCORE_HEAD_PREFIXES
    )


def _module_group(name: str) -> str:
    if name.startswith("backbone.backbone."):
        return "backbone"
    if name.startswith("backbone.projector."):
        return "projector"
    if name.startswith("encoder."):
        return "encoder"
    if name.startswith("decoder."):
        return "decoder"
    return name.split(".", 1)[0]


def _format_validation_error(errors: Mapping[str, list]) -> str:
    lines = ["ECDet-to-EdgeGaze checkpoint validation failed:"]
    for category, entries in errors.items():
        if not entries:
            continue
        lines.append(f"  {category} ({len(entries)}):")
        lines.extend(f"    - {entry}" for entry in entries)
    return "\n".join(lines)


def prepare_ecdet_transfer_state(
    current_state: Mapping[str, torch.Tensor],
    checkpoint_state: Mapping[str, torch.Tensor],
):
    """Select the structurally and semantically reusable ECDet state."""
    current_keys = set(current_state)
    checkpoint_keys = set(checkpoint_state)

    current_reset_keys = {key for key in current_keys if _is_reset_key(key)}
    checkpoint_reset_keys = {
        key for key in checkpoint_keys if _is_reset_key(key)
    }
    current_derived_keys = current_keys & _DERIVED_BUFFER_KEYS
    checkpoint_derived_keys = checkpoint_keys & _DERIVED_BUFFER_KEYS
    new_gaze_keys = {key for key in current_keys if key.startswith(_GAZE_PREFIX)}
    checkpoint_gaze_keys = {
        key for key in checkpoint_keys if key.startswith(_GAZE_PREFIX)
    }

    transfer_state = {}
    unexpected_checkpoint_keys = []
    shape_mismatches = []

    for key, checkpoint_tensor in checkpoint_state.items():
        if _is_reset_key(key) or key in _DERIVED_BUFFER_KEYS:
            continue
        if key.startswith(_GAZE_PREFIX) or key not in current_state:
            unexpected_checkpoint_keys.append(key)
            continue

        current_tensor = current_state[key]
        if not isinstance(checkpoint_tensor, torch.Tensor):
            shape_mismatches.append(f"{key}: checkpoint value is not a tensor")
        elif checkpoint_tensor.shape != current_tensor.shape:
            shape_mismatches.append(
                f"{key}: checkpoint{tuple(checkpoint_tensor.shape)} "
                f"!= current{tuple(current_tensor.shape)}"
            )
        else:
            transfer_state[key] = checkpoint_tensor

    allowed_unloaded_keys = (
        current_reset_keys | current_derived_keys | new_gaze_keys
    )
    unexpected_current_keys = sorted(
        current_keys - set(transfer_state) - allowed_unloaded_keys
    )
    # num_denoising=0 removes this module from the current model, but its
    # presence in an ECDet pretraining checkpoint is still expected.
    allowed_checkpoint_only_reset_keys = {_DENOISING_CLASS_EMBED}

    errors = {
        "unexpected checkpoint keys": sorted(unexpected_checkpoint_keys),
        "shape mismatches": sorted(shape_mismatches),
        "checkpoint missing reset keys": sorted(
            current_reset_keys - checkpoint_reset_keys
        ),
        "checkpoint has unknown reset keys": sorted(
            checkpoint_reset_keys
            - current_reset_keys
            - allowed_checkpoint_only_reset_keys
        ),
        "checkpoint missing derived buffers": sorted(
            current_derived_keys - checkpoint_derived_keys
        ),
        "checkpoint has unknown derived buffers": sorted(
            checkpoint_derived_keys - current_derived_keys
        ),
        "unexpected current-only keys": unexpected_current_keys,
        "checkpoint contains gaze keys": sorted(checkpoint_gaze_keys),
    }
    if any(errors.values()):
        raise RuntimeError(_format_validation_error(errors))

    loaded_keys = sorted(transfer_state)
    loaded_groups = Counter(_module_group(key) for key in loaded_keys)
    report = {
        "checkpoint_tensor_count": len(checkpoint_state),
        "current_tensor_count": len(current_state),
        "loaded_tensor_count": len(loaded_keys),
        "loaded_numel": sum(transfer_state[key].numel() for key in loaded_keys),
        "loaded_groups": dict(sorted(loaded_groups.items())),
        "reset_score_dn_count": len(current_reset_keys),
        "regenerated_buffer_count": len(current_derived_keys),
        "new_gaze_tensor_count": len(new_gaze_keys),
        "loaded_keys": loaded_keys,
        "reset_score_dn_keys": sorted(current_reset_keys),
        "regenerated_buffer_keys": sorted(current_derived_keys),
        "new_gaze_keys": sorted(new_gaze_keys),
    }
    return transfer_state, report
