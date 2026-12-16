"""Route existing deformable-attention sample groups to one feature resolution.

The original decoder creates three value tensors with layout [B, heads, C, H*W]
and assigns 3/6/3 samples to them.  S8/S16/S32 reuse the selected value and its
actual spatial shape in all three groups.  The sample locations, their global
softmax weights, 3/6/3 group sizes, and all model parameters/buffers are unchanged.

Only detection-decoder attention-core callables are wrapped.  Proposal/query
initialization and the separate stride-8 PGSR path continue to use their original
inputs.  FULL leaves the original callable installed, without even a forwarding
wrapper.  Installation must happen separately in each process before training;
the routing arm is intentionally not encoded in model.state_dict().  Archive the
returned report together with the resolved training configuration.

This supports the the reference model native, bilinear, list-value attention implementation,
not arbitrary fused/flattened attention implementations or exported engines.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any, Callable

import torch
from torch import nn


_POINTS = (3, 6, 3)
_STRIDES = (8, 16, 32)
_ARMS = {"FULL": None, "S8": 0, "S16": 1, "S32": 2}


def _shapes(value_spatial_shapes: Any) -> tuple[tuple[int, int], ...]:
    if isinstance(value_spatial_shapes, torch.Tensor):
        if value_spatial_shapes.ndim != 2 or tuple(value_spatial_shapes.shape) != (3, 2):
            raise ValueError("Expected three [height, width] spatial shapes")
        rows = value_spatial_shapes.tolist()
    elif isinstance(value_spatial_shapes, (list, tuple)):
        rows = value_spatial_shapes
    else:
        raise TypeError("Spatial shapes must be a list, tuple, or 3-by-2 tensor")
    if len(rows) != 3:
        raise ValueError("Expected exactly three spatial shapes")
    result = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Each spatial shape must contain height and width")
        if any(isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in row):
            raise ValueError("Spatial dimensions must be positive integers")
        result.append((row[0], row[1]))
    return tuple(result)


class RoutedDeformableCore:
    """Parameter-free wrapper for the native three-list-value attention core."""

    def __init__(self, original: Callable[..., torch.Tensor], selected_level: int):
        if not callable(original):
            raise TypeError("The original deformable-attention core must be callable")
        if isinstance(selected_level, bool) or not isinstance(selected_level, int) or selected_level not in (0, 1, 2):
            raise ValueError("selected_level must be 0 (S8), 1 (S16), or 2 (S32)")
        if isinstance(original, RoutedDeformableCore):
            raise ValueError("Do not nest memory-routing wrappers")
        self.original = original
        self.selected_level = selected_level

    def __call__(
        self,
        value: Sequence[torch.Tensor],
        value_spatial_shapes: Any,
        sampling_locations: torch.Tensor,
        attention_weights: torch.Tensor,
        num_points_list: Sequence[int],
    ) -> torch.Tensor:
        if not isinstance(value, (list, tuple)):
            raise TypeError("Memory routing requires native list/tuple values, not a flattened tensor")
        if len(value) != 3:
            raise ValueError("Memory routing requires exactly three value levels")
        shapes = _shapes(value_spatial_shapes)
        if not isinstance(num_points_list, (list, tuple)) or tuple(num_points_list) != _POINTS:
            raise ValueError("Memory routing preserves exactly the original 3/6/3 sample groups")
        for level, (tensor, (height, width)) in enumerate(zip(value, shapes)):
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4:
                raise ValueError("Each native value must have shape [B, heads, C, H*W]")
            if tensor.shape[-1] != height * width:
                raise ValueError(f"Value level {level} length does not match its spatial shape")
            if not tensor.is_floating_point():
                raise TypeError("Native attention values must be floating-point tensors")
            if level and (tensor.shape[:3] != value[0].shape[:3]
                          or tensor.dtype != value[0].dtype or tensor.device != value[0].device):
                raise ValueError("Value levels must share batch/head/channel dimensions, dtype, and device")
        if (not isinstance(sampling_locations, torch.Tensor) or sampling_locations.ndim != 5
                or sampling_locations.shape[-1] != 2):
            raise ValueError("Sampling locations must have shape [B, Q, heads, 12, 2]")
        batch, queries, heads, points, _ = sampling_locations.shape
        if (batch != value[0].shape[0] or heads != value[0].shape[1] or points != sum(_POINTS)):
            raise ValueError("Sampling locations must retain the original batch, heads, and 12 samples")
        if (not isinstance(attention_weights, torch.Tensor)
                or tuple(attention_weights.shape) != (batch, queries, heads, points)):
            raise ValueError("Attention weights must match sampling locations [B, Q, heads, 12]")
        if sampling_locations.device != value[0].device or attention_weights.device != value[0].device:
            raise ValueError("Values, sampling locations, and attention weights must share a device")
        selected = value[self.selected_level]
        shape = shapes[self.selected_level]
        # Reuse tensor references: no detach, interpolation, concatenation, RNG,
        # new parameters, or changes to coordinates/weights. Autograd accumulates
        # the gradients from all three groups into the selected value tensor.
        return self.original(
            (selected, selected, selected),
            (shape, shape, shape),
            sampling_locations,
            attention_weights,
            num_points_list,
        )


def _transformer(model: nn.Module) -> tuple[nn.Module, str]:
    if not isinstance(model, nn.Module):
        raise TypeError("Expected an EdgeGaze nn.Module or its EdgeGazeTransformer")
    prefix = ""
    while isinstance(getattr(model, "module", None), nn.Module):
        model = model.module
        prefix += "module."
    if hasattr(model, "num_levels") and hasattr(model, "gaze_cross_attn_type"):
        return model, prefix.rstrip(".")
    candidate = getattr(model, "decoder", None)
    if isinstance(candidate, nn.Module) and hasattr(candidate, "gaze_cross_attn_type"):
        return candidate, prefix + "decoder"
    raise TypeError("Cannot locate EdgeGazeTransformer; expected model.decoder or the transformer itself")


def _original_core(attention: nn.Module, arm: str) -> tuple[Callable[..., torch.Tensor], bool]:
    current = getattr(attention, "ms_deformable_attn_core", None)
    already = isinstance(current, RoutedDeformableCore)
    if already:
        if current.selected_level != _ARMS[arm]:
            raise ValueError("A different memory-routing arm is already installed; use a fresh model")
        current = current.original
    if not isinstance(current, functools.partial):
        raise TypeError("Only the native functools.partial deformable-attention core is supported")
    if current.args:
        raise ValueError("Native attention core must not have positional arguments pre-bound")
    if getattr(current.func, "__name__", None) != "deformable_attention_core_func_v2":
        raise TypeError("Only the native deformable_attention_core_func_v2 is supported")
    keywords = current.keywords or {}
    if set(keywords) - {"method", "value_shape"}:
        raise ValueError("Unsupported options are bound to the deformable-attention core")
    if keywords.get("method", "default") != "default" or keywords.get("value_shape", "default") != "default":
        raise ValueError("Only bilinear method=default with native list-value layout is supported")
    return current, already


def install_memory_routing(model: nn.Module, arm: str) -> dict[str, Any]:
    """Install FULL/S8/S16/S32 without changing parameters, buffers, or RNG.

    All layers are validated before any mutation, so unsupported configurations
    fail atomically. Repeating installation of the same single-scale arm is a
    no-op; changing arms on an already-routed model is rejected. FULL does not
    replace any callable. This function does not execute a model forward pass.
    """
    if not isinstance(arm, str) or arm.upper() not in _ARMS:
        raise ValueError("Memory-routing arm must be FULL, S8, S16, or S32")
    arm = arm.upper()
    transformer, prefix = _transformer(model)
    if getattr(transformer, "num_levels", None) != 3 or tuple(getattr(transformer, "feat_strides", ())) != _STRIDES:
        raise ValueError("Routing requires the original three stride-8/16/32 memory levels")
    if transformer.gaze_cross_attn_type != "none":
        raise ValueError("This controlled ablation requires gaze_cross_attn_type=none")
    if getattr(transformer, "encoder_only_detection", False):
        raise ValueError("encoder_only_detection bypasses the decoder being ablated")
    if getattr(transformer, "global_cross_attn_reference", False):
        raise ValueError("The frozen reference-box decoder path is required")
    decoder = getattr(transformer, "decoder", None)
    layers = getattr(decoder, "layers", None)
    if not isinstance(layers, nn.ModuleList) or not len(layers):
        raise TypeError("Expected the native nonempty detection decoder.layers ModuleList")
    if getattr(decoder, "segmentation_head", None) is not None:
        raise ValueError("Segmentation decoder variants are outside this controlled ablation")
    planned = []
    for index, layer in enumerate(layers):
        attention = getattr(layer, "cross_attn", None)
        if not isinstance(attention, nn.Module):
            raise TypeError(f"Detection decoder layer {index} has no native cross_attn module")
        if (getattr(attention, "num_levels", None) != 3
                or tuple(getattr(attention, "num_points_list", ())) != _POINTS
                or getattr(attention, "method", None) != "default"):
            raise ValueError(f"Detection decoder layer {index} must retain bilinear three-level 3/6/3 attention")
        original, already = _original_core(attention, arm)
        planned.append((index, attention, original, already))

    parameter_ids = tuple((name, id(value)) for name, value in model.named_parameters())
    buffer_ids = tuple((name, id(value)) for name, value in model.named_buffers())
    state_layout = tuple((name, tuple(value.shape), str(value.dtype)) for name, value in model.state_dict().items())
    rng_before = torch.get_rng_state().clone()
    for _, attention, original, already in planned:
        if arm != "FULL" and not already:
            attention.ms_deformable_attn_core = RoutedDeformableCore(original, _ARMS[arm])
    parameters_unchanged = parameter_ids == tuple((name, id(value)) for name, value in model.named_parameters())
    buffers_unchanged = buffer_ids == tuple((name, id(value)) for name, value in model.named_buffers())
    state_layout_unchanged = state_layout == tuple((name, tuple(value.shape), str(value.dtype))
                                                  for name, value in model.state_dict().items())
    rng_unchanged = torch.equal(rng_before, torch.get_rng_state())
    if not all((parameters_unchanged, buffers_unchanged, state_layout_unchanged, rng_unchanged)):
        raise RuntimeError("Unexpected parameter, buffer, state-layout, or CPU RNG change during routing installation")
    selected = _ARMS[arm]
    return {
        "schema_version": 1,
        "arm": arm,
        "transformer_path": prefix or "<root>",
        "scope": "detection decoder cross-attention value reads only",
        "source_memory_strides": list(_STRIDES),
        "sample_group_routes": [0, 1, 2] if selected is None else [selected] * 3,
        "sample_group_source_strides": list(_STRIDES) if selected is None else [_STRIDES[selected]] * 3,
        "num_points_per_group": list(_POINTS),
        "samples_per_head_per_layer": sum(_POINTS),
        "layer_count": len(planned),
        "layers": [{"path": ((prefix + ".") if prefix else "") + f"decoder.layers.{index}.cross_attn",
                    "original_core_module": original.func.__module__,
                    "original_core_name": original.func.__name__,
                    "already_installed": already}
                   for index, _, original, already in planned],
        "full_is_unwrapped": arm == "FULL",
        "parameter_identities_unchanged": parameters_unchanged,
        "buffer_identities_unchanged": buffers_unchanged,
        "state_dict_layout_unchanged": state_layout_unchanged,
        "cpu_rng_state_unchanged": rng_unchanged,
        "query_initialization": "unchanged; full three-scale memory",
        "pgsr_input": "unchanged; original spatial_feat path",
        "limitations": ["Routing is not stored in state_dict; reinstall the archived arm when loading weights.",
                        "Single-resolution reads retain three virtual groups; this does not remove encoder multiscale fusion.",
                        "No forward execution, training result, accuracy, or latency is established by this report."],
    }
