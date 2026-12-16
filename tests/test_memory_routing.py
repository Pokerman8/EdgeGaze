"""CPU numerical/gradient checks for the isolated memory-routing intervention.

These construct small attention modules, not training jobs or full image-model
forward passes. They test the actual native attention core used by the reference model.
"""

import copy
import functools
import json
import random
import unittest

import numpy as np
import torch
from torch import nn

from engine.gaze.decoder import EdgeGazeTransformer
from engine.edgecrafter.utils import deformable_attention_core_func_v2
from engine.gaze.routing import RoutedDeformableCore, install_memory_routing


def _cases(names, cases):
    """Expand small parameter tables using only the standard unittest library."""
    def decorate(function):
        function._memory_cases = (names.split(","), cases)
        return function
    return decorate


def _raises(expected, match=None):
    if match is None:
        return unittest.TestCase().assertRaises(expected)
    return unittest.TestCase().assertRaisesRegex(expected, match)


def _transformer():
    return EdgeGazeTransformer(
        num_classes=1, hidden_dim=8, num_queries=2,
        feat_channels=[8, 8, 8], feat_strides=[8, 16, 32],
        num_levels=3, num_points=[3, 6, 3], nhead=2, num_layers=2,
        dim_feedforward=16, num_denoising=0, reg_max=4,
        gaze_heatmap_size=4, gaze_dim_feedforward=16,
        gaze_cross_attn_type="none", use_saf=True, saf_fuse=True,
        use_gaze_interaction=True, use_unified_gaze_field=True,
    ).double()


def _core_inputs():
    shapes = [(4, 4), (2, 2), (1, 1)]
    values = tuple(torch.randn(1, 2, 4, h * w, dtype=torch.float64,
                               requires_grad=True) for h, w in shapes)
    locations = (.15 + .7 * torch.rand(1, 3, 2, 12, 2, dtype=torch.float64)).requires_grad_()
    logits = torch.randn(1, 3, 2, 12, dtype=torch.float64, requires_grad=True)
    return values, shapes, locations, logits


def _state(model):
    return {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}


def test_full_is_strict_output_and_gradient_identity():
    torch.manual_seed(123)
    baseline = _transformer()
    routed = copy.deepcopy(baseline)
    before = [layer.cross_attn.ms_deformable_attn_core for layer in routed.decoder.layers]
    report = install_memory_routing(routed, "FULL")
    assert report["full_is_unwrapped"]
    assert all(layer.cross_attn.ms_deformable_attn_core is core
               for layer, core in zip(routed.decoder.layers, before))

    values, shapes, locations, logits = _core_inputs()
    first_values = tuple(value.detach().clone().requires_grad_() for value in values)
    next_values = tuple(value.detach().clone().requires_grad_() for value in values)
    first_query = torch.randn(1, 3, 8, dtype=torch.float64, requires_grad=True)
    next_query = first_query.detach().clone().requires_grad_()
    first_reference = torch.tensor([[[[.5, .5, .4, .4]]] * 3],
                                   dtype=torch.float64, requires_grad=True)
    next_reference = first_reference.detach().clone().requires_grad_()
    first = baseline.decoder.layers[0].cross_attn(first_query, first_reference, first_values, shapes)
    second = routed.decoder.layers[0].cross_attn(next_query, next_reference, next_values, shapes)
    assert torch.equal(first, second)
    first.square().sum().backward()
    second.square().sum().backward()
    for left, right in [(first_query, next_query), (first_reference, next_reference),
                        *zip(first_values, next_values)]:
        assert left.grad is not None
        assert torch.equal(left.grad, right.grad)
    for (left_name, left), (right_name, right) in zip(baseline.named_parameters(), routed.named_parameters()):
        assert left_name == right_name
        if left.grad is None:
            assert right.grad is None
        else:
            assert torch.equal(left.grad, right.grad)


@_cases("selected", [0, 1, 2])
def test_single_scale_uses_only_selected_level_and_matches_explicit_reference(selected):
    torch.manual_seed(51)
    values, shapes, locations, logits = _core_inputs()
    weights = torch.softmax(logits, dim=-1)
    original = functools.partial(deformable_attention_core_func_v2, method="default")
    routed = RoutedDeformableCore(original, selected)
    actual = routed(values, shapes, locations, weights, [3, 6, 3])
    expected = original((values[selected],) * 3, (shapes[selected],) * 3,
                        locations, weights, [3, 6, 3])
    assert torch.equal(actual, expected)
    changed = tuple(value if level == selected else value + 1000
                    for level, value in enumerate(values))
    assert torch.equal(actual, routed(changed, shapes, locations, weights, [3, 6, 3]))
    changed_selected = tuple(value + 1 if level == selected else value
                             for level, value in enumerate(values))
    assert not torch.equal(actual, routed(changed_selected, shapes, locations, weights, [3, 6, 3]))

    actual.square().sum().backward()
    for level, value in enumerate(values):
        if level == selected:
            assert value.grad is not None and value.grad.abs().sum() > 0
        else:
            assert value.grad is None
    assert locations.grad is not None and locations.grad.abs().sum() > 0
    assert logits.grad is not None and logits.grad.abs().sum() > 0


@_cases("selected", [0, 1, 2])
def test_single_scale_gradients_match_explicit_repeated_value_reference(selected):
    torch.manual_seed(71)
    values, shapes, locations, logits = _core_inputs()
    copies = tuple(value.detach().clone().requires_grad_() for value in values)
    copied_locations = locations.detach().clone().requires_grad_()
    copied_logits = logits.detach().clone().requires_grad_()
    original = functools.partial(deformable_attention_core_func_v2, method="default")
    actual = RoutedDeformableCore(original, selected)(values, shapes, locations,
                                                     logits.softmax(-1), [3, 6, 3])
    expected = original((copies[selected],) * 3, (shapes[selected],) * 3,
                        copied_locations, copied_logits.softmax(-1), [3, 6, 3])
    actual.square().sum().backward()
    expected.square().sum().backward()
    assert torch.equal(values[selected].grad, copies[selected].grad)
    assert torch.equal(locations.grad, copied_locations.grad)
    assert torch.equal(logits.grad, copied_logits.grad)


@_cases("arm,selected", [("FULL", None), ("S8", 0), ("S16", 1), ("S32", 2)])
def test_install_preserves_parameters_buffers_state_rng_queryinit_and_pgsr(arm, selected):
    torch.manual_seed(82)
    transformer = _transformer()
    model = nn.Module()
    model.decoder = transformer
    before = _state(model)
    parameters = {name: id(value) for name, value in model.named_parameters()}
    buffers = {name: id(value) for name, value in model.named_buffers()}
    initializer = transformer._get_decoder_input.__func__
    pgsr = transformer.gaze_saf
    random_before, numpy_before, torch_before = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
    report = install_memory_routing(model, arm)
    json.dumps(report, allow_nan=False)
    assert report["sample_group_routes"] == ([0, 1, 2] if selected is None else [selected] * 3)
    assert report["samples_per_head_per_layer"] == 12
    assert report["layer_count"] == 2
    assert report["transformer_path"] == "decoder"
    assert parameters == {name: id(value) for name, value in model.named_parameters()}
    assert buffers == {name: id(value) for name, value in model.named_buffers()}
    assert before.keys() == model.state_dict().keys()
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in before.items())
    assert random.getstate() == random_before
    numpy_after = np.random.get_state()
    assert numpy_before[0] == numpy_after[0] and np.array_equal(numpy_before[1], numpy_after[1])
    assert numpy_before[2:] == numpy_after[2:]
    assert torch.equal(torch_before, torch.get_rng_state())
    assert transformer._get_decoder_input.__func__ is initializer
    assert transformer.gaze_saf is pgsr
    for layer in transformer.decoder.layers:
        assert layer.cross_attn.num_points_list == [3, 6, 3]
        assert layer.cross_attn.num_levels == 3
        if selected is not None:
            assert layer.cross_attn.ms_deformable_attn_core.selected_level == selected


def test_routes_preserve_coordinates_weights_group_sizes_and_selected_tensor_identity():
    values, shapes, locations, logits = _core_inputs()
    weights, points = logits.softmax(-1), [3, 6, 3]
    recorded = []

    def record(*args):
        recorded.append(args)
        return values[0].sum()

    RoutedDeformableCore(record, 1)(values, shapes, locations, weights, points)
    passed_values, passed_shapes, passed_locations, passed_weights, passed_points = recorded[0]
    assert all(value is values[1] for value in passed_values)
    assert passed_shapes == ((2, 2),) * 3
    assert passed_locations is locations and passed_weights is weights and passed_points is points


def test_ema_deepcopy_keeps_route_without_capturing_source_module_parameters():
    torch.manual_seed(1234)
    model = _transformer()
    install_memory_routing(model, "S16")
    ema = copy.deepcopy(model)
    for source_layer, ema_layer in zip(model.decoder.layers, ema.decoder.layers):
        source_core = source_layer.cross_attn.ms_deformable_attn_core
        ema_core = ema_layer.cross_attn.ms_deformable_attn_core
        assert isinstance(ema_core, RoutedDeformableCore)
        assert ema_core is not source_core and ema_core.selected_level == 1
        assert isinstance(ema_core.original, functools.partial)
        assert ema_core.original.func is deformable_attention_core_func_v2
        assert not ema_core.original.args
        assert ema_core.original.keywords == {"method": "default"}
    before = _state(model)
    first_ema = next(ema.parameters())
    with torch.no_grad():
        first_ema.add_(123)
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in before.items())
    assert any(not torch.equal(value, ema.state_dict()[name]) for name, value in before.items())
    report = install_memory_routing(ema, "S16")
    assert all(layer["already_installed"] for layer in report["layers"])
    values, shapes, locations, logits = _core_inputs()
    source_output = model.decoder.layers[0].cross_attn.ms_deformable_attn_core(
        values, shapes, locations, logits.softmax(-1), [3, 6, 3])
    ema_output = ema.decoder.layers[0].cross_attn.ms_deformable_attn_core(
        values, shapes, locations, logits.softmax(-1), [3, 6, 3])
    assert torch.equal(source_output, ema_output)


def test_repeated_same_arm_is_noop_and_conflicting_install_is_rejected():
    model = _transformer()
    install_memory_routing(model, "s8")
    cores = [layer.cross_attn.ms_deformable_attn_core for layer in model.decoder.layers]
    report = install_memory_routing(model, "S8")
    assert all(layer["already_installed"] for layer in report["layers"])
    for arm in ("FULL", "S16", "S32"):
        with _raises(ValueError, match="different memory-routing arm"):
            install_memory_routing(model, arm)
    assert all(layer.cross_attn.ms_deformable_attn_core is core
               for layer, core in zip(model.decoder.layers, cores))


@_cases("case", ["points", "strides", "gaze", "encoder_only", "core", "reshape", "discrete"])
def test_unsupported_installs_fail_before_mutating_any_layer(case):
    model = _transformer()
    layer = model.decoder.layers[-1].cross_attn
    if case == "points":
        layer.num_points_list = [4, 4, 4]
    elif case == "strides":
        model.feat_strides = [4, 8, 16]
    elif case == "gaze":
        model.gaze_cross_attn_type = "vanilla"
    elif case == "encoder_only":
        model.encoder_only_detection = True
    elif case == "core":
        layer.ms_deformable_attn_core = lambda *args: None
    elif case == "reshape":
        layer.ms_deformable_attn_core = functools.partial(
            deformable_attention_core_func_v2, method="default", value_shape="reshape")
    elif case == "discrete":
        layer.method = "discrete"
    cores = [entry.cross_attn.ms_deformable_attn_core for entry in model.decoder.layers]
    with _raises((ValueError, TypeError)):
        install_memory_routing(model, "S32")
    assert all(entry.cross_attn.ms_deformable_attn_core is core
               for entry, core in zip(model.decoder.layers, cores))


@_cases("case", ["flattened", "missing", "length", "batch", "coordinates", "weights", "points", "shape"])
def test_unsupported_runtime_inputs_are_rejected(case):
    values, shapes, locations, logits = _core_inputs()
    weights, points = logits.softmax(-1), [3, 6, 3]
    if case == "flattened":
        values = torch.randn(1, 21, 2, 4)
    elif case == "missing":
        values = values[:2]
    elif case == "length":
        shapes = [(4, 3), (2, 2), (1, 1)]
    elif case == "batch":
        locations = locations.expand(2, -1, -1, -1, -1)
    elif case == "coordinates":
        locations = locations[..., 0]
    elif case == "weights":
        weights = weights[..., :-1]
    elif case == "points":
        points = [4, 4, 4]
    elif case == "shape":
        shapes = [(4.0, 4), (2, 2), (1, 1)]
    original = functools.partial(deformable_attention_core_func_v2, method="default")
    with _raises((ValueError, TypeError)):
        RoutedDeformableCore(original, 0)(values, shapes, locations, weights, points)


@_cases("arm", [None, "ALL", "S4", 16])
def test_unknown_arm_is_rejected(arm):
    with _raises(ValueError, match="arm must be"):
        install_memory_routing(_transformer(), arm)


def test_routed_core_rejects_invalid_selected_level_and_nested_wrapper():
    original = functools.partial(deformable_attention_core_func_v2, method="default")
    for level in (-1, 3, True, 1.0):
        with _raises(ValueError):
            RoutedDeformableCore(original, level)
    with _raises(ValueError, match="nest"):
        RoutedDeformableCore(RoutedDeformableCore(original, 1), 1)


class TestMemoryRouting(unittest.TestCase):
    pass


# Generate one independently reported unittest per table row.  Removing the
# original globals also keeps this file compatible with pytest collection.
for _name, _function in list(globals().items()):
    if not _name.startswith("test_") or not callable(_function):
        continue
    if hasattr(_function, "_memory_cases"):
        _names, _rows = _function._memory_cases
        for _index, _row in enumerate(_rows):
            _arguments = (_row,) if len(_names) == 1 else tuple(_row)
            def _method(self, function=_function, arguments=_arguments):
                function(*arguments)
            setattr(TestMemoryRouting, _name + "_" + str(_index), _method)
    else:
        def _method(self, function=_function):
            function()
        setattr(TestMemoryRouting, _name, _method)
    del globals()[_name]

del _name, _function, _method, _names, _rows, _index, _row, _arguments


if __name__ == "__main__":
    unittest.main()
