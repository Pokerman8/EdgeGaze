#!/usr/bin/env python3
"""Build a TensorRT engine from an ONNX graph using the Python API.

Static graphs need no extra flags.  Graphs with a dynamic axis (two-stage gaze
models whose person dimension is the number of detected heads) need one
``--profile name:min,opt,max`` entry per dynamic input, e.g.::

    --profile head_maps:1x32x32,4x32x32,64x32x32
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _parse_profile(spec: str) -> tuple[str, list[tuple[int, ...]]]:
    name, shapes = spec.split(":", 1)
    parts = shapes.split(",")
    if len(parts) != 3:
        raise ValueError(f"--profile needs name:min,opt,max (got {spec!r})")
    return name, [tuple(int(v) for v in p.split("x")) for p in parts]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--workspace-gb", type=float, default=4.0)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--profile", action="append", default=[],
                        help="name:minShape,optShape,maxShape (e.g. head_maps:1x32x32,4x32x32,64x32x32)")
    args = parser.parse_args()

    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser_trt = trt.OnnxParser(network, logger)
    if not parser_trt.parse_from_file(str(args.onnx)):
        errors = [str(parser_trt.get_error(i)) for i in range(parser_trt.num_errors)]
        raise RuntimeError("ONNX parse failed:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, int(args.workspace_gb * (1 << 30))
    )
    if args.fp16:
        if not builder.platform_has_fast_fp16:
            raise RuntimeError("--fp16 requested but the platform has no fast FP16")
        config.set_flag(trt.BuilderFlag.FP16)
    if args.profile:
        profile = builder.create_optimization_profile()
        for spec in args.profile:
            name, (lo, opt, hi) = _parse_profile(spec)
            profile.set_shape(name, lo, opt, hi)
        config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build returned None")
    args.engine.parent.mkdir(parents=True, exist_ok=True)
    args.engine.write_bytes(bytes(serialized))
    print(f"Wrote {args.engine} ({args.engine.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
