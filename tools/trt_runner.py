#!/usr/bin/env python3
"""Minimal TensorRT execution wrapper backed by PyTorch CUDA tensors.

Device memory comes from ``torch`` instead of cuda-python so that the runner
works with whatever CUDA runtime the local ``torch`` build already links
against.  Timing helpers synchronise the torch stream around the engine call.
"""

from __future__ import annotations

from pathlib import Path

import tensorrt as trt
import torch

_TRT_LOGGER = trt.Logger(trt.Logger.ERROR)


def _torch_dtype(trt_dtype) -> torch.dtype:
    return {
        trt.float32: torch.float32,
        trt.float16: torch.float16,
        trt.int32: torch.int32,
        trt.int64: torch.int64,
        trt.int8: torch.int8,
        trt.bool: torch.bool,
    }[trt_dtype]


class TRTModule:
    def __init__(self, engine_path: str | Path, device: str = "cuda"):
        self.device = torch.device(device)
        runtime = trt.Runtime(_TRT_LOGGER)
        self.runtime = runtime
        engine = runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if engine is None:
            raise RuntimeError(f"failed to deserialize engine: {engine_path}")
        self.engine = engine
        self.context = engine.create_execution_context()
        self.names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        self.inputs = [n for n in self.names
                       if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in self.names
                        if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.dtypes = {n: _torch_dtype(engine.get_tensor_dtype(n)) for n in self.names}
        self._keep: list[torch.Tensor] = []

    def input_shape(self, name: str | None = None) -> tuple[int, ...]:
        name = name or self.inputs[0]
        return tuple(self.engine.get_tensor_shape(name))

    def __call__(self, feed: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        self._keep = []
        for name in self.inputs:
            tensor = feed[name].to(self.device, self.dtypes[name]).contiguous()
            # A static input silently ignores set_input_shape, so a wrongly
            # sized tensor would be read as if it had the engine's shape.
            if not self.context.set_input_shape(name, tuple(tensor.shape)):
                raise RuntimeError(
                    f"engine rejected shape {tuple(tensor.shape)} for input "
                    f"{name!r}; engine expects {self.engine.get_tensor_shape(name)}")
            self.context.set_tensor_address(name, tensor.data_ptr())
            self._keep.append(tensor)
        results: dict[str, torch.Tensor] = {}
        for name in self.outputs:
            shape = tuple(self.context.get_tensor_shape(name))
            out = torch.empty(shape, dtype=self.dtypes[name], device=self.device)
            self.context.set_tensor_address(name, out.data_ptr())
            self._keep.append(out)
            results[name] = out
        stream = torch.cuda.current_stream(self.device)
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        return results
