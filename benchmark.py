"""Time batch-one inference on a fixed, ordered image list."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from PIL import Image

from demo import PREPROCESS
from edgegaze import inference_model, model_options, query_options


def images(manifest, device):
    files = [line.strip() for line in manifest.read_text().splitlines() if line.strip()]
    if not files:
        raise ValueError("Empty image list")
    for filename in files:
        with Image.open(manifest.parent / filename) as image:
            yield PREPROCESS(image.convert("RGB")).unsqueeze(0).to(device)


def runner(args):
    if args.backend == "torch":
        return inference_model(args)
    if not args.device.startswith("cuda"):
        raise ValueError("TensorRT requires a CUDA device")
    from tools.trt_runner import TRTModule

    engine = TRTModule(args.engine, args.device)
    if engine.inputs != ["images"] or engine.input_shape() != (1, 3, 640, 640):
        raise ValueError("Expected a static EdgeGaze image engine")
    return lambda image: engine({"images": image})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("torch", "tensorrt"), default="torch")
    parser.add_argument("--images", type=Path, required=True, help="Text file with one path per line")
    parser.add_argument("--warmup", type=int, default=50)
    model_options(parser, training=True)
    query_options(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", type=Path)
    source.add_argument("--engine", type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or (args.backend == "torch") != (args.weights is not None):
        parser.error("Use --weights with torch, --engine with tensorrt and nonnegative warmup")
    predict = runner(args)
    timings = []
    for image in images(args.images, args.device):
        if not timings:
            for _ in range(args.warmup):
                predict(image)
        if image.is_cuda:
            torch.cuda.synchronize(image.device)
        start = time.perf_counter()
        predict(image)
        if image.is_cuda:
            torch.cuda.synchronize(image.device)
        timings.append((time.perf_counter() - start) * 1000)
    print(json.dumps({"backend": args.backend, "batch_size": 1, "warmup": args.warmup,
                      "images": len(timings), "mean_ms": statistics.mean(timings),
                      "median_ms": statistics.median(timings), "std_ms": statistics.pstdev(timings)},
                     indent=2))


if __name__ == "__main__":
    main()
