# Export and inference timing

Install ONNX in addition to the base requirements. The optional TensorRT
steps need a compatible TensorRT Python installation and CUDA runtime.
Build engines on the target system; do not distribute serialized engines as
portable model weights.

```bash
python -m pip install onnx
python export.py --model edgegaze_m --weights checkpoints/edgegaze_m.pth --output outputs/model.onnx
python tools/build_engine.py --onnx outputs/model.onnx --engine outputs/model.engine --fp16
```

The static input `images` is a float32 RGB tensor with shape (1, 3, 640, 640).
Resize to 640 × 640, divide by 255, and normalize with mean
(0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225).
The query budget is fixed at export; pass `--num-queries` to change it.
Module fusion is opt-in via `--deploy`.

The graph outputs head logits, normalized center-width-height boxes,
outside logits, flattened spatial scores and raw gaze logits. Apply sigmoid
to the binary logits. The unified head has 4,096 spatial bins and one
outside bin. The demo plots the spatial argmax using column/64 and row/64.
Thresholding, drawing and file I/O are not part of the graph.

## Model complexity

Run these commands from the repository root. No checkpoint or dataset is needed.

```bash
python profile_flops.py
python profile_flops.py --no-deploy
python profile_flops.py --model edgegaze_m --num-queries 50
```

The first command reproduces the model zoo. It measures one FP32 forward pass
on CPU in evaluation mode with gradients disabled, using a 640 × 640 image and
20 queries. Each model is freshly built and converted with `deploy()` before
counting all parameters, including frozen ones. Use `--no-deploy` for the
unconverted model used by the default PyTorch demo.

| Model | Parameters before deploy | GFLOPs before deploy | Parameters after deploy | GFLOPs after deploy |
| :--- | ---: | ---: | ---: | ---: |
| EdgeGaze-N | 8,534,258 | 26.6763 | 8,524,270 | 26.6586 |
| EdgeGaze-S | 16,216,522 | 48.3506 | 16,189,468 | 48.2687 |
| EdgeGaze-M | 26,748,114 | 82.5338 | 26,584,428 | 81.7966 |

These results use PyTorch 2.8.0 and torchvision 0.23.0. We follow the
[EdgeCrafter](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/main/ecdetseg/engine/misc/profiler_utils.py)
and [H2-DETR](https://github.com/Intellindust-AI-Lab/H2-DETR/blob/main/engine/misc/profiler_utils.py)
profiling protocol. PyTorch's `FlopCounterMode` counts a multiply-add as two
FLOPs. The totals cover supported operators in the model forward pass and
exclude image preprocessing and postprocessing.

**Correction.** With PyTorch 2.8.0 on CPU, the default fused attention kernel
hid both attention matrix products from the counter. This reproduces the
earlier estimates of 10.9, 24.7 and 51.0 GFLOPs before deployment conversion.
Forcing `SDPBackend.MATH` only while counting makes both products visible.
For EdgeGaze-M, 12 layers with 1,601 tokens and width 256 account for
`12 × 4 × 1,601² × 256` FLOPs, or 31.4966 GFLOPs. Deployment conversion
separately reduces the count by 0.7373 GFLOPs. The profiling setting leaves
training, inference and latency benchmarks unchanged.

## Benchmark

Prepare a text file with one image per line, relative to that file or absolute.
Use the same ordered input list, batch size one and warm-up count for comparisons.

```bash
python benchmark.py --images inputs.txt --backend torch --weights checkpoints/edgegaze_m.pth
python benchmark.py --images inputs.txt --backend tensorrt --engine outputs/model.engine
```

The runner warms up on the first image 50 times by default and measures one
synchronized call per image. Timing includes Python invocation and output
allocation but excludes decoding, preprocessing, input transfer and rendering.
This is not sensor-to-display latency or a measurement of power or memory use.
For TensorRT, precision, query count and model variant are properties of the
supplied engine. Keep these choices fixed for a comparable run.
