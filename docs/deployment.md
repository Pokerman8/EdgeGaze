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
