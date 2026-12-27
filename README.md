<div align="center">

<h1><img src="assets/edgegaze.svg" width="36" height="36" alt=""> EdgeGaze</h1>
<h3>Efficient End-to-End Multi-Person Gaze Target Detection</h3>

<p>
  <a href="https://pokerman8.github.io/EdgeGaze/"><img src="assets/edgegaze.svg" alt="" width="18" height="18" align="absmiddle">&nbsp;<strong>Project&nbsp;Page&nbsp;↗</strong></a> &nbsp;·&nbsp;
  <span><img src="assets/arxiv.svg" alt="" width="18" height="18" align="absmiddle">&nbsp;<strong>arXiv&nbsp;Paper</strong>&nbsp;<small>(soon)</small></span> &nbsp;·&nbsp;
  <span><img src="assets/huggingface.svg" alt="" width="20" height="20" align="absmiddle">&nbsp;<strong>HF&nbsp;Weights</strong>&nbsp;<small>(soon)</small></span>
</p>

<p>
  <a href="#quick-start"><strong>Quick&nbsp;start</strong></a>&nbsp;·
  <a href="#model-zoo"><strong>Model&nbsp;zoo</strong></a>&nbsp;·
  <a href="#results"><strong>Results</strong></a>&nbsp;·
  <a href="#training"><strong>Training</strong></a>&nbsp;·
  <a href="#deployment"><strong>Deployment</strong></a>
</p>

<a href="assets/discussion.gif"><img src="assets/discussion.gif" width="49%" alt="Four people around a table, with colored lines linking their head boxes to predicted gaze targets."></a>
<a href="assets/basketball.gif"><img src="assets/basketball.gif" width="49%" alt="Two players on a basketball court, with their predicted gaze targets changing during a shot."></a>

<sub>Each color links a head to its predicted gaze target. Tracking keeps colors consistent across frames.</sub>

</div>

**Where is each person looking?** EdgeGaze takes a single RGB image and predicts head boxes, gaze heatmaps and out-of-frame probabilities in one forward pass. It needs neither head prompts nor a separate detector.

## Quick start

Use Python 3.11 and a matching PyTorch / torchvision pair. Run the following from the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

> **Checkpoint required for inference.** This release includes source code and configurations, not pretrained weights. The examples below assume a compatible EdgeGaze-M checkpoint at `checkpoints/edgegaze_m.pth`. You can also [train a model](#training) and use its `best.pth`.

```bash
python demo.py --weights checkpoints/edgegaze_m.pth --input photo.jpg
python demo.py --weights checkpoints/edgegaze_m.pth --input clip.mp4 --num-queries 50
```

Look in `results/` for `photo_gaze.jpg` or `clip_gaze.mp4`. A line ends at the predicted in-frame target. **OUT** means the target is outside the image. Unlike the previews above, the command-line demo colors detections independently in each frame and writes silent video.

## How it works

[![EdgeGaze architecture: an image encoder feeds person queries, head detection and gaze prediction. The dashed lower panels show training supervision.](assets/architecture.png)](assets/architecture.png)

- **Shared image features.** An EdgeCrafter backbone and encoder process the scene once. Each decoder query predicts a head box, a confidence score and a gaze distribution.
- **Scene Prior Guidance.** During training, saliency maps, object regions and head regions supervise a shared scene representation. The models that produce these priors are not needed at inference.
- **Unified Gaze Distribution.** A single softmax covers 64 × 64 spatial locations and one extra outcome for looking outside the frame.

## Model zoo

All three models use 640 × 640 inputs. Choose a configuration that matches your checkpoint.

| Model | Parameters | GFLOPs | CLI argument | Configuration |
| :--- | ---: | ---: | :--- | :--- |
| EdgeGaze-N | **8.5 M** | **26.7** | `--model edgegaze_n` | [YAML](configs/models/edgegaze_n.yaml) |
| EdgeGaze-S | 16.2 M | 48.3 | `--model edgegaze_s` | [YAML](configs/models/edgegaze_s.yaml) |
| EdgeGaze-M | 26.6 M | 81.8 | `--model edgegaze_m` | [YAML](configs/models/edgegaze_m.yaml) |

We report parameters and GFLOPs after `deploy()` for one image and 20 queries. The corrected GFLOPs include the ViT attention matrix products missing from earlier estimates. Run `python profile_flops.py` to [reproduce the counts](docs/deployment.md#model-complexity) without a checkpoint.

The default budget is **20 queries**. For crowded scenes, try 30, 40 or 50 with the same weights. Each query can represent at most one person. Increasing the budget changes the decoder workload, not the image resolution.

## Results

### EdgeGaze-M across four datasets

The following results use **validation-selected EMA checkpoints** and the `paper` scoring protocol. VideoAttentionTarget (VAT) is fine-tuned from GazeFollow. The two zero-shot rows use the GazeFollow checkpoint directly.

| Dataset | Setting | AUC ↑ | Avg. L2 ↓ | Min. L2 ↓ | Outside AP ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| [GazeFollow](configs/datasets/gf.yaml) | Trained | 0.9592 | 0.0571 | 0.0276 | — |
| [VideoAttentionTarget](configs/datasets/vat.yaml) | Fine-tuned | 0.9756 | 0.0598 | — | 0.9998 |
| [GOO-Real](configs/datasets/goo.yaml) | Zero-shot | 0.9436 | 0.0939 | — | — |
| [ChildPlay](configs/datasets/childplay.yaml) | Zero-shot | 0.9648 | 0.0543 | — | — |

AUC uses a dataset-specific definition: pixel AUC on GazeFollow and VAT, a 5 × 5 grid on GOO-Real, and a Gaussian tolerance region on ChildPlay. Compare scores within a dataset, not across rows.

### What changes when matching uses only heads?

On the same 4,782 GazeFollow images, changing how predictions are assigned to people changes the measured gaze accuracy, even with the **same weights**.

| Matching protocol | Head recall ↑ | AUC ↑ | Avg. L2 ↓ | Min. L2 ↓ | Pair hit rate ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `paper` · target-assisted | — | 0.9592 | 0.0571 | 0.0276 | 0.7894 |
| `head_only` · head geometry | 98.18% | 0.9320 | 0.1298 | 0.0680 | 0.7022 |

The original `paper` protocol uses annotated gaze in Hungarian matching. The `head_only` protocol first filters by head score (≥ 0.001), then matches by head IoU (≥ 0.5). AUC and L2 use the 4,695 matched heads; the 87 misses count as failures in the all-person hit rate. Neither hit rate is detection AP. Use `strict_ap` to penalize duplicate and extra detections.

```bash
python evaluate.py --dataset gf --weights checkpoints/edgegaze_m.pth --protocol all
python evaluate.py --dataset gf --weights checkpoints/edgegaze_m.pth --protocol head_only --num-queries 20 30 40 50
```

See the [evaluation guide](docs/evaluation.md) for metric definitions, partial annotations and scoring another model's predictions.

### Predictions in the wild

[![Three sports scenes comparing Gaze-LLE with detected head prompts, GazeHTA and EdgeGaze from left to right.](assets/qualitative.webp)](assets/qualitative.webp)

**Left to right:** Gaze-LLE with detected head prompts, GazeHTA, and EdgeGaze. Dashed yellow boxes flag missed heads; magenta shading marks apparent gaze errors. These are visual judgments on selected scenes, not benchmark annotations.

## Training

Follow the [data preparation and holdout instructions](docs/training.md) first. Training requires the detector initialization, auxiliary head annotations and scene priors. The validation sets hold out **3,997 GazeFollow images** and **six complete VAT shows**.

```bash
python train.py --model edgegaze_m --dataset gf --output outputs/gf
python train.py --model edgegaze_m --dataset vat --init outputs/gf/best.pth --output outputs/vat
```

By default, validation selects `best.pth`; `last.pth` is the final epoch. The test set is scored separately. The [ablation guide](docs/training.md#ablations) covers query-only prediction, prior losses, separate output heads and single-scale decoder memory.

## Deployment

Export a fixed-shape ONNX model, then build a TensorRT engine on the target system:

```bash
python -m pip install onnx
python export.py --weights checkpoints/edgegaze_m.pth --output outputs/model.onnx
python tools/build_engine.py --onnx outputs/model.onnx --engine outputs/model.engine --fp16
```

The ONNX graph outputs raw predictions. See [deployment and benchmarking](docs/deployment.md) for preprocessing, output shapes, TensorRT requirements and timing boundaries.

## Acknowledgements

EdgeGaze builds on EdgeCrafter and the DETR family. We thank the HGTTR reproduction and GazeHTA contributors for the gaze utilities and evaluation resources. See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and licensing.

## License

The original EdgeGaze source code is licensed under the [Apache License 2.0](LICENSE).
Third-party components retain their own licenses. See [Third-party notices](THIRD_PARTY_NOTICES.md).
The code license does not cover datasets, model weights, the manuscript, or demo media.
