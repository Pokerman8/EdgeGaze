# EdgeGaze

**Efficient End-to-End Multi-Person Gaze Target Detection**

EdgeGaze predicts head boxes, gaze locations and out-of-frame probabilities for
multiple people in a single image pass. It does not need annotated heads or
external scene-prior models at inference time.

| Model | Parameters | Input | Default queries |
| --- | ---: | --- | ---: |
| `edgegaze_n` | 8.5 M | 640 × 640 | 20 |
| `edgegaze_s` | 16.2 M | 640 × 640 | 20 |
| `edgegaze_m` | 26.7 M | 640 × 640 | 20 |

## Quick start

Use Python 3.11 with a matching PyTorch and torchvision installation. From
the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python demo.py --weights checkpoints/edgegaze_m.pth --input photo.jpg
python demo.py --weights checkpoints/edgegaze_m.pth --input clip.mp4 --num-queries 50
```

This is a **source-only release**. Supply a compatible checkpoint and your
own inputs. Weights, dataset annotations, third-party models and media are
not included. Use only trusted checkpoints and datasets. The default model
is M. Set `--model edgegaze_n` or `--model edgegaze_s` for the other variants.
The demo writes annotated images or silent video to `results/`. The display
threshold is independent of evaluation.

## Reproduction

- [Training, data preparation and ablations](docs/training.md)
- [Evaluation protocols and metric definitions](docs/evaluation.md)
- [ONNX export and inference timing](docs/deployment.md)
- [Third-party components](THIRD_PARTY_NOTICES.md)

```bash
python evaluate.py --dataset gf --weights checkpoints/edgegaze_m.pth --protocol all
```

Training selects an EMA checkpoint on a held-out validation set by default.
Testing is a separate command. The original table protocol uses target-assisted
assignment; the head-only protocol does not. Their scores are not interchangeable.
