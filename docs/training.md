# Training and ablations

## Data layout

Use the original training annotations and the corresponding images. Paths below
are relative to the repository root. A dataset root can be overridden with
`--data-dir`.

| Dataset | Directory | Expected contents |
| --- | --- | --- |
| GazeFollow | `data/gazefollow_extended` | `train/`, `test2/`, `train_annotations_release.txt`, `test_annotations_release.txt` |
| VideoAttentionTarget | `data/videoattentiontarget` | `images/`, `annotations/train/`, `annotations/test/` |
| GOO-Real | `data/GOO-Real` | `testrealhumansNew.pickle` and its referenced images |
| ChildPlay | `data/ChildPlay-gaze` | `annotations/test/*.csv`, `images/<clip>/` |

GOO-Real and ChildPlay are evaluation-only. No target-domain labels are used
for training or checkpoint selection. Only load pickle files from trusted sources.

### Training-only supervision

Both source datasets also require their matching `train_heads.csv` (auxiliary
faces and head supervision), `priors/saliency_deepgaze2e/` and
`priors/objects_codetr_vitl_coco/train_objects.csv`. Keep path keys consistent
with the annotations; VAT keys omit the `images/` prefix. The generators in
`tools/` use external projects in `third_party/DeepGaze`, `third_party/Co-DETR`
and `third_party/yolov5-crowdhuman`. Install their dependencies separately.
Use the corresponding model weights and configs. See each tool's `--help`
for inventory, sharding and output options. Run generation first, then repeat
with `--finalize` to check coverage and assemble the outputs.

```bash
python tools/generate_saliency_deepgaze2e.py --dataset-root data/gazefollow_extended --image-dirs train
python tools/generate_objects_codetr.py --dataset gazefollow
```

For VAT, use the VAT directory, `--image-dirs images` and `--dataset vat`.
The object generator also uses VAT's `train.csv` and `test.csv` frame lists.
The optional head detector exports candidate boxes for analysis; it is not
a substitute for the original auxiliary training annotations.

## Holdouts

Obtain the two membership lists from GazeHTA (revision
`be9b4f82530e467525e6f2650d6b211b59a16bb9`, under `datasets/gazefollow/` and
`datasets/videoattentiontarget/`). Put the files under `data/lists/`.

```bash
python tools/prepare_splits.py --dataset gf --data-dir data/gazefollow_extended --validation-list data/lists/val_list_gazefollow.npy
python tools/prepare_splits.py --dataset vat --data-dir data/videoattentiontarget --validation-list data/lists/val_clip_list_videoatttarget.npy
```

The split builder checks test identities for disjointness, not accuracy. It
holds out 3,997 whole GF images and six entire VAT shows. Validation uses
training-format annotations and deterministic transforms, without auxiliary
targets. The generated manifests stay local.

## Train

Place the matching detector initialization under `weights/pretrained/ecdet/`
or point `--init` at it. The model YAML fixes the expected detector checksum.
Use new output directories for different runs.

```bash
python train.py --dataset gf --model edgegaze_m --output outputs/gf
python train.py --dataset vat --model edgegaze_m --init outputs/gf/best.pth --output outputs/vat
```

For distributed training, replace `python train.py` with
`torchrun --standalone --nproc-per-node="$LOCAL_PROCESSES" train.py`, setting
`LOCAL_PROCESSES` to the desired number of local CUDA workers. The batch size is
global, not per process; adjust it for the available memory and record any
recipe changes. Training defaults to 10 epochs, using 20% of the training
batches per epoch for VAT. Use `--resume outputs/gf/last.pth` with the same
recipe to continue. Best and last checkpoints are distinct.

Validation selects the highest all-person joint success rate, retaining the
earliest EMA on ties. Heads are matched by decreasing confidence (floor
0.001) at IoU ≥ 0.5. A missed person fails. In-frame success requires an
in-frame prediction and normalized L2 < 0.15 to the mean target. Out-of-frame
success requires predicted outside probability ≥ 0.5. The training loop never
scores the official test set. The historic test-selected results must not be
labelled validation-selected.

## Ablations

Use `--ablation` consistently for training and evaluation:

| Name | Change from full |
| --- | --- |
| `no_prior_loss` | Zero the three prior losses without removing the branches |
| `no_scene` | Disable the scene addition, not the image encoder |
| `separate_heads` | Use spatial KL and a separate in/out BCE classifier |
| `query_only` | Separate heads, no scene or interaction fusion and no prior supervision |
| `memory_s8`, `memory_s16`, `memory_s32` | Route all decoder sampling groups to one level; retain encoder and query initialization |

For a subset of prior losses use `--priors saliency objects`, any subset of
`saliency objects heads`, or an empty `--priors`. All eight combinations keep
the architecture and data loading fixed. The same training inputs are needed.

The fixed-epoch GF comparison uses a **different split**: supply Sharingan's
`val_annotations_new.txt` to the GF split builder with
`--output splits/fixed.json`. Image membership is subtracted from the
original training list, retaining original annotations. Train every arm with
`--split splits/fixed.json --selection last --seed 0`, and evaluate its
`last.pth`. These runs do not use validation-best selection.
