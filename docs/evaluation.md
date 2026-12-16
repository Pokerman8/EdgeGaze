# Evaluation

```bash
python evaluate.py --dataset gf --weights outputs/gf/best.pth --protocol all --output results/gf.json
python evaluate.py --dataset vat --weights outputs/vat/best.pth --protocol paper
python evaluate.py --dataset goo --weights outputs/gf/best.pth --protocol head_only
python evaluate.py --dataset childplay --weights outputs/gf/best.pth --num-queries 20 30 40 50
```

The evaluation command prefers EMA, then raw model tensors. Loading is strict.
Use `--limit 8` only for a smoke test. Limited runs are tagged as partial.
A query sweep changes the decoder budget at inference, not the checkpoint or
annotation count. The default budget is 20. For the validation-selected
checkpoints the reference evaluation batch size is 16. Reduce it with
`--batch-size` if necessary. Floating-point score rounding and hence the
order of nearly tied detections can differ slightly across batch sizes. Keep the same model and
`--ablation` as the training run.

| Protocol | Assignment and reporting |
| --- | --- |
| `paper` | Joint Hungarian assignment on all queries, including ground-truth gaze and in/out. The original table's mAP column is labelled `matched_pair_hit_rate`, not PR-based AP. |
| `head_only` | Score-ordered one-to-one head matching at IoU ≥ 0.5. Scores below 0.001 are excluded before matching. No gaze or outside labels enter assignment. |
| `strict_ap` | Detection-first, globally ranked head AP and fixed-identity pair AP. Extra and duplicate detections contribute false positives. |
| `all` | Run both assignments on the same raw outputs and report all groups separately. |

For head-only scoring, read `head_recall`, `heads_missed`, `duplicate_predictions`
and `extra_predictions` alongside conditional AUC/L2. `pair_success_recall` uses
all eligible annotated pairs, including misses as failures. On GazeFollow, a
hit uses L2 < 0.15 to the mean target with no extra in/out gate. Unmatched
predictions are counted separately, not folded into that hit rate. Strict AP
can penalize real but unannotated people; no detector-generated ignore
regions are silently applied. Invalid prediction geometry is not repaired.

For GOO-Real the dense split uses per-image 5×5 grid AUC. For ChildPlay
the native AUC uses a Gaussian tolerance region. Head recall includes all
annotated people in the evaluated frames; gaze metrics are conditional on
eligible labels. Out-of-frame AP treats outside as positive. Undefined
statistics are null, not zero.

To evaluate another model with **predicted** heads, use
`evaluation.detection.Evaluator` with the same protocol and annotations.
Pass one record per image with a unique `image_id`, `image_size` (width,
height), `targets` from `evaluation.records.target_record` and a list of
`predictions`. Each prediction contains a normalized `bbox_xyxy`, head
`score`, `inout_score` (probability of being inside), and a 2-D
`gaze_heatmap`. See `evaluation.records.predictions` for an adapter.

## Other-head diagnostic

Use `python -m tools.other_heads observations.jsonl` for an independent
annotation diagnostic. Each line contains a gazer's normalized `own_box`
and an array of `head_boxes` in XYXY order plus `gaze_points` in XY order.
Use valid in-frame annotations only. The diagnostic counts a point at most
once and excludes both the gazer's head and overlapping detector duplicates
(IoU ≥ 0.5) before checking other heads. These are point counts, not
area-normalized prior lift or a reproduction of historical figure statistics.
