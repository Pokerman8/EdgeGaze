"""Original all-query assignment with target-dependent matching costs."""
import math

from engine.edgecrafter.matcher import HungarianMatcher
from engine.gaze.evaluation import GazeCocoEvaluation

WEIGHTS = {"cost_bbox": 5, "cost_class": 2, "cost_gaze_heatmap": 0,
           "cost_gaze_point": 100, "cost_gaze_watch_outside": 5, "cost_giou": 2}


def paper_evaluator(dataset):
    matcher = HungarianMatcher(
        weight_dict=WEIGHTS, use_focal_loss=True, alpha=.25, gamma=2.,
        gaze_heatmap_cost_type='l2', gaze_heatmap_size=64,
        stage2_weight_dict=None, switch_epoch=None)
    native_auc = {'goo': 'grid', 'childplay': 'gaussian_tolerance'}.get(dataset)
    return GazeCocoEvaluation(
        matcher=matcher, val_dataset=None, gaze_heatmap_size=64,
        include_watch_outside_ap=dataset == 'vat', use_hungarian_gaze_eval=False,
        use_coco_greedy_eval=False, report_gazehta_metrics=True,
        gazehta_include_min_distance=dataset == 'gazefollow',
        gazehta_native_auc=native_auc)


def table_columns(dataset, metrics):
    if dataset == 'gazefollow':
        names = {'AUC': 'gazehta_auc', 'matched_pair_hit_rate': 'gazehta_map',
                 'Avg_L2': 'gazehta_avg_distance', 'Min_L2': 'gazehta_min_distance'}
    elif dataset == 'vat':
        names = {'AUC': 'gazehta_auc', 'matched_pair_hit_rate': 'gazehta_map',
                 'Avg_L2': 'gazehta_avg_distance', 'Out_AP': 'gazehta_watch_outside_ap'}
    else:
        names = {'AUC': 'gazehta_native_auc', 'L2': 'gazehta_avg_distance'}
    return {name: metrics[key] for name, key in names.items()}


def paper_result(evaluator, dataset):
    metrics = {name: metric.get_metrics()[name] for name, metric in evaluator.gazehta_evals.items()}
    return {key: float(value) if math.isfinite(value) else None for key, value in table_columns(dataset, metrics).items()}
