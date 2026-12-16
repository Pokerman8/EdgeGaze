"""Shared model construction for training, scoring and deployment."""
import random
from pathlib import Path

import numpy as np
import torch

from engine.core import YAMLConfig
from engine.gaze.routing import install_memory_routing

CONFIGS = Path(__file__).resolve().parent / "configs"
MODELS = ("edgegaze_n", "edgegaze_s", "edgegaze_m")
ABLATIONS = ("full", "query_only", "no_prior_loss", "no_scene", "separate_heads",
             "memory_s8", "memory_s16", "memory_s32")
PRIORS = ("saliency", "objects", "heads")


def model_options(parser, training=False):
    parser.add_argument("--model", choices=MODELS, default="edgegaze_m")
    parser.add_argument("--ablation", choices=ABLATIONS, default="full")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    if not training:
        parser.add_argument("--weights", type=Path, required=True)


def query_options(parser, sweep=False):
    parser.add_argument("--num-queries", type=int, choices=(20, 30, 40, 50),
                        nargs="+" if sweep else None, default=[20] if sweep else 20)


def config_for(model_name, ablation="full", priors=None, **options):
    if model_name not in MODELS or ablation not in ABLATIONS:
        raise ValueError("Unknown model or ablation")
    if priors is not None and (ablation != "full" or not set(priors) <= set(PRIORS)):
        raise ValueError("Specify priors only for the full model")
    options["task"] = "gaze"
    options["ablation"] = ablation
    cfg = YAMLConfig(str(CONFIGS / "models" / f"{model_name}.yaml"), **options)
    decoder = cfg.yaml_cfg["EdgeGazeTransformer"]
    losses = cfg.yaml_cfg["EdgeGazeECDetCriterion"]
    if ablation == "no_scene":
        decoder["saf_fuse"] = False
    if ablation == "query_only":
        decoder.update(use_saf=False, saf_fuse=False, use_gaze_interaction=False)
    if ablation in ("query_only", "separate_heads"):
        decoder["use_unified_gaze_field"] = False
        losses.update(use_unified_gaze_field=False, loss_gaze_dn_watch_outside_weight=1)
    if ablation in ("no_prior_loss", "query_only"):
        priors = ()
    if priors is not None:
        for name in PRIORS:
            losses[f"loss_saf_{name}_weight"] = float(name in priors)
    if ablation.startswith("memory_"):
        install_memory_routing(cfg.model, ablation.split("_")[1].upper())
    return cfg


def initialize_paired(cfg, model_name):
    """Share the full model's initial tensors, including spatial rows of the joint head."""
    reference = config_for(model_name).model.state_dict()
    torch_state = torch.get_rng_state()
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    for name, tensor in cfg.model.state_dict().items():
        if name not in reference and ".gaze_watch_outside_embed." in name:
            continue
        source = reference[name]
        if ".gaze_heatmap_embed." in name and source.shape != tensor.shape:
            source = source[:-1]
        if source.shape != tensor.shape:
            raise ValueError(f"Incompatible paired tensor: {name}")
        tensor.copy_(source)
    torch.set_rng_state(torch_state)
    np.random.set_state(numpy_state)
    random.setstate(python_state)


def load_weights(model, path, require_ema=False, ablation="full"):
    with torch.serialization.safe_globals([set]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("ablation", ablation) != ablation:
        raise ValueError("Checkpoint ablation does not match the model configuration")
    state = checkpoint.get("ema", {}).get("module")
    if state is None:
        if require_ema:
            raise ValueError("A training checkpoint with EMA weights is required")
        state = checkpoint.get("model", checkpoint)
    model.load_state_dict(state, strict=True)
    return checkpoint.get("last_epoch")


def inference_model(args):
    model = config_for(args.model, args.ablation).model
    load_weights(model, args.weights, ablation=args.ablation)
    model.eval()
    if isinstance(args.num_queries, int):
        model.decoder.num_queries = args.num_queries
    return model.to(args.device)
