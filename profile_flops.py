"""Count parameters and forward FLOPs for EdgeGaze on CPU without a checkpoint."""
import argparse
import json

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from edgegaze import MODELS, config_for, query_options


def count_flops(model, image):
    # The fused CPU attention kernel can hide both matrix products from the counter.
    with torch.no_grad(), sdpa_kernel([SDPBackend.MATH]), FlopCounterMode(display=False) as counter:
        model(image)
    return counter.get_total_flops()


def profile_model(name, num_queries=20, *, deploy=True):
    cfg = config_for(name)
    # deploy() modifies modules in place, so use a fresh model for each measurement.
    model = cfg.model.cpu()
    model.decoder.num_queries = num_queries
    if deploy:
        model.deploy()
    model.eval()
    image = torch.randn(1, 3, *cfg.yaml_cfg["eval_spatial_size"], device="cpu")
    flops = count_flops(model, image)
    return {
        "model": name,
        "input_shape": list(image.shape),
        "num_queries": num_queries,
        "deploy": deploy,
        "parameters": sum(p.numel() for p in model.parameters()),
        "flops": flops,
        "gflops": round(flops / 1e9, 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, help="Profile one variant (default: all three)")
    parser.add_argument("--no-deploy", action="store_true", help="Count before deployment conversion")
    query_options(parser)
    args = parser.parse_args()
    names = [args.model] if args.model else MODELS
    results = [profile_model(name, args.num_queries, deploy=not args.no_deploy) for name in names]
    print(json.dumps({"torch": torch.__version__, "device": "cpu", "sdpa": "math",
                      "results": results}, indent=2))


if __name__ == "__main__":
    main()
