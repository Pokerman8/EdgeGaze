"""Export an EdgeGaze model at a fixed query budget and resolution."""
import argparse
from pathlib import Path

import torch
import torch.nn as nn

from edgegaze import inference_model, model_options, query_options


class TensorOutputWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor):
        outputs = self.model(images)
        names = (
            "pred_logits",
            "pred_boxes",
            "pred_gaze_watch_outside",
            "pred_gaze_heatmap",
            "pred_gaze_heatmap_logits",
        )
        return tuple(outputs[name] for name in names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_options(parser)
    query_options(parser)
    parser.set_defaults(device="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--format", choices=("onnx",), default="onnx")
    parser.add_argument("--deploy", action="store_true", help="Fuse supported modules for inference")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    model = inference_model(args)
    if args.deploy:
        model.deploy()
        model.eval()
    wrapper = TensorOutputWrapper(model).eval()
    dummy = torch.zeros(1, 3, 640, 640, device=args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper, (dummy,), str(args.output), opset_version=args.opset,
            input_names=["images"],
            output_names=["pred_logits", "pred_boxes", "pred_gaze_watch_outside",
                          "pred_gaze_heatmap", "pred_gaze_heatmap_logits"],
            do_constant_folding=True, dynamo=False,
        )
    import onnx

    onnx.checker.check_model(str(args.output))
    print(f"Checked {args.output}")


if __name__ == "__main__":
    main()
