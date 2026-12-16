"""Draw the heads and gaze targets of all detected people in an image or video."""
import argparse
from pathlib import Path

import cv2
from PIL import Image
import torch
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from edgegaze import inference_model, model_options, query_options
from evaluation.detection import gaze_peak
from evaluation.records import predictions

PREPROCESS = Compose([Resize((640, 640)), ToTensor(),
                      Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
COLORS = [(55, 215, 255), (230, 140, 45), (110, 230, 100), (220, 85, 230), (30, 125, 255)]


@torch.inference_mode()
def annotate(model, frame, args):
    height, width = frame.shape[:2]
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    outputs = model(PREPROCESS(image).unsqueeze(0).to(args.device))
    rows = next(predictions(outputs))
    for index, row in enumerate(sorted(rows, key=lambda row: -row["score"])):
        left, top, right, bottom = row["bbox_xyxy"]
        if row["score"] < args.threshold or right <= left or bottom <= top:
            continue
        color = COLORS[index % len(COLORS)]
        corner = (int(left * width), int(top * height))
        cv2.rectangle(frame, corner, (int(right * width), int(bottom * height)), color, 2)
        if row["inout_score"] <= 0.5:
            cv2.putText(frame, "OUT", (corner[0], max(16, corner[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
            continue
        point = gaze_peak(row)
        target = int(point[0] * width), int(point[1] * height)
        center = int((left + right) * width / 2), int((top + bottom) * height / 2)
        cv2.line(frame, center, target, color, 2, cv2.LINE_AA)
        cv2.circle(frame, target, 6, color, -1, cv2.LINE_AA)
    return frame


def render_video(model, args, output):
    capture = cv2.VideoCapture(str(args.input))
    writer = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 25
        while True:
            valid, frame = capture.read()
            if not valid:
                break
            if writer is None:
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (frame.shape[1], frame.shape[0]))
                if not writer.isOpened():
                    raise OSError(f"Cannot create {output}")
            writer.write(annotate(model, frame, args))
        if writer is None:
            raise ValueError("Video contains no readable frames")
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_options(parser)
    query_options(parser)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results"), help="Output directory")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not args.input.is_file() or not 0 <= args.threshold <= 1:
        parser.error("Supply an input file and threshold in [0, 1]")
    args.output.mkdir(parents=True, exist_ok=True)
    model = inference_model(args)
    frame = cv2.imread(str(args.input))
    output = args.output / (args.input.stem + ("_gaze.jpg" if frame is not None else "_gaze.mp4"))
    if frame is None:
        render_video(model, args, output)
    elif not cv2.imwrite(str(output), annotate(model, frame, args)):
        raise OSError(f"Cannot save {output}")
    print(output)


if __name__ == "__main__":
    main()
