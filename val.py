"""Validate a trained checkpoint using a configured local YOLOv13 installation."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--weights", type=Path, required=True, help="Trained checkpoint")
    parser.add_argument("--data", type=Path, default=Path("data.yaml"), help="Dataset YAML file")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size in pixels")
    parser.add_argument("--conf", type=float, default=0.001, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    parser.add_argument("--max-det", type=int, default=300, help="Maximum detections per image")
    args = parser.parse_args()

    for path in (args.weights, args.data):
        if not path.expanduser().is_file():
            parser.error(f"File not found: {path}")
    if min(args.batch, args.imgsz, args.max_det) < 1:
        parser.error("Use a positive batch size, image size and detection limit.")
    if not (0 <= args.conf <= 1 and 0 <= args.iou <= 1):
        parser.error("Confidence and IoU thresholds must be between 0 and 1.")

    from ultralytics import YOLO

    model = YOLO(str(args.weights.expanduser().resolve()))
    model.val(
        data=str(args.data.expanduser().resolve()),
        batch=args.batch,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
    )


if __name__ == "__main__":
    main()

