"""Train a detector using a configured local YOLOv13 installation."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--model", type=Path, required=True, help="Model YAML file")
    parser.add_argument("--data", type=Path, default=Path("data.yaml"), help="Dataset YAML file")
    parser.add_argument("--epochs", type=int, default=200, help="Maximum epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size in pixels")
    parser.add_argument("--seed", type=int, default=0, help="Training seed")
    args = parser.parse_args()

    for path in (args.model, args.data):
        if not path.expanduser().is_file():
            parser.error(f"File not found: {path}")
    if min(args.epochs, args.batch, args.imgsz) < 1 or args.seed < 0:
        parser.error("Use positive epochs, batch size and image size, and a nonnegative seed.")

    from ultralytics import YOLO

    model = YOLO(str(args.model.expanduser().resolve()))
    model.train(
        data=str(args.data.expanduser().resolve()),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()


