"""
WeldEye — Step 1: Train YOLOv8 on weld defect dataset
Usage: python scripts/train.py [--epochs 50] [--model yolov8n.pt]
"""
import argparse
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on weld defects")
    parser.add_argument("--data", default="data/weld_defects/data.yaml",
                        help="Path to dataset YAML")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="Pretrained model (yolov8n/s/m)")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Image size")
    parser.add_argument("--batch", type=int, default=16,
                        help="Batch size")
    parser.add_argument("--project", default="runs/weld",
                        help="Save directory")
    parser.add_argument("--name", default="train",
                        help="Experiment name")
    args = parser.parse_args()

    # Load pretrained YOLOv8
    model = YOLO(args.model)

    # Train
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        patience=15,        # early stopping
        save=True,
        plots=True,
        verbose=True,
    )

    # Validate
    metrics = model.val()
    print(f"\n{'='*50}")
    print(f"mAP50:    {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"{'='*50}")

    # Export best model
    best = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"\nBest model saved: {best}")
    return metrics


if __name__ == "__main__":
    main()
