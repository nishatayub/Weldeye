"""
WeldEye — Run detection on a single image or directory.
Usage: python scripts/detect.py image.jpg [--model runs/weld/train/weights/best.pt]
"""
import argparse
import json
from pathlib import Path
from ultralytics import YOLO
from preprocess import preprocess_weld_image
import cv2


# Defect severity mapping (simplified ISO 5817)
SEVERITY = {
    "crack":          "Critical — reject (ISO 5817 Level D fail)",
    "porosity":       "Major — may need repair (depends on size/density)",
    "undercut":       "Moderate — measure depth vs. Level B/C/D thresholds",
    "lack of fusion": "Critical — reject (all quality levels)",
    "spatter":        "Minor — cosmetic, clean if needed",
    "good weld":      "Pass",
    # generic fallback names from some datasets
    "Bad Weld":       "Defect detected — manual review needed",
    "Defect":         "Defect detected — manual review needed",
    "Good Weld":      "Pass",
    "Good weld":      "Pass",
}


def detect(image_path: str, model_path: str, conf: float = 0.25,
           preprocess: bool = True, save_dir: str = "runs/weld/detect"):
    """Run detection on one image, return results dict."""
    model = YOLO(model_path)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {image_path}")

    if preprocess:
        img = preprocess_weld_image(img)

    results = model(img, conf=conf)[0]

    detections = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        cls_name = results.names[cls_id]
        conf_val = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append({
            "class": cls_name,
            "confidence": round(conf_val, 3),
            "severity": SEVERITY.get(cls_name, "Unknown — review manually"),
            "bbox": [round(c, 1) for c in [x1, y1, x2, y2]],
        })

    # Save annotated image
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    annotated = results.plot()
    out_file = save_path / f"result_{Path(image_path).name}"
    cv2.imwrite(str(out_file), annotated)

    report = {
        "image": image_path,
        "total_defects": len([d for d in detections if d["severity"] != "Pass"]),
        "total_good": len([d for d in detections if d["severity"] == "Pass"]),
        "detections": detections,
        "annotated_image": str(out_file),
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image", help="Image file or directory")
    p.add_argument("--model", default="runs/weld/train/weights/best.pt")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--no-preprocess", action="store_true")
    args = p.parse_args()
    detect(args.image, args.model, args.conf, not args.no_preprocess)
