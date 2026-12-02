"""
Generate a small synthetic weld defect dataset for pipeline testing.
Creates fake weld images with labeled "defects" so training runs end-to-end.
Your team replaces this with the real Roboflow dataset.
"""
import cv2
import numpy as np
from pathlib import Path
import random
import yaml

CLASSES = ["crack", "porosity", "undercut", "lack_of_fusion", "spatter", "good_weld"]
IMG_SIZE = 640
N_TRAIN = 120
N_VAL = 30


def make_weld_image(size=IMG_SIZE):
    """Generate a synthetic weld-like image."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    # Metal background — gray with noise
    base = random.randint(80, 140)
    img[:] = base
    noise = np.random.normal(0, 15, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Weld bead — bright horizontal stripe
    y_center = size // 2 + random.randint(-40, 40)
    bead_h = random.randint(30, 60)
    bead_color = random.randint(160, 220)
    cv2.rectangle(img, (0, y_center - bead_h // 2),
                  (size, y_center + bead_h // 2), (bead_color, bead_color - 10, bead_color - 20), -1)

    # Add some texture lines
    for _ in range(random.randint(3, 8)):
        y = random.randint(0, size)
        cv2.line(img, (0, y), (size, y), (base + 20, base + 15, base + 10), 1)

    return img, y_center, bead_h


def add_defect(img, cls_id, y_center, bead_h, size=IMG_SIZE):
    """Add a synthetic defect and return YOLO-format label."""
    if cls_id == 0:  # crack — dark line
        x1 = random.randint(50, size - 150)
        y1 = y_center + random.randint(-bead_h // 2, bead_h // 2)
        length = random.randint(40, 120)
        angle = random.randint(-30, 30)
        x2 = x1 + int(length * np.cos(np.radians(angle)))
        y2 = y1 + int(length * np.sin(np.radians(angle)))
        cv2.line(img, (x1, y1), (x2, y2), (30, 30, 30), random.randint(2, 4))
        cx, cy = (x1 + x2) / 2 / size, (y1 + y2) / 2 / size
        w, h = abs(x2 - x1 + 20) / size, abs(y2 - y1 + 20) / size

    elif cls_id == 1:  # porosity — dark circles
        cx_px = random.randint(80, size - 80)
        cy_px = y_center + random.randint(-bead_h // 3, bead_h // 3)
        r = random.randint(5, 15)
        for _ in range(random.randint(2, 5)):
            dx, dy = random.randint(-10, 10), random.randint(-10, 10)
            cv2.circle(img, (cx_px + dx, cy_px + dy), r, (40, 40, 40), -1)
        cx, cy = cx_px / size, cy_px / size
        w, h = 60 / size, 50 / size

    elif cls_id == 2:  # undercut — groove along edge
        x1 = random.randint(50, size - 200)
        y1 = y_center - bead_h // 2 + random.choice([-5, bead_h + 5])
        length = random.randint(60, 150)
        cv2.line(img, (x1, y1), (x1 + length, y1), (50, 45, 40), 3)
        cx, cy = (x1 + length / 2) / size, y1 / size
        w, h = (length + 10) / size, 15 / size

    elif cls_id == 3:  # lack of fusion — dark patch
        cx_px = random.randint(80, size - 80)
        cy_px = y_center + random.randint(-bead_h // 3, bead_h // 3)
        rw, rh = random.randint(20, 40), random.randint(15, 30)
        cv2.ellipse(img, (cx_px, cy_px), (rw, rh), 0, 0, 360, (35, 35, 35), -1)
        cx, cy = cx_px / size, cy_px / size
        w, h = (rw * 2 + 10) / size, (rh * 2 + 10) / size

    elif cls_id == 4:  # spatter — bright dots around bead
        cx_px = random.randint(80, size - 80)
        cy_px = y_center + random.choice([-1, 1]) * (bead_h // 2 + random.randint(10, 40))
        for _ in range(random.randint(3, 8)):
            dx, dy = random.randint(-20, 20), random.randint(-15, 15)
            r = random.randint(2, 6)
            cv2.circle(img, (cx_px + dx, cy_px + dy), r, (200, 200, 190), -1)
        cx, cy = cx_px / size, cy_px / size
        w, h = 60 / size, 50 / size

    else:  # good weld — no defect added
        cx, cy = 0.5, y_center / size
        w, h = 0.6, bead_h / size

    # Clamp
    w = min(w, 0.9)
    h = min(h, 0.9)
    cx = max(w / 2, min(cx, 1 - w / 2))
    cy = max(h / 2, min(cy, 1 - h / 2))

    return f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def generate_dataset(base_dir="data/weld_demo"):
    base = Path(base_dir)
    for split, n in [("train", N_TRAIN), ("valid", N_VAL)]:
        img_dir = base / split / "images"
        lbl_dir = base / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for i in range(n):
            img, yc, bh = make_weld_image()
            # 1-3 defects per image (or good weld)
            if random.random() < 0.15:
                cls_id = 5  # good weld
                labels = [add_defect(img, cls_id, yc, bh)]
            else:
                n_defects = random.randint(1, 3)
                labels = []
                for _ in range(n_defects):
                    cls_id = random.randint(0, 4)
                    labels.append(add_defect(img, cls_id, yc, bh))

            fname = f"weld_{split}_{i:04d}"
            cv2.imwrite(str(img_dir / f"{fname}.jpg"), img)
            (lbl_dir / f"{fname}.txt").write_text("\n".join(labels) + "\n")

    # Write data.yaml
    data_yaml = {
        "train": str((base / "train" / "images").resolve()),
        "val": str((base / "valid" / "images").resolve()),
        "nc": len(CLASSES),
        "names": CLASSES,
    }
    yaml_path = base / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False)

    print(f"Dataset created: {N_TRAIN} train + {N_VAL} val images")
    print(f"Config: {yaml_path}")


if __name__ == "__main__":
    generate_dataset()
