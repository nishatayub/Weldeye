"""
WeldEye — Image preprocessing pipeline
Enhances weld photos before detection: noise reduction, CLAHE, edge sharpening.
"""
import cv2
import numpy as np
from pathlib import Path


def preprocess_weld_image(img: np.ndarray) -> np.ndarray:
    """Full preprocessing pipeline for a weld photo."""
    # 1. Denoise
    denoised = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)

    # 2. Convert to LAB and apply CLAHE to L channel (contrast enhancement)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    # 3. Sharpen edges
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)

    # 4. Blend: 70% sharpened + 30% enhanced (avoid over-sharpening)
    result = cv2.addWeighted(sharpened, 0.7, enhanced, 0.3, 0)
    return result


def preprocess_directory(input_dir: str, output_dir: str):
    """Preprocess all images in a directory."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    images = [f for f in in_path.iterdir() if f.suffix.lower() in extensions]

    print(f"Processing {len(images)} images...")
    for img_file in images:
        img = cv2.imread(str(img_file))
        if img is None:
            print(f"  Skip (can't read): {img_file.name}")
            continue
        processed = preprocess_weld_image(img)
        cv2.imwrite(str(out_path / img_file.name), processed)

    print(f"Done. Output: {out_path}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("input_dir")
    p.add_argument("output_dir")
    args = p.parse_args()
    preprocess_directory(args.input_dir, args.output_dir)
