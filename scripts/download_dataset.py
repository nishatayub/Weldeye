"""
WeldEye — Download weld defect dataset from Roboflow Universe.
Usage: python scripts/download_dataset.py --api-key YOUR_KEY

Get a free API key at https://app.roboflow.com → Settings → API Key
The dataset: Weld_Defects_Dataset (1964 images, YOLOv8 format)
"""
import argparse
from roboflow import Roboflow


def download(api_key: str, output_dir: str = "data/weld_defects"):
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("defect-detection-hrumy").project("weld_defects_dataset")
    version = project.version(1)
    dataset = version.download("yolov8", location=output_dir)
    print(f"\nDataset downloaded to: {output_dir}")
    print(f"YAML config: {output_dir}/data.yaml")
    return dataset


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--api-key", required=True, help="Roboflow API key")
    p.add_argument("--output", default="data/weld_defects")
    args = p.parse_args()
    download(args.api_key, args.output)
