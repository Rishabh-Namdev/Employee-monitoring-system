#!/usr/bin/env python3
"""
One-time setup for the Employee Monitoring System:
creates the output folders and downloads the YOLOv8 models into models/.

Usage:
    pip install -r requirements.txt
    python setup.py
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DIRECTORIES = ["data", "models", "activity_logs", "output/detection_logs"]
MODELS = ["yolov8n.pt", "yolov8n-pose.pt"]


def create_directories():
    for directory in DIRECTORIES:
        (PROJECT_ROOT / directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ {directory}/")


def download_models() -> bool:
    try:
        from ultralytics import YOLO
    except ImportError:
        print("⚠️  Ultralytics is not installed. Run: pip install -r requirements.txt")
        return False

    os.chdir(PROJECT_ROOT / "models")  # ultralytics downloads into the working directory
    for model in MODELS:
        if Path(model).exists():
            print(f"✓ {model} already present")
        else:
            print(f"📥 Downloading {model}...")
            YOLO(model)
            print(f"✓ {model}")
    return True


def main():
    print("🏭 Employee Monitoring System: setup")
    print("\n📁 Creating folders...")
    create_directories()
    print("\n🤖 Downloading models...")
    download_models()
    print("\n✅ Setup complete. Next steps:")
    print("  1. Put a video at data/sample.mp4 (or use --video / a webcam)")
    print("  2. Draw machine zones: python src/utils/zone_mapper.py data/sample.mp4 config/machine_zones.json")
    print("  3. Run: python scripts/run_complete_system.py")


if __name__ == "__main__":
    main()
