"""
Run the video analysis only (no dashboard).

Detects people (YOLOv8), estimates their pose (YOLOv8-Pose), classifies each person as
Working / Idle / Sitting, tracks machine-zone entries and exits, and writes logs plus an
annotated video. Press 'q' in the video window to stop early.

Usage (from anywhere):
    python scripts/run_activity_monitoring.py                     # uses VIDEO_SOURCE from config/config.py
    python scripts/run_activity_monitoring.py --video data/my.mp4
    python scripts/run_activity_monitoring.py --video 0           # webcam
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Folders the pipeline writes to (relative to the project root)
OUTPUT_DIRS = ["activity_logs", "output/detection_logs", "models"]

REQUIRED_PACKAGES = ["cv2", "ultralytics", "numpy", "pandas"]


def parse_video_source(value: str):
    """Camera indices are ints, everything else (file path, rtsp:// URL) stays a string."""
    return int(value) if value.isdigit() else value


def check_dependencies() -> bool:
    missing = []
    for module in REQUIRED_PACKAGES:
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    if missing:
        print(f"❌ Missing packages: {', '.join(missing)}")
        print("   Install them with: pip install -r requirements.txt")
        return False
    return True


def check_video_source(source) -> bool:
    if isinstance(source, str) and "://" not in source and not os.path.isfile(source):
        print(f"❌ Video not found: {source}")
        print("   Put a video at data/sample.mp4, set VIDEO_SOURCE in config/config.py,")
        print("   or pass one with --video path/to/video.mp4 (use --video 0 for a webcam).")
        return False
    return True


def run(video=None) -> int:
    """Runs the monitoring pipeline. Returns a process exit code."""
    # All paths in config/config.py are relative to the project root
    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, PROJECT_ROOT)
    for folder in OUTPUT_DIRS:
        os.makedirs(folder, exist_ok=True)

    if not check_dependencies():
        return 1

    from config import config
    if video is not None:
        config.VIDEO_SOURCE = parse_video_source(str(video))
    if not check_video_source(config.VIDEO_SOURCE):
        return 1

    from src.core.person_detector import main as run_detector

    print("🎬 Starting monitoring... (press 'q' in the video window to stop)")
    try:
        run_detector()
    except KeyboardInterrupt:
        print("\n🛑 Stopped by user")
    print("\n✅ Monitoring finished")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run employee activity monitoring on a video")
    parser.add_argument("--video", default=None,
                        help="video file, camera index (0, 1, ...) or rtsp:// URL "
                             "(default: VIDEO_SOURCE in config/config.py)")
    args = parser.parse_args()
    print("🏭 EMPLOYEE MONITORING SYSTEM: video analysis")
    return run(args.video)


if __name__ == "__main__":
    sys.exit(main())
