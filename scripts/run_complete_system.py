"""
Run the complete system: video analysis first, then the Streamlit analytics dashboard.

Usage (from anywhere):
    python scripts/run_complete_system.py                       # uses VIDEO_SOURCE from config/config.py
    python scripts/run_complete_system.py --video data/my.mp4
    python scripts/run_complete_system.py --dashboard-only      # just open the dashboard on existing logs
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DASHBOARD = os.path.join(PROJECT_ROOT, "src", "ui", "dashboard.py")
ACTIVITY_LOGS_DIR = Path(PROJECT_ROOT) / "activity_logs"


def print_summary() -> None:
    """Prints a one-line summary of the latest activity log, if there is one."""
    csv_files = list(ACTIVITY_LOGS_DIR.glob("activity_logs_*.csv"))
    if not csv_files:
        print("📄 No activity log found (were any machine zones visited?)")
        return
    try:
        import pandas as pd
        df = pd.read_csv(max(csv_files, key=lambda p: p.stat().st_mtime))
        operators = df["Person_ID"].nunique() if "Person_ID" in df.columns else "?"
        print(f"📊 Zone sessions: {len(df)} | Operators: {operators}")
    except Exception as e:  # summary is informational only
        print(f"📄 Logs written to {ACTIVITY_LOGS_DIR} ({e})")


def launch_dashboard() -> None:
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print("❌ Streamlit is not installed: pip install -r requirements.txt")
        return
    print("\n🚀 Launching dashboard at http://localhost:8501 (Ctrl+C to stop)")
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", DASHBOARD], cwd=PROJECT_ROOT)
    except KeyboardInterrupt:
        print("🛑 Dashboard stopped")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run video analysis and then the analytics dashboard")
    parser.add_argument("--video", default=None,
                        help="video file, camera index or rtsp:// URL (default: VIDEO_SOURCE in config/config.py)")
    parser.add_argument("--dashboard-only", action="store_true", help="skip the analysis, only open the dashboard")
    args = parser.parse_args()

    print("🏭 COMPLETE EMPLOYEE MONITORING SYSTEM")
    if not args.dashboard_only:
        print("\n🎬 Step 1/2: video analysis")
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import run_activity_monitoring
        code = run_activity_monitoring.run(args.video)
        if code != 0:
            print("❌ Analysis failed")
            return code
        print_summary()

    print("\n📊 Step 2/2: dashboard")
    launch_dashboard()
    print("✅ Done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
