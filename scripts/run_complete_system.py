"""
Complete Employee Monitoring System Runner - Clean Version
"""

import subprocess
import sys
import time
import os
from pathlib import Path
from datetime import datetime

# Define project root
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    
    """Main function to run the complete system"""
    print("🏭 COMPLETE EMPLOYEE MONITORING SYSTEM")
    print("🎯 Starting video analysis and dashboard...")
    
    # Check system ready
    required_files = [
        "src/core/person_detector.py", "src/monitoring/activity_logger.py", 
        "src/ui/dashboard.py", "config/config.py", "config/machine_zones.json", "data/sample.mp4"
    ]
    
    missing = [f for f in required_files if not Path(f).exists()]
    if missing:
        print(f"❌ Missing: {', '.join(missing)}")
        return 1
    
    try:
        import cv2, ultralytics, streamlit, plotly, pandas
        print("✅ System ready")
    except ImportError as e:
        print(f"❌ Missing package: {e}")
        return 1
    
    # Start
    try:
        input("\nPress Enter to start...")
    except KeyboardInterrupt:
        print("👋 Cancelled")
        return 0
    
    # Run analysis
    print("\n🎬 Running video analysis...")
    try:
        result = subprocess.run([
            sys.executable, os.path.join(os.path.dirname(__file__), "run_activity_monitoring.py")
        ], capture_output=False, text=True)
        
        if result.returncode != 0:
            print("❌ Analysis failed")
            return 1
        print("✅ Analysis completed")
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
    
    # Check data
    activity_logs_dir = Path("output/activity_logs")
    if activity_logs_dir.exists():
        csv_files = list(activity_logs_dir.glob("activity_logs_*.csv"))
        if csv_files:
            try:
                import pandas as pd
                df = pd.read_csv(max(csv_files, key=lambda x: x.stat().st_mtime))
                print(f"📊 Sessions: {len(df)} | Operators: {df['Person_ID'].nunique()}")
            except:
                print("📄 Data generated")
    
    # Launch dashboard
    print("\n🚀 Launching dashboard at http://localhost:8501")
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            os.path.join(project_root, "src", "ui", "dashboard.py")
        ])
    except KeyboardInterrupt:
        print("🛑 Dashboard stopped")
    
    print("✅ Complete!")
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
        sys.exit(0)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1) 