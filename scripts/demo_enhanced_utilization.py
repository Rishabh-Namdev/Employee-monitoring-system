"""
Demo: Enhanced Machine Utilization Tracking

This script demonstrates the new enhanced activity logging system that tracks
machine utilization from video start time, providing:
- Total video duration vs machine usage time
- Machine utilization percentages
- Idle time analysis
- Better metrics for industrial efficiency

Author: AI Assistant
Date: 2025
"""

import subprocess
import sys
import time
import os
from pathlib import Path
import pandas as pd
import json
from datetime import datetime

def check_dependencies():
    """Check if all required dependencies are installed"""
    print("🔍 Checking dependencies...")
    
    try:
        import streamlit
        import plotly
        print("✅ Streamlit and Plotly are installed")
        return True
    except ImportError:
        print("❌ Missing dependencies. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "streamlit", "plotly", "kaleido"])
        print("✅ Dependencies installed")
        return True

def run_enhanced_monitoring():
    """Run the monitoring system with enhanced utilization tracking"""
    print("\n🚀 ENHANCED MACHINE UTILIZATION DEMO")
    print("=" * 60)
    
    print("📹 Starting employee monitoring with enhanced utilization tracking...")
    print("🏭 This will track machine usage from video start to end")
    print("📊 Generating comprehensive utilization metrics...")
    
    try:
        # Run the monitoring system
        result = subprocess.run([
            sys.executable, "run_activity_monitoring.py"
        ], capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print("✅ Monitoring completed successfully!")
            return True
        else:
            print(f"❌ Monitoring failed: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("⏰ Monitoring timed out after 5 minutes")
        return False
    except Exception as e:
        print(f"❌ Error running monitoring: {str(e)}")
        return False

def analyze_utilization_data():
    """Analyze the generated utilization data"""
    print("\n📊 ANALYZING UTILIZATION DATA...")
    
    # Check for utilization files
    activity_logs_dir = Path("output/activity_logs")
    
    if not activity_logs_dir.exists():
        print("❌ No activity logs directory found")
        return False
    
    # Find latest utilization file
    utilization_files = list(activity_logs_dir.glob("machine_utilization_*.csv"))
    activity_files = list(activity_logs_dir.glob("activity_logs_*.json"))
    
    if not utilization_files:
        print("⚠️  No machine utilization files found")
        print("   The system may be using basic activity logging instead of enhanced")
        return False
    
    # Load and analyze data
    latest_util_file = max(utilization_files, key=lambda x: x.stat().st_mtime)
    utilization_df = pd.read_csv(latest_util_file)
    
    print(f"📄 Loaded utilization data: {latest_util_file.name}")
    print("\n🏭 MACHINE UTILIZATION SUMMARY:")
    print("-" * 50)
    
    for _, row in utilization_df.iterrows():
        machine_id = row['Machine_ID']
        total_time = row['Total_Video_Duration_Minutes']
        usage_time = row['Usage_Time_Minutes']
        idle_time = row['Idle_Time_Minutes']
        utilization = row['Utilization_Percentage']
        sessions = row['Usage_Session_Count']
        
        print(f"📍 {machine_id}:")
        print(f"   🎬 Total video time: {total_time:.1f} minutes")
        print(f"   ⚙️  Usage time: {usage_time:.1f} minutes")
        print(f"   😴 Idle time: {idle_time:.1f} minutes")
        print(f"   📊 Utilization: {utilization:.1f}%")
        print(f"   🔄 Usage sessions: {sessions}")
        print()
    
    # Overall statistics
    total_video_time = utilization_df['Total_Video_Duration_Minutes'].sum()
    total_usage_time = utilization_df['Usage_Time_Minutes'].sum()
    avg_utilization = utilization_df['Utilization_Percentage'].mean()
    
    print("🎯 OVERALL STATISTICS:")
    print(f"   📹 Total video time: {total_video_time:.1f} minutes")
    print(f"   🏭 Total machine usage: {total_usage_time:.1f} minutes")
    print(f"   📈 Average utilization: {avg_utilization:.1f}%")
    
    # Load JSON data for additional insights
    if activity_files:
        latest_json_file = max(activity_files, key=lambda x: x.stat().st_mtime)
        with open(latest_json_file, 'r') as f:
            json_data = json.load(f)
        
        if 'machine_utilization' in json_data:
            print("\n🔍 DETAILED UTILIZATION ANALYSIS:")
            for machine_id, machine_data in json_data['machine_utilization'].items():
                usage_periods = machine_data.get('usage_periods', [])
                print(f"   📍 {machine_id}: {len(usage_periods)} usage periods")
                
                if usage_periods:
                    for i, period in enumerate(usage_periods[:3]):  # Show first 3 periods
                        start_time = period['start_time'].split('T')[1][:8]
                        end_time = period['end_time'].split('T')[1][:8] if period['end_time'] else 'Active'
                        person_id = period['person_id']
                        print(f"      {i+1}. Person {person_id}: {start_time} → {end_time}")
                    
                    if len(usage_periods) > 3:
                        print(f"      ... and {len(usage_periods) - 3} more periods")
    
    return True

def launch_enhanced_dashboard():
    """Launch the Streamlit dashboard with enhanced metrics"""
    print("\n🚀 LAUNCHING ENHANCED DASHBOARD...")
    print("📊 Dashboard will show:")
    print("   ✅ Machine utilization percentages")
    print("   ✅ Usage time vs idle time analysis")
    print("   ✅ Video duration vs actual usage")
    print("   ✅ Enhanced utilization insights")
    print("\n🌐 Opening dashboard at http://localhost:8501")
    print("💡 Press Ctrl+C to stop the dashboard")
    
    try:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        dashboard_path = os.path.join(project_root, "src", "ui", "dashboard.py")
        subprocess.run([sys.executable, "-m", "streamlit", "run", dashboard_path])
    except KeyboardInterrupt:
        print("\n🛑 Dashboard stopped by user")
    except Exception as e:
        print(f"❌ Error launching dashboard: {str(e)}")

def show_comparison():
    """Show comparison between old and new metrics"""
    print("\n📊 ENHANCED UTILIZATION vs BASIC TRACKING")
    print("=" * 60)
    
    print("🔴 OLD METHOD (Basic Session Tracking):")
    print("   • Only counted time when person was IN machine zone")
    print("   • No visibility into idle periods")
    print("   • No utilization percentage")
    print("   • No video duration context")
    print("   Example: Machine_1 used for 2.3 minutes")
    print()
    
    print("🟢 NEW METHOD (Enhanced Utilization Tracking):")
    print("   • Tracks from video start to video end")
    print("   • Shows total available time vs actual usage")
    print("   • Calculates utilization percentage")
    print("   • Identifies idle periods for optimization")
    print("   Example: Machine_1 - 15.2% utilization (2.3 min used / 15 min total)")
    print()
    
    print("🎯 BUSINESS VALUE:")
    print("   📈 Identify underutilized machines")
    print("   ⚡ Optimize production schedules")
    print("   💰 Calculate ROI on equipment")
    print("   🎯 Set utilization targets")
    print("   📊 Compare machine efficiency")

def main():
    """Main demo function"""
    print("🏭 ENHANCED MACHINE UTILIZATION TRACKING DEMO")
    print("=" * 60)
    print("This demo showcases the new enhanced activity logging system")
    print("that provides comprehensive machine utilization analysis.\n")
    
    # Check dependencies
    if not check_dependencies():
        return
    
    # Show comparison
    show_comparison()
    
    print("\n" + "=" * 60)
    print("DEMO OPTIONS:")
    print("1. Run monitoring system with enhanced tracking")
    print("2. Analyze existing utilization data")
    print("3. Launch enhanced dashboard")
    print("4. Complete demo (all steps)")
    print("5. Exit")
    print("=" * 60)
    
    while True:
        try:
            choice = input("\nSelect option (1-5): ").strip()
            
            if choice == "1":
                if run_enhanced_monitoring():
                    print("✅ Enhanced monitoring completed!")
                    print("📄 Files generated:")
                    print("   • output/activity_logs/activity_logs_YYYYMMDD_HHMMSS.csv")
                    print("   • output/activity_logs/activity_logs_YYYYMMDD_HHMMSS.json")
                    print("   • output/activity_logs/machine_utilization_YYYYMMDD_HHMMSS.csv")
                break
                
            elif choice == "2":
                if analyze_utilization_data():
                    print("✅ Utilization analysis completed!")
                else:
                    print("⚠️  Run the monitoring system first to generate data")
                
            elif choice == "3":
                launch_enhanced_dashboard()
                break
                
            elif choice == "4":
                print("\n🚀 RUNNING COMPLETE DEMO...")
                
                # Step 1: Run monitoring
                print("\n📹 Step 1: Enhanced Monitoring")
                if not run_enhanced_monitoring():
                    print("❌ Monitoring failed, skipping to analysis")
                
                # Step 2: Analyze data
                print("\n📊 Step 2: Data Analysis")
                time.sleep(2)  # Brief pause
                analyze_utilization_data()
                
                # Step 3: Launch dashboard
                print("\n🌐 Step 3: Dashboard")
                time.sleep(2)  # Brief pause
                launch_enhanced_dashboard()
                break
                
            elif choice == "5":
                print("👋 Goodbye!")
                break
                
            else:
                print("❌ Invalid choice. Please select 1-5.")
                
        except KeyboardInterrupt:
            print("\n👋 Demo interrupted by user. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    main() 