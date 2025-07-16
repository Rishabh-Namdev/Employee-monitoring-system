"""
Complete Activity Monitoring System Demo - Clean Version
"""

import time
from datetime import datetime

def check_system_requirements():
    """Check if all required files are present"""
    required_files = [
        'src/core/person_detector.py',
        'src/utils/zone_manager.py', 
        'src/core/pose_estimator.py',
        'src/monitoring/activity_classifier.py',
        'src/monitoring/activity_logger.py',
        'config/config.py'
    ]
    
    missing_files = []
    for file in required_files:
        try:
            
            with open(file, 'r'):
                pass
        except FileNotFoundError:
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing files: {', '.join(missing_files)}")
        return False
    
    return True

def check_dependencies():
    """Check if all dependencies are available"""
    dependencies = ['cv2', 'ultralytics', 'numpy', 'pandas']
    
    missing_deps = []
    for module in dependencies:
        try:
            __import__(module)
        except ImportError:
            missing_deps.append(module)
    
    if missing_deps:
        print(f"❌ Missing packages: {', '.join(missing_deps)}")
        return False
    
    return True

def run_monitoring_system():
    """Run the complete monitoring system"""
    try:
        import sys
        import os
        # Add project root to Python path
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, project_root)
        from src.core.person_detector import main
        
        print("🎬 Starting monitoring... (Press 'q' to quit)")
        main()
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
    
    return True

def main():
    """Main function to run activity monitoring demo"""
    print("🏭 EMPLOYEE MONITORING SYSTEM")
    print("🎯 Starting activity monitoring...")
    
    # Check system requirements
    if not check_system_requirements():
        return
    
    if not check_dependencies():
        return
    
    print("✅ System ready")
    
    # Ask user if they want to proceed
    try:
        input("\nPress Enter to start monitoring...")
    except KeyboardInterrupt:
        print("👋 Cancelled")
        return
    
    success = run_monitoring_system()
    
    if success:
        print("\n✅ Monitoring completed!")
    else:
        print("\n❌ Monitoring failed!")

if __name__ == "__main__":
    main() 