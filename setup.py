#!/usr/bin/env python3
"""
Setup script for AI-Powered Employee Monitoring System
Creates necessary directories and downloads models if needed.
"""

import os
import sys
from pathlib import Path

def create_directories():
    """Create necessary output directories."""
    directories = [
        "output",
        "output/activity_logs",
        "output/detection_logs", 
        "output/videos",
        "models"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {directory}")

def download_models():
    """Download YOLOv8 models if they don't exist."""
    try:
        from ultralytics import YOLO
        
        models = [
            "yolov8n.pt",
            "yolov8n-pose.pt"
        ]
        
        for model in models:
            model_path = Path("models") / model
            if not model_path.exists():
                print(f"📥 Downloading {model}...")
                # The model will be downloaded automatically when first used
                YOLO(model_path)
                print(f"✓ Downloaded: {model}")
            else:
                print(f"✓ Model exists: {model}")
                
    except ImportError:
        print("⚠️  Ultralytics not installed. Install requirements first: pip install -r requirements.txt")
        return False
    
    return True

def main():
    """Main setup function."""
    print("🏭 AI-Powered Employee Monitoring System Setup")
    print("=" * 50)
    
    # Create directories
    print("\n📁 Creating directories...")
    create_directories()
    
    # Download models
    print("\n🤖 Setting up models...")
    download_models()
    
    print("\n✅ Setup complete!")
    print("\nNext steps:")
    print("1. Place your video file in the data/ directory")
    print("2. Configure settings in config/config.py")
    print("3. Run: python scripts/run_complete_system.py")

if __name__ == "__main__":
    main() 