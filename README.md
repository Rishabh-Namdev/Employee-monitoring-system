# 🏭 AI-Powered Employee Monitoring System

Complete industrial monitoring solution with AI-powered person detection, activity classification, machine utilization tracking, and real-time analytics dashboard.

## ✨ Features

- **🎯 Person Detection**: Real-time detection using YOLOv8 neural networks
- **🚶 Pose Estimation**: 17-keypoint human pose analysis for activity recognition
- **📊 Activity Classification**: Automatic classification of Working/Idle/Sitting states
- **🗺️ Zone Monitoring**: Machine area entry/exit tracking with custom zones
- **📈 Utilization Analytics**: Machine efficiency percentages and productivity metrics
- **📋 Comprehensive Logging**: CSV/JSON data export with timestamps
- **🎥 Video Processing**: Annotated output videos with bounding boxes and pose keypoints
- **📊 Interactive Dashboard**: Real-time Streamlit analytics with charts and heatmaps
- **⚡ Clean Interface**: Minimal console output with focused statistics
- **🔧 Flexible Configuration**: Easy customization via config files
- **💾 Data Persistence**: Automatic saving of logs and analytics

## 🚀 Quick Start Guide

### 1. Clone and Setup

```bash
# Clone the repository
git clone https://github.com/your-username/employee-monitoring-system.git
cd employee-monitoring-system

# Install dependencies
pip install -r requirements.txt

# Run setup script to create directories and download models
python setup.py

# Add your video file to the data/ directory
# Copy your .mp4 file to data/your_video.mp4
```

### 2. Run the Complete System

**🎯 MAIN COMMAND - Once setup is complete, run the entire system with:**

```bash
python scripts/run_complete_system.py
```

This single command will:
- ✅ Check all required files and dependencies
- 🎥 Start video analysis with person detection
- 📊 Launch the interactive Streamlit dashboard
- 📋 Begin logging activities and machine utilization
- 🗺️ Apply zone detection and monitoring
- 📈 Generate real-time analytics

### 3. Alternative Execution Options

```bash
# Run only video analysis (no dashboard)
python scripts/run_activity_monitoring.py

# Run enhanced utilization demo
python scripts/demo_enhanced_utilization.py

# Launch only the dashboard (if you have existing data)
streamlit run src/ui/dashboard.py
```

### 4. Manual Setup (Alternative)

If you prefer manual setup:

```bash
# Create necessary directories
mkdir -p output/activity_logs output/detection_logs output/videos models

# Models will be automatically downloaded on first run
```

## 📁 Project Structure

```
employee-monitoring-system/
├── README.md              # This file
├── LICENSE                # MIT License
├── requirements.txt       # Python dependencies
├── setup.py              # Setup script
├── .gitignore            # Git ignore rules
├── src/                  # Source code
│   ├── core/            # Detection & pose estimation
│   │   ├── person_detector.py    # YOLOv8 person detection
│   │   └── pose_estimator.py     # Pose estimation logic
│   ├── monitoring/      # Activity logging & classification
│   │   ├── activity_classifier.py # Activity state classification
│   │   └── activity_logger.py    # Data logging and persistence
│   ├── ui/             # Dashboard & visualization
│   │   ├── dashboard.py          # Main Streamlit dashboard
│   │   └── dashboard_heatmaps.py # Heatmap visualizations
│   └── utils/          # Zone management utilities
│       ├── zone_manager.py      # Zone logic and calculations
│       └── zone_mapper.py       # Interactive zone setup
├── config/             # Configuration files
│   ├── config.py       # Main configuration settings
│   ├── machine_zones.json       # Zone definitions
│   └── requirements.txt         # Original requirements (backup)
├── scripts/            # Main execution scripts
│   ├── run_complete_system.py   # 🎯 MAIN SCRIPT - Run everything
│   ├── run_activity_monitoring.py # Video analysis only
│   └── demo_enhanced_utilization.py # Enhanced demo
├── models/             # YOLO model files (downloaded automatically)
│   ├── yolov8n.pt      # Standard detection model
│   └── yolov8n-pose.pt # Pose estimation model
├── data/               # Input videos (add your own video files here)
│   └── (add your .mp4 files here) # Place video files for processing
├── output/             # Generated files (created at runtime)
│   ├── activity_logs/  # Activity and utilization CSV/JSON files
│   ├── detection_logs/ # Person detection logs
│   └── videos/         # Processed videos with annotations
└── docs/               # Documentation
    └── ENHANCED_UTILIZATION_GUIDE.md # Advanced features guide
```

## ⚙️ Configuration

### Main Configuration File
Edit `config/config.py` to customize the system:

```python
# Video Input Settings
VIDEO_SOURCE = "data/sample.mp4"    # Video file path or camera (0, 1, 2...)
VIDEO_SOURCE = 0                    # Use webcam
VIDEO_SOURCE = "rtsp://ip:port"     # IP camera stream

# Detection Settings  
CONFIDENCE_THRESHOLD = 0.5          # Detection confidence (0.0-1.0)
MODEL_NAME = 'models/yolov8n.pt'    # YOLO model variant

# Feature Toggles
ENABLE_POSE_ESTIMATION = True       # Enable pose analysis
ENABLE_ACTIVITY_CLASSIFICATION = True # Enable activity states
ENABLE_ZONE_DETECTION = True        # Enable zone monitoring
SAVE_OUTPUT_VIDEO = True            # Save annotated videos

# Performance Settings
MAX_FPS = 30                        # Limit processing FPS
FRAME_SKIP = 0                      # Skip frames for faster processing
```

### Zone Configuration
Set up machine zones using the interactive mapper:

```bash
python src/utils/zone_mapper.py
```

## 📊 Output Files and Data

The system automatically generates:

### Activity Logs
- **Location**: `output/activity_logs/`
- **Format**: CSV and JSON
- **Content**: Timestamped activity states, zone entries/exits, session durations
- **Example**: `activity_logs_20250116_143022.csv`

### Machine Utilization Data  
- **Location**: `output/activity_logs/`
- **Format**: CSV
- **Content**: Machine efficiency percentages, occupancy statistics
- **Example**: `machine_utilization_20250116_143022.csv`

### Detection Logs
- **Location**: `output/detection_logs/`
- **Format**: CSV and JSON  
- **Content**: Person detection coordinates, confidence scores, timestamps
- **Example**: `detections_20250116_143022.csv`

### Annotated Videos
- **Location**: `output/videos/`
- **Format**: MP4
- **Content**: Original video with bounding boxes, pose keypoints, zone overlays
- **Example**: `output_detection_20250116_143022.mp4`

## 🗺️ Zone Setup and Management

### Interactive Zone Mapper
```bash
python src/utils/zone_mapper.py
```

**Features:**
- Click to define machine zone boundaries
- Name zones for specific machines/areas
- Visual zone preview and editing
- Automatic saving to `config/machine_zones.json`

### Zone Applications
- **Entry/Exit Tracking**: Monitor when people enter/leave machine areas
- **Machine Utilization**: Calculate time-based efficiency metrics
- **Safety Monitoring**: Track zone occupancy and compliance
- **Activity Analytics**: Per-machine productivity analysis

## 📈 Dashboard Features

### Real-time Analytics
- **📊 Machine Utilization Charts**: Efficiency percentages over time
- **👥 Activity Breakdowns**: Working/Idle/Sitting state distributions  
- **🕒 Timeline Analysis**: Session durations and patterns
- **🎯 Detection Statistics**: Person counts and confidence metrics
- **🗺️ Zone Heatmaps**: Visual occupancy and movement patterns
- **📋 Data Export**: Filtered CSV downloads for further analysis

### Dashboard Access
```bash
# Included in complete system
python scripts/run_complete_system.py

# Or launch separately
streamlit run src/ui/dashboard.py
```

## 🎯 Use Cases and Applications

### Industrial Manufacturing
- Track operator presence at production machines
- Monitor assembly line efficiency and bottlenecks
- Ensure safety compliance in restricted zones
- Analyze shift patterns and machine utilization

### Office and Workplace
- Monitor desk occupancy and space utilization
- Track meeting room usage patterns
- Analyze employee movement and collaboration areas
- Optimize workspace layout and resource allocation

### Security and Safety
- Monitor restricted area access
- Track personnel in hazardous zones
- Analyze emergency evacuation patterns
- Ensure compliance with occupancy limits

## 🔧 System Requirements

### Minimum Requirements
- **Python**: 3.8 or higher
- **CPU**: Multi-core processor (Intel i5 or equivalent)
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 2GB free space (models + logs)
- **OS**: Windows 10/11, macOS 10.14+, Ubuntu 18.04+

### Recommended Setup  
- **GPU**: NVIDIA GPU with CUDA support (optional but faster)
- **RAM**: 8GB+ for multiple video streams
- **Storage**: SSD for faster I/O operations
- **Camera**: HD webcam or IP camera for live monitoring

## 📋 Dependencies and Installation

### Core Dependencies
```
ultralytics>=8.0.196    # YOLOv8 models and inference
opencv-python>=4.8.0    # Computer vision and video processing
numpy>=1.21.0           # Numerical computations
pandas>=1.5.0           # Data manipulation and analysis
torch>=1.13.0           # Deep learning framework
streamlit>=1.28.0       # Web dashboard framework
plotly>=5.15.0          # Interactive charts and graphs
```

### Full Installation
```bash
# All dependencies
pip install -r requirements.txt

# Individual packages
pip install ultralytics opencv-python numpy pandas torch streamlit plotly
```

## 🚀 Advanced Usage and Customization

### Custom Video Processing
```python
from src.core.person_detector import PersonDetector
from src.monitoring.activity_classifier import ActivityClassifier

# Initialize components
detector = PersonDetector('models/yolov8n.pt', confidence_threshold=0.5)
classifier = ActivityClassifier()

# Process custom video
detections = detector.detect_persons(frame)
activities = classifier.classify_activities(detections, pose_data)
```

### Batch Video Processing
```python
# Process multiple videos
video_files = ["video1.mp4", "video2.mp4", "video3.mp4"]
for video in video_files:
    # Update config
    config.VIDEO_SOURCE = f"data/{video}"
    # Run processing
    subprocess.run(["python", "scripts/run_activity_monitoring.py"])
```

### API Integration
```python
# Custom integration with external systems
from src.monitoring.activity_logger import ActivityLogger

logger = ActivityLogger()
data = logger.get_latest_activities()
# Send to external API, database, etc.
```

## 🔍 Troubleshooting

### Common Issues
1. **Model Download Fails**: Check internet connection, run `python setup.py`
2. **Camera Not Found**: Verify camera index (0, 1, 2...) in config
3. **Performance Issues**: Reduce `MAX_FPS` or increase `FRAME_SKIP` in config
4. **Dashboard Not Loading**: Check if Streamlit is installed, try different port

### Performance Optimization
```python
# In config/config.py
MAX_FPS = 15                # Reduce for slower hardware
FRAME_SKIP = 2              # Process every 3rd frame
CONFIDENCE_THRESHOLD = 0.6  # Higher threshold = fewer detections
```

## 📖 Documentation and Support

### Additional Documentation
- **Enhanced Features**: `docs/ENHANCED_UTILIZATION_GUIDE.md`
- **Configuration Reference**: `config/config.py` (inline documentation)
- **API Documentation**: Module docstrings in `src/`

### Getting Help
1. Check configuration settings in `config/config.py`
2. Review log files in `output/` directories
3. Verify all dependencies are installed
4. Test with sample video before using custom data

## 🤝 Contributing

### Development Guidelines
1. Follow existing code structure and naming conventions
2. Add comprehensive docstrings to new functions
3. Include unit tests for new features
4. Update documentation when adding features
5. Maintain clean, minimal console output
6. Test with different video sources and configurations

### Project Standards
- **Code Style**: PEP 8 Python style guide
- **Documentation**: Google-style docstrings
- **Testing**: pytest framework
- **Version Control**: Git with meaningful commit messages

## 🔐 Privacy and Ethics

### Data Handling
- All processing is done locally - no data sent to external servers
- Generated logs contain only metadata (no personal identification)
- Video processing respects privacy boundaries
- Configurable data retention policies

### Ethical Considerations
- Designed for workplace efficiency, not surveillance
- Transparent operation with visible monitoring
- Respect for employee privacy and rights
- Compliance with local privacy regulations

## 📄 License and Legal

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

### Third-party Licenses
- YOLOv8: GPL-3.0 License (Ultralytics)
- OpenCV: Apache 2.0 License
- Streamlit: Apache 2.0 License

## 🏭 Production Deployment

### Production-Ready Features
- **Robust Error Handling**: Graceful failure recovery
- **Efficient Processing**: Optimized for continuous operation
- **Comprehensive Logging**: Detailed operational logs
- **Scalable Architecture**: Supports multiple video streams
- **Clean User Interface**: Professional dashboard and minimal console output
- **Configuration Management**: Easy deployment customization

### Deployment Checklist
- [ ] Install all dependencies
- [ ] Configure video sources
- [ ] Set up machine zones
- [ ] Test with sample data
- [ ] Configure output directories
- [ ] Set appropriate permissions
- [ ] Schedule regular maintenance

**Ready to deploy for real-world employee monitoring applications in industrial, office, and security environments.** 🚀 