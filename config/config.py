"""
Configuration file for AI-Powered Employee Monitoring System
Modify these settings to customize the person detection system.
"""

# =============================================================================
# VIDEO INPUT SETTINGS
# =============================================================================

# Video source configuration
# Options:
#   - 0: Default webcam
#   - 1, 2, 3...: Other connected cameras
#   - "path/to/video.mp4": Video file path
#   - "rtsp://ip:port/stream": IP camera RTSP stream
VIDEO_SOURCE = "data/sample.mp4"

# =============================================================================
# MODEL SETTINGS
# =============================================================================

# YOLOv8 model variant
# Options (speed vs accuracy trade-off):
#   - 'yolov8n.pt': Fastest, good accuracy
#   - 'yolov8s.pt': Balanced speed and accuracy
#   - 'yolov8m.pt': Better accuracy, slower
#   - 'yolov8l.pt': High accuracy, much slower
#   - 'yolov8x.pt': Best accuracy, slowest
MODEL_NAME = 'models/yolov8n.pt'

# Detection confidence threshold (0.0 - 1.0)
# Lower values = more detections (including false positives)
# Higher values = fewer detections (more conservative)
CONFIDENCE_THRESHOLD = 0.5

# =============================================================================
# POSE ESTIMATION SETTINGS
# =============================================================================

# Pose estimation and activity classification
ENABLE_POSE_ESTIMATION = True     # Enable pose estimation and activity classification
POSE_MODEL_NAME = 'models/yolov8n-pose.pt'  # YOLO-Pose model variant
POSE_CONFIDENCE_THRESHOLD = 0.5   # Minimum confidence for pose detection

# Activity classification settings
ENABLE_ACTIVITY_CLASSIFICATION = True  # Enable activity classification
ACTIVITY_HISTORY_LENGTH = 10      # Frames to keep in movement history
MOVEMENT_THRESHOLD_WORKING = 50   # Pixel movement threshold for "working" state
MOVEMENT_THRESHOLD_BODY = 15      # Body movement threshold

# Activity visualization
SHOW_POSE_ON_VIDEO = True         # Draw pose keypoints on output video
SHOW_ACTIVITY_LABELS = True       # Show activity labels on bounding boxes
ACTIVITY_LABEL_COLORS = True      # Use different colors for different activities

# Activity logging settings
ENABLE_ACTIVITY_LOGGING = True    # Enable comprehensive activity logging with zone sessions
ACTIVITY_LOGS_DIR = "activity_logs"  # Directory to save activity logs
SAVE_ACTIVITY_REAL_TIME = True   # Save activity logs periodically during processing
ACTIVITY_SAVE_INTERVAL = 300     # Save activity logs every N frames (real-time backup)

# =============================================================================
# OUTPUT SETTINGS
# =============================================================================

# Enable/disable output video recording
SAVE_OUTPUT_VIDEO = True

# Output video filename (None for auto-generated timestamp)
# If None, will generate: "output_detection_YYYYMMDD_HHMMSS.mp4"
OUTPUT_VIDEO_FILENAME = None

# Detection logs directory
DETECTION_LOGS_DIR = "output/detection_logs"

# =============================================================================
# VISUALIZATION SETTINGS
# =============================================================================

# Bounding box visualization
BOX_COLOR = (0, 255, 0)        # Green (BGR format)
BOX_THICKNESS = 2
TEXT_COLOR = (255, 255, 255)   # White
TEXT_THICKNESS = 1

# Display settings
SHOW_CONFIDENCE = True         # Show confidence scores on labels
SHOW_FRAME_INFO = True         # Show detection count on frame
PRINT_DETECTIONS_INTERVAL = 30 # Print detailed detections every N frames

# =============================================================================
# PERFORMANCE SETTINGS
# =============================================================================

# Frame processing settings
MAX_FPS = None                 # None for unlimited, or set max FPS (e.g., 30)
FRAME_SKIP = 0                 # Skip N frames between processing (0 = process all)

# =============================================================================
# ZONE DETECTION SETTINGS
# =============================================================================

# Zone detection and monitoring
ENABLE_ZONE_DETECTION = True   # Enable zone-based monitoring
ZONES_FILE = "config/machine_zones.json"  # Path to zones definition file
ZONE_DETECTION_METHOD = "center"   # "center", "any_corner", or "overlap"

# Zone visualization
SHOW_ZONES_ON_VIDEO = True     # Draw zones on output video
ZONE_FILL_ALPHA = 0.1          # Zone fill transparency (0.0-1.0)
ZONE_LINE_THICKNESS = 2        # Zone boundary line thickness

# Zone logging
LOG_ZONE_ENTRIES = True        # Log when people enter/exit zones
LOG_ZONE_STATISTICS = True     # Log zone occupancy statistics

# =============================================================================
# ALERT SETTINGS
# =============================================================================

# Alert settings (for future development)
ENABLE_ALERTS = False          # Not implemented yet
MIN_PERSON_SIZE = 50           # Minimum bounding box area for valid detection
MAX_PERSON_SIZE = 50000        # Maximum bounding box area for valid detection

# Zone-based alerts (for future development)
ALERT_ON_ZONE_ENTRY = False    # Alert when person enters specific zones
ALERT_ON_MULTIPLE_OCCUPANTS = False  # Alert when multiple people in same zone
MAX_ZONE_OCCUPANCY = {
    # Example: "Machine_1": 1, "Assembly_Line": 3
}

# =============================================================================
# LOGGING SETTINGS
# =============================================================================

# Data logging options
SAVE_CSV_LOGS = True
SAVE_JSON_LOGS = True
LOG_FRAME_IMAGES = False       # Save individual frame images (not implemented)

# Console output verbosity
VERBOSE_OUTPUT = True          # Print detailed statistics
QUIET_MODE = False             # Suppress most console output

# =============================================================================
# EXAMPLE CONFIGURATIONS
# =============================================================================

def get_webcam_config():
    """Configuration optimized for webcam input."""
    return {
        'VIDEO_SOURCE': 0,
        'MODEL_NAME': 'models/yolov8n.pt',
        'CONFIDENCE_THRESHOLD': 0.5,
        'SAVE_OUTPUT_VIDEO': True,
    }

def get_high_accuracy_config():
    """Configuration optimized for high accuracy (slower processing)."""
    return {
        'VIDEO_SOURCE': 0,
        'MODEL_NAME': 'models/yolov8m.pt',
        'CONFIDENCE_THRESHOLD': 0.7,
        'SAVE_OUTPUT_VIDEO': True,
    }

def get_fast_processing_config():
    """Configuration optimized for fast processing (lower accuracy)."""
    return {
        'VIDEO_SOURCE': 0,
        'MODEL_NAME': 'models/yolov8n.pt',
        'CONFIDENCE_THRESHOLD': 0.3,
        'SAVE_OUTPUT_VIDEO': False,
        'PRINT_DETECTIONS_INTERVAL': 60,
    }

def get_ip_camera_config(camera_url):
    """Configuration for IP camera input."""
    return {
        'VIDEO_SOURCE': camera_url,
        'MODEL_NAME': 'models/yolov8s.pt',
        'CONFIDENCE_THRESHOLD': 0.6,
        'SAVE_OUTPUT_VIDEO': True,
    }

# =============================================================================
# CONFIGURATION VALIDATION
# =============================================================================

def validate_config():
    """Validate configuration settings."""
    errors = []
    
    if not 0.0 <= CONFIDENCE_THRESHOLD <= 1.0:
        errors.append("CONFIDENCE_THRESHOLD must be between 0.0 and 1.0")
    
    if BOX_THICKNESS < 1:
        errors.append("BOX_THICKNESS must be at least 1")
    
    if TEXT_THICKNESS < 1:
        errors.append("TEXT_THICKNESS must be at least 1")
    
    if PRINT_DETECTIONS_INTERVAL < 1:
        errors.append("PRINT_DETECTIONS_INTERVAL must be at least 1")
    
    if errors:
        raise ValueError("Configuration errors:\n" + "\n".join(f"- {error}" for error in errors))
    
    return True

# Validate configuration on import
if __name__ != "__main__":
    validate_config() 