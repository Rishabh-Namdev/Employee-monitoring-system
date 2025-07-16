"""
AI-Powered Employee Monitoring System - Person Detection Module
Real-time person detection using YOLOv8 for industrial shop floor monitoring.
"""

import cv2
import numpy as np
import pandas as pd
import json
import time
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Union
from ultralytics import YOLO

# Add project root to path for imports
import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.utils.zone_manager import ZoneManager
from src.core.pose_estimator import PoseEstimator
from src.monitoring.activity_classifier import ActivityClassifier, ActivityState
from src.monitoring.activity_logger import ActivityLogger, EnhancedActivityLogger


class PersonDetector:
    """
    YOLOv8-based person detector that filters detections to only include people.
    """
    
    def __init__(self, model_name: str = 'yolov8n.pt', confidence_threshold: float = 0.5):
        """
        Initialize the person detector.
        
        Args:
            model_name: YOLOv8 model variant (yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt)
            confidence_threshold: Minimum confidence for detections
        """
        self.model = YOLO(model_name)
        self.confidence_threshold = confidence_threshold
        self.person_class_id = 0  # COCO class ID for 'person'
        
        print(f"✅ Loaded YOLOv8 model: {model_name}")
        print(f"📊 Confidence threshold: {confidence_threshold}")
    
    def detect_persons(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect persons in a frame and return their bounding boxes.
        
        Args:
            frame: Input image frame
            
        Returns:
            List of detection dictionaries with keys: x, y, width, height, confidence
        """
        # Run YOLOv8 inference
        results = self.model(frame, verbose=False)
        
        detections = []
        
        # Process results
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for i, box in enumerate(boxes):
                    # Filter for person class only
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    
                    if class_id == self.person_class_id and confidence >= self.confidence_threshold:
                        # Get bounding box coordinates (xyxy format)
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        
                        # Convert to x, y, width, height format
                        x = int(x1)
                        y = int(y1)
                        width = int(x2 - x1)
                        height = int(y2 - y1)
                        
                        detection = {
                            'x': x,
                            'y': y,
                            'width': width,
                            'height': height,
                            'confidence': round(confidence, 3),
                            'center_x': x + width // 2,
                            'center_y': y + height // 2
                        }
                        detections.append(detection)
        
        return detections


class DetectionLogger:
    """
    Logs detection data to structured files (CSV and JSON).
    """
    
    def __init__(self, output_dir: str = "detection_logs"):
        """
        Initialize the detection logger.
        
        Args:
            output_dir: Directory to save detection logs
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Generate timestamp for this session
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Initialize data storage
        self.detection_data = []
        
        print(f"📁 Detection logs will be saved to: {self.output_dir}")
    
    def log_frame_detections(self, frame_number: int, timestamp: float, detections: List[Dict]):
        """
        Log detections for a single frame.
        
        Args:
            frame_number: Current frame number
            timestamp: Frame timestamp
            detections: List of detection dictionaries
        """
        for detection in detections:
            log_entry = {
                'session_id': self.session_id,
                'frame_number': frame_number,
                'timestamp': timestamp,
                'datetime': datetime.fromtimestamp(timestamp).isoformat(),
                **detection
            }
            self.detection_data.append(log_entry)
    
    def save_logs(self):
        """Save all logged detection data to CSV and JSON files."""
        if not self.detection_data:
            print("⚠️  No detection data to save")
            return
        
        # Save as CSV
        df = pd.DataFrame(self.detection_data)
        csv_path = self.output_dir / f"detections_{self.session_id}.csv"
        df.to_csv(csv_path, index=False)
        
        # Save as JSON
        json_path = self.output_dir / f"detections_{self.session_id}.json"
        with open(json_path, 'w') as f:
            json.dump(self.detection_data, f, indent=2)
        
        print(f"💾 Saved {len(self.detection_data)} detection records")
        print(f"📄 CSV: {csv_path}")
        print(f"📄 JSON: {json_path}")


class VideoProcessor:
    """
    Handles video input/output and visualization of detections.
    """
    
    def __init__(self, source: Union[int, str] = 0, output_path: Optional[str] = None):
        """
        Initialize the video processor.
        
        Args:
            source: Video source (0 for webcam, or path to video file)
            output_path: Path to save output video (optional)
        """
        self.source = source
        self.output_path = output_path
        self.cap = None
        self.writer = None
        
        # Detection visualization settings
        self.box_color = (0, 255, 0)  # Green bounding boxes
        self.text_color = (255, 255, 255)  # White text
        self.box_thickness = 2
        self.text_thickness = 1
    
    def initialize_capture(self) -> bool:
        """
        Initialize video capture.
        
        Returns:
            True if successful, False otherwise
        """
        self.cap = cv2.VideoCapture(self.source)
        
        if not self.cap.isOpened():
            print(f"❌ Error: Could not open video source: {self.source}")
            return False
        
        # Get video properties
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 30
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"📹 Video source initialized: {self.source}")
        print(f"📏 Resolution: {self.width}x{self.height} @ {self.fps} FPS")
        
        return True
    
    def initialize_writer(self):
        """Initialize video writer for output."""
        if self.output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(
                self.output_path, fourcc, self.fps, (self.width, self.height)
            )
            print(f"🎬 Output video will be saved to: {self.output_path}")
    
    def draw_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Draw bounding boxes and labels on the frame.
        
        Args:
            frame: Input frame
            detections: List of detection dictionaries
            
        Returns:
            Frame with drawn detections
        """
        annotated_frame = frame.copy()
        
        for i, detection in enumerate(detections):
            x, y = detection['x'], detection['y']
            width, height = detection['width'], detection['height']
            confidence = detection['confidence']
            
            # Draw bounding box
            cv2.rectangle(
                annotated_frame,
                (x, y),
                (x + width, y + height),
                self.box_color,
                self.box_thickness
            )
            
            # Prepare label text
            label = f"Person {i+1}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.text_thickness)[0]
            
            # Draw label background
            cv2.rectangle(
                annotated_frame,
                (x, y - label_size[1] - 10),
                (x + label_size[0], y),
                self.box_color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                annotated_frame,
                label,
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                self.text_color,
                self.text_thickness
            )
        
        # Add frame info
        info_text = f"Frame Info: {len(detections)} person(s) detected"
        cv2.putText(
            annotated_frame,
            info_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )
        
        return annotated_frame
    
    def release_resources(self):
        """Release video capture and writer resources."""
        if self.cap:
            self.cap.release()
        if self.writer:
            self.writer.release()
        cv2.destroyAllWindows()


def draw_activity_labels(frame: np.ndarray, detections: List[Dict], activities: List[Tuple], 
                        activity_classifier: Optional[ActivityClassifier]) -> np.ndarray:
    """
    Draw activity labels on detected persons.
    
    Args:
        frame: Input frame
        detections: List of detection dictionaries
        activities: List of (person_id, activity_state, confidence) tuples
        activity_classifier: ActivityClassifier instance for color mapping
        
    Returns:
        Frame with activity labels drawn
    """
    if not activities or not activity_classifier:
        return frame
    
    frame_copy = frame.copy()
    activity_colors = activity_classifier.get_activity_colors()
    
    for i, (person_id, activity_state, confidence) in enumerate(activities):
        if i < len(detections):
            detection = detections[i]
            x, y = detection['x'], detection['y']
            width, height = detection['width'], detection['height']
            
            # Get activity color
            color = activity_colors.get(activity_state, (128, 128, 128))
            
            # Prepare activity label
            activity_text = f"{activity_state.value}"
            if confidence > 0:
                activity_text += f" ({confidence:.1%})"
            
            # Draw colored rectangle for activity
            label_size = cv2.getTextSize(activity_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            label_y = y + height + 25
            
            # Draw background rectangle
            cv2.rectangle(frame_copy, 
                         (x, label_y - label_size[1] - 5), 
                         (x + label_size[0] + 10, label_y + 5), 
                         color, -1)
            
            # Draw activity text
            cv2.putText(frame_copy, activity_text, (x + 5, label_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return frame_copy


def main():
    """
    Main function to run the person detection system.
    """
    print("🚀 Starting AI-Powered Employee Monitoring System - Person Detection")
    print("=" * 60)
    
    # Import configuration
    try:
        from config import config
        print("📋 Loaded configuration from config.py")
    except ImportError:
        print("⚠️  config.py not found, using default settings")
        # Fallback configuration
        class config:
            VIDEO_SOURCE = 0
            MODEL_NAME = 'yolov8n.pt'
            CONFIDENCE_THRESHOLD = 0.5
            SAVE_OUTPUT_VIDEO = True
            OUTPUT_VIDEO_FILENAME = None
            DETECTION_LOGS_DIR = "detection_logs"
            PRINT_DETECTIONS_INTERVAL = 30
            ENABLE_ZONE_DETECTION = False
            ZONES_FILE = "machine_zones.json"
            ZONE_DETECTION_METHOD = "center"
            SHOW_ZONES_ON_VIDEO = False
            LOG_ZONE_ENTRIES = False
            ENABLE_POSE_ESTIMATION = False
            POSE_MODEL_NAME = 'yolov8n-pose.pt'
            POSE_CONFIDENCE_THRESHOLD = 0.5
            ENABLE_ACTIVITY_CLASSIFICATION = False
            SHOW_POSE_ON_VIDEO = False
            SHOW_ACTIVITY_LABELS = False
    
    # Setup output paths
    if config.SAVE_OUTPUT_VIDEO:
        if config.OUTPUT_VIDEO_FILENAME:
            OUTPUT_VIDEO_PATH = config.OUTPUT_VIDEO_FILENAME
        else:
            OUTPUT_VIDEO_PATH = f"output_detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    else:
        OUTPUT_VIDEO_PATH = None
    
    # Print configuration
    print(f"🎬 Video source: {config.VIDEO_SOURCE}")
    print(f"🤖 Model: {config.MODEL_NAME}")
    print(f"🎯 Confidence threshold: {config.CONFIDENCE_THRESHOLD}")
    print(f"💾 Save video: {config.SAVE_OUTPUT_VIDEO}")
    
    # Initialize components
    person_detector = PersonDetector(config.MODEL_NAME, config.CONFIDENCE_THRESHOLD)
    detection_logger = DetectionLogger(config.DETECTION_LOGS_DIR)
    video_processor = VideoProcessor(config.VIDEO_SOURCE, OUTPUT_VIDEO_PATH)
    
    # Initialize zone manager if enabled
    zone_manager = None
    if config.ENABLE_ZONE_DETECTION:
        zone_manager = ZoneManager(config.ZONES_FILE)
        if len(zone_manager) > 0:
            print(f"🗺️  Loaded {len(zone_manager)} zones for monitoring")
            for zone_name in zone_manager.zones.keys():
                print(f"   📍 {zone_name}")
        else:
            print("⚠️  Zone detection enabled but no zones found")
            print(f"   💡 Create zones using: python zone_mapper.py")
    else:
        print("📍 Zone detection disabled")
    
    # Initialize pose estimator and activity classifier if enabled
    pose_estimator = None
    activity_classifier = None
    if config.ENABLE_POSE_ESTIMATION:
        pose_estimator = PoseEstimator(config.POSE_MODEL_NAME, config.POSE_CONFIDENCE_THRESHOLD)
        
        if config.ENABLE_ACTIVITY_CLASSIFICATION:
            activity_classifier = ActivityClassifier()
        else:
            print("🚶 Pose estimation enabled, activity classification disabled")
    else:
        print("🚫 Pose estimation disabled")
    
    # Initialize activity logger if enabled and requirements are met
    activity_logger = None
    if hasattr(config, 'ENABLE_ACTIVITY_LOGGING') and config.ENABLE_ACTIVITY_LOGGING:
        if zone_manager and activity_classifier and config.ENABLE_ZONE_DETECTION and config.ENABLE_ACTIVITY_CLASSIFICATION:
            log_dir = getattr(config, 'ACTIVITY_LOGS_DIR', 'activity_logs')
            # Use enhanced activity logger with utilization tracking
            available_zones = list(zone_manager.zones.keys()) if zone_manager else []
            activity_logger = EnhancedActivityLogger(log_dir, available_zones)
        else:
            print("⚠️  Activity logging requires both zone detection and activity classification")
            print("   Enable ENABLE_ZONE_DETECTION and ENABLE_ACTIVITY_CLASSIFICATION in config.py")
    else:
        print("📝 Activity logging disabled")
    
    # Initialize video capture
    if not video_processor.initialize_capture():
        return
    
    video_processor.initialize_writer()
    
    # Main processing loop
    frame_number = 0
    start_time = time.time()
    
    # Initialize video session for enhanced activity logger
    if hasattr(activity_logger, 'initialize_video_session') and zone_manager:
        available_zones = list(zone_manager.zones.keys())
        video_start_datetime = datetime.fromtimestamp(start_time)
        activity_logger.initialize_video_session(video_start_datetime, 0, available_zones)
    
    print("\n🎯 Starting detection loop...")
    print("💡 Press 'q' to quit, 's' to save current logs")
    
    try:
        while True:
            # Read frame
            ret, frame = video_processor.cap.read()
            if not ret:
                print("📺 End of video stream or failed to read frame")
                break
            
            current_time = time.time()
            frame_number += 1
            
            # Detect persons in the frame
            detections = person_detector.detect_persons(frame)
            
            # Estimate poses if enabled
            poses = []
            activities = []
            if pose_estimator and detections:
                poses = pose_estimator.estimate_poses(frame)
                
                # Classify activities if enabled
                if activity_classifier and poses:
                    activities = activity_classifier.classify_activities(poses)
            
            # Check zones for each detection
            if zone_manager and detections:
                for i, detection in enumerate(detections):
                    person_bbox = (detection['x'], detection['y'], detection['width'], detection['height'])
                    person_id = i  # Simple person ID based on detection index
                    
                    # Check which zones contain this person
                    containing_zones = zone_manager.check_person_zones(
                        person_bbox, person_id, config.ZONE_DETECTION_METHOD
                    )
                    
                    # Add zone information to detection
                    detection['zones'] = containing_zones
                    detection['zone_count'] = len(containing_zones)
            
            # Add pose and activity information to detections
            if poses and activities:
                for i, detection in enumerate(detections):
                    if i < len(poses) and i < len(activities):
                        person_id, activity_state, confidence = activities[i]
                        pose = poses[i]
                        
                        # Add pose and activity data
                        detection['pose'] = pose.to_dict() if pose else None
                        detection['activity'] = activity_state.value if activity_state else "Unknown"
                        detection['activity_confidence'] = confidence
                        detection['visible_keypoints'] = pose.get_visible_keypoints_count() if pose else 0
            
            # Update activity logger if enabled
            if activity_logger and detections:
                for i, detection in enumerate(detections):
                    person_id = i  # Simple person ID based on detection index
                    zones = detection.get('zones', [])
                    activity = detection.get('activity', 'Unknown')
                    confidence = detection.get('activity_confidence', 0.0) * 100  # Convert to percentage
                    
                    # Update activity logging for this person
                    activity_logger.update_person_zones(
                        person_id=person_id,
                        current_zones=zones,
                        current_activity=activity,
                        confidence=confidence,
                        timestamp=datetime.fromtimestamp(current_time),
                        frame_number=frame_number
                    )
            
            # Log detections (now includes zone information)
            detection_logger.log_frame_detections(frame_number, current_time, detections)
            
            # Draw detections on frame
            annotated_frame = video_processor.draw_detections(frame, detections)
            
            # Draw poses if enabled
            if pose_estimator and poses and config.SHOW_POSE_ON_VIDEO:
                annotated_frame = pose_estimator.draw_all_poses(annotated_frame, poses)
            
            # Draw activity labels if enabled
            if activities and config.SHOW_ACTIVITY_LABELS:
                annotated_frame = draw_activity_labels(annotated_frame, detections, activities, activity_classifier)
            
            # Draw zones if enabled
            if zone_manager and config.SHOW_ZONES_ON_VIDEO:
                annotated_frame = zone_manager.draw_all_zones(annotated_frame)
            
            # Save frame to output video
            if video_processor.writer:
                video_processor.writer.write(annotated_frame)
            
            # Display frame
            cv2.imshow('Person Detection - Employee Monitoring', annotated_frame)
            
            # Print detection summary every N frames
            if frame_number % config.PRINT_DETECTIONS_INTERVAL == 0:
                elapsed_time = current_time - start_time
                fps_current = frame_number / elapsed_time if elapsed_time > 0 else 0
                print(f"📊 Frame {frame_number}: {len(detections)} person(s) | FPS: {fps_current:.1f}")
                
                # Print detailed detection data for this frame
                if detections:
                    print("   Detections:")
                    for i, det in enumerate(detections):
                        zone_info = ""
                        if 'zones' in det and det['zones']:
                            zone_info = f", zones={det['zones']}"
                        
                        activity_info = ""
                        if 'activity' in det:
                            activity_info = f", activity={det['activity']}"
                            if 'activity_confidence' in det and det['activity_confidence'] > 0:
                                activity_info += f"({det['activity_confidence']:.1%})"
                        
                        print(f"     Person {i+1}: x={det['x']}, y={det['y']}, "
                              f"w={det['width']}, h={det['height']}, conf={det['confidence']}{zone_info}{activity_info}")
                
                # Print activity summary if enabled
                if activities and activity_classifier:
                    zone_info_list = []
                    for detection in detections:
                        zones = detection.get('zones', [])
                        zone_info_list.append(zones)
                    
                    activity_classifier.print_activity_summary(activities, zone_info_list)
            
            # Real-time activity log saving
            if (activity_logger and hasattr(config, 'SAVE_ACTIVITY_REAL_TIME') and 
                config.SAVE_ACTIVITY_REAL_TIME and hasattr(config, 'ACTIVITY_SAVE_INTERVAL')):
                if frame_number % config.ACTIVITY_SAVE_INTERVAL == 0:
                    activity_logger.save_logs()
                    print(f"💾 Auto-saved activity logs at frame {frame_number}")
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n🛑 Quit requested by user")
                break
            elif key == ord('s'):
                print("\n💾 Saving current logs...")
                detection_logger.save_logs()
                if activity_logger:
                    activity_logger.save_logs()
                    print("💾 Activity logs saved")
    
    except KeyboardInterrupt:
        print("\n⚡ Interrupted by user")
    
    except Exception as e:
        print(f"\n❌ Error during processing: {str(e)}")
    
    finally:
        # Clean up and save final results
        print("\n🧹 Cleaning up...")
        video_processor.release_resources()
        
        # Close all active activity sessions and save logs
        if activity_logger:
            final_timestamp = datetime.fromtimestamp(time.time())
            
            # Close video session for enhanced activity logger
            if hasattr(activity_logger, 'close_video_session'):
                activity_logger.close_video_session(final_timestamp, frame_number)
            else:
                activity_logger.force_exit_all_sessions(final_timestamp, frame_number)
            
            # Save logs (enhanced logger returns 3 files, regular returns 2)
            log_files = activity_logger.save_logs()
            if len(log_files) == 3:
                csv_file, json_file, utilization_csv = log_files
                print(f"💾 Activity logs saved: {csv_file}")
                print(f"💾 Activity logs saved: {json_file}")
                print(f"💾 Utilization data saved: {utilization_csv}")
            else:
                csv_file, json_file = log_files
                print(f"💾 Activity logs saved: {csv_file}")
                print(f"💾 Activity logs saved: {json_file}")
        
        # Save final detection logs
        detection_logger.save_logs()
        
        # Print final statistics
        total_time = time.time() - start_time
        avg_fps = frame_number / total_time if total_time > 0 else 0
        
        print(f"\n📈 Final Statistics:")
        print(f"   Total frames processed: {frame_number}")
        print(f"   Total processing time: {total_time:.2f} seconds")
        print(f"   Average FPS: {avg_fps:.2f}")
        print(f"   Total detections logged: {len(detection_logger.detection_data)}")
        
        if OUTPUT_VIDEO_PATH:
            print(f"   Output video saved: {OUTPUT_VIDEO_PATH}")
        
        # Print zone statistics if zones were used
        if zone_manager:
            zone_stats = zone_manager.get_zone_statistics()
            if zone_stats:
                print(f"\n🗺️  Zone Statistics:")
                for zone_name, stats in zone_stats.items():
                    print(f"   📍 {zone_name}:")
                    print(f"      Total entries: {stats['total_entries']}")
                    print(f"      Current occupants: {stats['current_occupants']}")
                    if stats['last_activity']:
                        print(f"      Last activity: {stats['last_activity'][:19]}")  # Remove microseconds
        
        # Print activity statistics if activity classification was used
        if activity_classifier:
            activity_stats = activity_classifier.get_all_statistics()
            if activity_stats and activity_stats['active_trackers'] > 0:
                print(f"\n🏃 Activity Classification Statistics:")
                print(f"   Total frames processed: {activity_stats['frame_count']}")
                print(f"   Persons tracked: {activity_stats['active_trackers']}")
                
                for person_id, tracker_stats in activity_stats['trackers'].items():
                    print(f"   📊 Person {person_id}:")
                    print(f"      Current activity: {tracker_stats['current_activity']}")
                    print(f"      Activity confidence: {tracker_stats['activity_confidence']:.1%}")
                    
                    # Show activity distribution
                    print(f"      Activity distribution:")
                    for activity, percentage in tracker_stats['activity_distribution'].items():
                        if percentage > 0:
                            print(f"        {activity}: {percentage:.1%}")
        
        system_name = "Person detection"
        if zone_manager and len(zone_manager) > 0:
            system_name += " with zone monitoring"
        if activity_classifier:
            system_name += " and activity classification"
        
        print(f"\n✅ {system_name} completed successfully!")


if __name__ == "__main__":
    main() 