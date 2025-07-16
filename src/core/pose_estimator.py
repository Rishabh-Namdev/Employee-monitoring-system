"""
Pose Estimation Module for AI-Powered Employee Monitoring System
Uses YOLO-Pose to detect human keypoints for activity analysis.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
from ultralytics import YOLO
import math


class PoseKeypoints:
    """Constants for COCO pose keypoint indices."""
    
    # COCO 17-point keypoint format
    NOSE = 0
    LEFT_EYE = 1
    RIGHT_EYE = 2
    LEFT_EAR = 3
    RIGHT_EAR = 4
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16
    
    # Keypoint names for display
    KEYPOINT_NAMES = [
        "nose", "left_eye", "right_eye", "left_ear", "right_ear",
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle"
    ]
    
    # Skeleton connections for drawing
    SKELETON = [
        (LEFT_SHOULDER, RIGHT_SHOULDER),    # shoulders
        (LEFT_SHOULDER, LEFT_ELBOW),        # left arm
        (LEFT_ELBOW, LEFT_WRIST),
        (RIGHT_SHOULDER, RIGHT_ELBOW),      # right arm
        (RIGHT_ELBOW, RIGHT_WRIST),
        (LEFT_SHOULDER, LEFT_HIP),          # torso left
        (RIGHT_SHOULDER, RIGHT_HIP),        # torso right
        (LEFT_HIP, RIGHT_HIP),              # hips
        (LEFT_HIP, LEFT_KNEE),              # left leg
        (LEFT_KNEE, LEFT_ANKLE),
        (RIGHT_HIP, RIGHT_KNEE),            # right leg
        (RIGHT_KNEE, RIGHT_ANKLE),
    ]


class PersonPose:
    """Represents pose data for a single person."""
    
    def __init__(self, keypoints: np.ndarray, confidence: float, bbox: Tuple[int, int, int, int]):
        """
        Initialize person pose data.
        
        Args:
            keypoints: Array of shape (17, 3) with [x, y, confidence] for each keypoint
            confidence: Overall pose detection confidence
            bbox: Bounding box (x, y, width, height)
        """
        self.keypoints = keypoints
        self.confidence = confidence
        self.bbox = bbox
        
        # Extract individual keypoints for easy access
        self.nose = self._get_keypoint(PoseKeypoints.NOSE)
        self.left_shoulder = self._get_keypoint(PoseKeypoints.LEFT_SHOULDER)
        self.right_shoulder = self._get_keypoint(PoseKeypoints.RIGHT_SHOULDER)
        self.left_elbow = self._get_keypoint(PoseKeypoints.LEFT_ELBOW)
        self.right_elbow = self._get_keypoint(PoseKeypoints.RIGHT_ELBOW)
        self.left_wrist = self._get_keypoint(PoseKeypoints.LEFT_WRIST)
        self.right_wrist = self._get_keypoint(PoseKeypoints.RIGHT_WRIST)
        self.left_hip = self._get_keypoint(PoseKeypoints.LEFT_HIP)
        self.right_hip = self._get_keypoint(PoseKeypoints.RIGHT_HIP)
        self.left_knee = self._get_keypoint(PoseKeypoints.LEFT_KNEE)
        self.right_knee = self._get_keypoint(PoseKeypoints.RIGHT_KNEE)
        self.left_ankle = self._get_keypoint(PoseKeypoints.LEFT_ANKLE)
        self.right_ankle = self._get_keypoint(PoseKeypoints.RIGHT_ANKLE)
        
        # Calculate derived measurements
        self.shoulder_center = self._calculate_midpoint(self.left_shoulder, self.right_shoulder)
        self.hip_center = self._calculate_midpoint(self.left_hip, self.right_hip)
        self.body_height = self._calculate_body_height()
        self.body_angle = self._calculate_body_angle()
    
    def _get_keypoint(self, index: int) -> Optional[Tuple[float, float, float]]:
        """Get keypoint coordinates and confidence."""
        if index < len(self.keypoints):
            x, y, conf = self.keypoints[index]
            return (float(x), float(y), float(conf)) if conf > 0.3 else None
        return None
    
    def _calculate_midpoint(self, point1: Optional[Tuple[float, float, float]], 
                          point2: Optional[Tuple[float, float, float]]) -> Optional[Tuple[float, float]]:
        """Calculate midpoint between two keypoints."""
        if point1 and point2:
            return ((point1[0] + point2[0]) / 2, (point1[1] + point2[1]) / 2)
        return None
    
    def _calculate_body_height(self) -> Optional[float]:
        """Calculate approximate body height from shoulders to feet."""
        if self.shoulder_center and (self.left_ankle or self.right_ankle):
            ankle = self.left_ankle if self.left_ankle else self.right_ankle
            if ankle:
                return abs(ankle[1] - self.shoulder_center[1])
        return None
    
    def _calculate_body_angle(self) -> Optional[float]:
        """Calculate body angle from vertical (0 = upright, 90 = horizontal)."""
        if self.shoulder_center and self.hip_center:
            dx = self.hip_center[0] - self.shoulder_center[0]
            dy = self.hip_center[1] - self.shoulder_center[1]
            angle = abs(math.degrees(math.atan2(dx, dy)))
            return angle
        return None
    
    def get_limb_angle(self, joint1: Optional[Tuple[float, float, float]], 
                      joint2: Optional[Tuple[float, float, float]], 
                      joint3: Optional[Tuple[float, float, float]]) -> Optional[float]:
        """Calculate angle between three joints (e.g., shoulder-elbow-wrist)."""
        if not (joint1 and joint2 and joint3):
            return None
        
        # Calculate vectors
        v1 = (joint1[0] - joint2[0], joint1[1] - joint2[1])
        v2 = (joint3[0] - joint2[0], joint3[1] - joint2[1])
        
        # Calculate angle
        dot_product = v1[0] * v2[0] + v1[1] * v2[1]
        mag1 = math.sqrt(v1[0]**2 + v1[1]**2)
        mag2 = math.sqrt(v2[0]**2 + v2[1]**2)
        
        if mag1 == 0 or mag2 == 0:
            return None
        
        cos_angle = dot_product / (mag1 * mag2)
        cos_angle = max(-1, min(1, cos_angle))  # Clamp to [-1, 1]
        angle = math.degrees(math.acos(cos_angle))
        
        return angle
    
    def get_arm_angles(self) -> Dict[str, Optional[float]]:
        """Get arm angles for both arms."""
        return {
            'left_arm': self.get_limb_angle(self.left_shoulder, self.left_elbow, self.left_wrist),
            'right_arm': self.get_limb_angle(self.right_shoulder, self.right_elbow, self.right_wrist)
        }
    
    def get_leg_angles(self) -> Dict[str, Optional[float]]:
        """Get leg angles for both legs."""
        return {
            'left_leg': self.get_limb_angle(self.left_hip, self.left_knee, self.left_ankle),
            'right_leg': self.get_limb_angle(self.right_hip, self.right_knee, self.right_ankle)
        }
    
    def is_keypoint_visible(self, keypoint: Optional[Tuple[float, float, float]], 
                           min_confidence: float = 0.5) -> bool:
        """Check if a keypoint is visible with sufficient confidence."""
        return keypoint is not None and keypoint[2] >= min_confidence
    
    def get_visible_keypoints_count(self, min_confidence: float = 0.5) -> int:
        """Count visible keypoints above confidence threshold."""
        count = 0
        for i in range(len(self.keypoints)):
            if self.keypoints[i][2] >= min_confidence:
                count += 1
        return count
    
    def to_dict(self) -> Dict:
        """Convert pose to dictionary for logging."""
        return {
            'bbox': self.bbox,
            'confidence': self.confidence,
            'keypoints': self.keypoints.tolist(),
            'body_height': self.body_height,
            'body_angle': self.body_angle,
            'visible_keypoints': self.get_visible_keypoints_count(),
            'arm_angles': self.get_arm_angles(),
            'leg_angles': self.get_leg_angles()
        }


class PoseEstimator:
    """YOLO-Pose based pose estimation for human activity analysis."""
    
    def __init__(self, model_name: str = 'yolov8n-pose.pt', confidence_threshold: float = 0.5):
        """
        Initialize pose estimator.
        
        Args:
            model_name: YOLO pose model variant
            confidence_threshold: Minimum confidence for pose detection
        """
        self.model = YOLO(model_name)
        self.confidence_threshold = confidence_threshold
        
        print(f"✅ Loaded YOLO-Pose model: {model_name}")
        print(f"🎯 Pose confidence threshold: {confidence_threshold}")
    
    def estimate_poses(self, frame: np.ndarray) -> List[PersonPose]:
        """
        Estimate poses for all people in the frame.
        
        Args:
            frame: Input image frame
            
        Returns:
            List of PersonPose objects
        """
        # Run YOLO-Pose inference
        results = self.model(frame, verbose=False)
        
        poses = []
        
        for result in results:
            # Check if pose keypoints are available
            if result.keypoints is None:
                continue
            
            boxes = result.boxes
            keypoints = result.keypoints
            
            if boxes is not None and keypoints is not None:
                for i in range(len(boxes)):
                    # Get bounding box
                    box = boxes[i]
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
                    pose_confidence = float(box.conf[0])
                    
                    # Check confidence threshold
                    if pose_confidence < self.confidence_threshold:
                        continue
                    
                    # Get keypoints (shape: [17, 3] for x, y, confidence)
                    kpts = keypoints.xy[i].cpu().numpy()  # x, y coordinates
                    kpts_conf = keypoints.conf[i].cpu().numpy()  # confidence scores
                    
                    # Combine coordinates with confidence
                    pose_keypoints = np.zeros((17, 3))
                    pose_keypoints[:, :2] = kpts
                    pose_keypoints[:, 2] = kpts_conf
                    
                    # Create PersonPose object
                    person_pose = PersonPose(pose_keypoints, pose_confidence, bbox)
                    poses.append(person_pose)
        
        return poses
    
    def draw_pose_on_frame(self, frame: np.ndarray, pose: PersonPose, 
                          color: Tuple[int, int, int] = (0, 255, 0),
                          thickness: int = 2, 
                          keypoint_radius: int = 3) -> np.ndarray:
        """
        Draw pose keypoints and skeleton on frame.
        
        Args:
            frame: Input frame
            pose: PersonPose object
            color: Color for drawing (BGR)
            thickness: Line thickness
            keypoint_radius: Radius for keypoint circles
            
        Returns:
            Frame with pose drawn
        """
        frame_copy = frame.copy()
        
        # Draw skeleton connections
        for connection in PoseKeypoints.SKELETON:
            pt1_idx, pt2_idx = connection
            pt1 = pose._get_keypoint(pt1_idx)
            pt2 = pose._get_keypoint(pt2_idx)
            
            if pt1 and pt2 and pt1[2] > 0.5 and pt2[2] > 0.5:
                cv2.line(frame_copy, 
                        (int(pt1[0]), int(pt1[1])), 
                        (int(pt2[0]), int(pt2[1])), 
                        color, thickness)
        
        # Draw keypoints
        for i, (x, y, conf) in enumerate(pose.keypoints):
            if conf > 0.5:  # Only draw visible keypoints
                cv2.circle(frame_copy, (int(x), int(y)), keypoint_radius, color, -1)
                cv2.circle(frame_copy, (int(x), int(y)), keypoint_radius + 1, (255, 255, 255), 1)
        
        return frame_copy
    
    def draw_all_poses(self, frame: np.ndarray, poses: List[PersonPose], 
                      colors: Optional[List[Tuple[int, int, int]]] = None) -> np.ndarray:
        """
        Draw all poses on frame with different colors.
        
        Args:
            frame: Input frame
            poses: List of PersonPose objects
            colors: Optional list of colors for each pose
            
        Returns:
            Frame with all poses drawn
        """
        if not poses:
            return frame
        
        # Default colors
        if colors is None:
            colors = [
                (0, 255, 0),    # Green
                (255, 0, 0),    # Blue  
                (0, 255, 255),  # Yellow
                (255, 0, 255),  # Magenta
                (255, 255, 0),  # Cyan
                (128, 0, 128),  # Purple
                (255, 165, 0),  # Orange
                (0, 128, 255),  # Red-orange
            ]
        
        frame_with_poses = frame.copy()
        
        for i, pose in enumerate(poses):
            color = colors[i % len(colors)]
            frame_with_poses = self.draw_pose_on_frame(frame_with_poses, pose, color)
        
        return frame_with_poses
    
    def get_pose_statistics(self, poses: List[PersonPose]) -> Dict:
        """Get statistics about detected poses."""
        if not poses:
            return {"total_poses": 0}
        
        visible_counts = [pose.get_visible_keypoints_count() for pose in poses]
        confidences = [pose.confidence for pose in poses]
        
        return {
            "total_poses": len(poses),
            "avg_confidence": np.mean(confidences),
            "min_confidence": np.min(confidences),
            "max_confidence": np.max(confidences),
            "avg_visible_keypoints": np.mean(visible_counts),
            "min_visible_keypoints": np.min(visible_counts),
            "max_visible_keypoints": np.max(visible_counts)
        } 