"""
AI-Powered Employee Monitoring System - Activity Classification Module
Real-time activity classification using pose estimation for workplace monitoring.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from enum import Enum
from collections import deque
import math

# Add project root to path for imports
import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.core.pose_estimator import PersonPose


class ActivityState(Enum):
    """Enum for different activity states."""
    WORKING = "Working"
    IDLE = "Idle"
    SITTING = "Sitting"
    UNKNOWN = "Unknown"


class PersonTracker:
    """Tracks a person's pose and activity over multiple frames."""
    
    def __init__(self, person_id: int, max_history: int = 10):
        """
        Initialize person tracker.
        
        Args:
            person_id: Unique identifier for the person
            max_history: Maximum number of frames to keep in history
        """
        self.person_id = person_id
        self.max_history = max_history
        
        # Pose history for movement analysis
        self.pose_history: deque = deque(maxlen=max_history)
        self.activity_history: deque = deque(maxlen=max_history)
        
        # Movement tracking
        self.wrist_positions: deque = deque(maxlen=max_history)
        self.shoulder_positions: deque = deque(maxlen=max_history)
        self.hip_positions: deque = deque(maxlen=max_history)
        
        # Activity state
        self.current_activity = ActivityState.UNKNOWN
        self.confidence = 0.0
        self.frames_in_current_state = 0
        
        # Statistics
        self.total_frames = 0
        self.activity_counts = {
            ActivityState.WORKING: 0,
            ActivityState.IDLE: 0,
            ActivityState.SITTING: 0,
            ActivityState.UNKNOWN: 0
        }
    
    def update(self, pose: PersonPose) -> ActivityState:
        """
        Update tracker with new pose and return classified activity.
        
        Args:
            pose: PersonPose object for this frame
            
        Returns:
            Classified activity state
        """
        # Add pose to history
        self.pose_history.append(pose)
        self.total_frames += 1
        
        # Extract key positions for movement tracking
        self._extract_key_positions(pose)
        
        # Classify current activity
        activity = self._classify_activity(pose)
        
        # Update activity tracking
        if activity == self.current_activity:
            self.frames_in_current_state += 1
        else:
            self.current_activity = activity
            self.frames_in_current_state = 1
        
        self.activity_history.append(activity)
        self.activity_counts[activity] += 1
        
        return activity
    
    def _extract_key_positions(self, pose: PersonPose):
        """Extract key body positions for movement analysis."""
        # Wrist positions (for hand movement)
        wrist_pos = []
        if pose.left_wrist:
            wrist_pos.append((pose.left_wrist[0], pose.left_wrist[1]))
        if pose.right_wrist:
            wrist_pos.append((pose.right_wrist[0], pose.right_wrist[1]))
        
        if wrist_pos:
            # Average wrist position
            avg_wrist = (
                np.mean([pos[0] for pos in wrist_pos]),
                np.mean([pos[1] for pos in wrist_pos])
            )
            self.wrist_positions.append(avg_wrist)
        
        # Shoulder center
        if pose.shoulder_center:
            self.shoulder_positions.append(pose.shoulder_center)
        
        # Hip center
        if pose.hip_center:
            self.hip_positions.append(pose.hip_center)
    
    def _classify_activity(self, pose: PersonPose) -> ActivityState:
        """
        Classify activity based on current pose and movement history.
        
        Args:
            pose: Current pose data
            
        Returns:
            Classified activity state
        """
        # Check for sitting posture first
        if self._is_sitting(pose):
            return ActivityState.SITTING
        
        # Check for working (movement-based)
        if self._is_working(pose):
            return ActivityState.WORKING
        
        # Default to idle if upright but not moving
        if self._is_upright(pose):
            return ActivityState.IDLE
        
        return ActivityState.UNKNOWN
    
    def _is_sitting(self, pose: PersonPose) -> bool:
        """
        Determine if person is sitting based on pose analysis.
        
        Args:
            pose: PersonPose object
            
        Returns:
            True if person appears to be sitting
        """
        sitting_indicators = 0
        total_indicators = 0
        
        # Check 1: Body angle (leaning forward/back indicates sitting)
        if pose.body_angle is not None:
            total_indicators += 1
            if pose.body_angle > 15:  # Body not perfectly upright
                sitting_indicators += 1
        
        # Check 2: Hip-knee angle (bent legs)
        leg_angles = pose.get_leg_angles()
        bent_legs = 0
        visible_legs = 0
        
        for leg, angle in leg_angles.items():
            if angle is not None:
                visible_legs += 1
                if angle < 160:  # Leg is bent (normal standing ~180°)
                    bent_legs += 1
        
        if visible_legs > 0:
            total_indicators += 1
            if bent_legs / visible_legs >= 0.5:  # At least half of visible legs are bent
                sitting_indicators += 1
        
        # Check 3: Reduced body height compared to standing
        if pose.body_height is not None and len(self.pose_history) > 1:
            total_indicators += 1
            recent_heights = [p.body_height for p in list(self.pose_history)[-5:] 
                            if p.body_height is not None]
            if recent_heights:
                avg_recent_height = np.mean(recent_heights)
                if pose.body_height < avg_recent_height * 0.85:  # 15% reduction
                    sitting_indicators += 1
        
        # Check 4: Hip position relative to knees
        if (pose.hip_center and pose.left_knee and pose.right_knee):
            total_indicators += 1
            knee_y = min(pose.left_knee[1], pose.right_knee[1])
            if pose.hip_center[1] >= knee_y - 20:  # Hip close to knee level
                sitting_indicators += 1
        
        # Decision: sitting if majority of indicators suggest it
        if total_indicators > 0:
            confidence = sitting_indicators / total_indicators
            return confidence >= 0.6
        
        return False
    
    def _is_working(self, pose: PersonPose) -> bool:
        """
        Determine if person is working based on movement analysis.
        
        Args:
            pose: PersonPose object
            
        Returns:
            True if person appears to be working
        """
        if len(self.pose_history) < 3:
            return False  # Need some history for movement analysis
        
        working_indicators = 0
        total_indicators = 0
        
        # Check 1: Hand/wrist movement
        if len(self.wrist_positions) >= 3:
            total_indicators += 1
            wrist_movement = self._calculate_movement(self.wrist_positions, frames=5)
            if wrist_movement > 20:  # Significant wrist movement
                working_indicators += 1
        
        # Check 2: Arm angles changing (indicating arm movement)
        total_indicators += 1
        if self._has_arm_movement(pose):
            working_indicators += 1
        
        # Check 3: Overall body movement
        if len(self.shoulder_positions) >= 3:
            total_indicators += 1
            body_movement = self._calculate_movement(self.shoulder_positions, frames=5)
            if body_movement > 15:  # Body movement while working
                working_indicators += 1
        
        # Check 4: Frequent pose changes
        total_indicators += 1
        if self._has_frequent_pose_changes():
            working_indicators += 1
        
        # Decision: working if sufficient indicators
        if total_indicators > 0:
            confidence = working_indicators / total_indicators
            return confidence >= 0.5
        
        return False
    
    def _is_upright(self, pose: PersonPose) -> bool:
        """
        Check if person is standing upright.
        
        Args:
            pose: PersonPose object
            
        Returns:
            True if person is upright
        """
        # Check body angle
        if pose.body_angle is not None:
            return pose.body_angle < 15  # Nearly vertical
        
        # Check if hips are below shoulders (standing posture)
        if pose.shoulder_center and pose.hip_center:
            return pose.hip_center[1] > pose.shoulder_center[1]
        
        return True  # Default assumption
    
    def _calculate_movement(self, positions: deque, frames: int = 5) -> float:
        """
        Calculate movement magnitude over recent frames.
        
        Args:
            positions: Deque of (x, y) positions
            frames: Number of recent frames to analyze
            
        Returns:
            Movement magnitude in pixels
        """
        if len(positions) < 2:
            return 0.0
        
        recent_positions = list(positions)[-min(frames, len(positions)):]
        
        if len(recent_positions) < 2:
            return 0.0
        
        total_movement = 0.0
        for i in range(1, len(recent_positions)):
            dx = recent_positions[i][0] - recent_positions[i-1][0]
            dy = recent_positions[i][1] - recent_positions[i-1][1]
            movement = math.sqrt(dx**2 + dy**2)
            total_movement += movement
        
        return total_movement
    
    def _has_arm_movement(self, pose: PersonPose) -> bool:
        """Check if there's significant arm movement."""
        if len(self.pose_history) < 3:
            return False
        
        # Compare arm angles over recent frames
        recent_poses = list(self.pose_history)[-3:]
        
        arm_angle_changes = []
        for pose_data in recent_poses:
            arm_angles = pose_data.get_arm_angles()
            for arm, angle in arm_angles.items():
                if angle is not None:
                    arm_angle_changes.append(angle)
        
        if len(arm_angle_changes) < 2:
            return False
        
        # Check variance in arm angles
        angle_variance = np.var(arm_angle_changes)
        return angle_variance > 100  # Threshold for significant arm movement
    
    def _has_frequent_pose_changes(self) -> bool:
        """Check if pose is changing frequently (indicating activity)."""
        if len(self.activity_history) < 5:
            return False
        
        recent_activities = list(self.activity_history)[-5:]
        unique_activities = len(set(recent_activities))
        
        # If activities are changing frequently, might be working
        return unique_activities >= 2
    
    def get_activity_confidence(self) -> float:
        """Get confidence in current activity classification."""
        if not self.activity_history:
            return 0.0
        
        # Confidence based on consistency
        recent_activities = list(self.activity_history)[-5:]
        if recent_activities:
            current_count = recent_activities.count(self.current_activity)
            return current_count / len(recent_activities)
        
        return 0.0
    
    def get_statistics(self) -> Dict:
        """Get tracker statistics."""
        if self.total_frames == 0:
            return {"error": "No frames processed"}
        
        return {
            "person_id": self.person_id,
            "total_frames": self.total_frames,
            "current_activity": self.current_activity.value,
            "activity_confidence": self.get_activity_confidence(),
            "frames_in_current_state": self.frames_in_current_state,
            "activity_distribution": {
                activity.value: count / self.total_frames 
                for activity, count in self.activity_counts.items()
            }
        }


class ActivityClassifier:
    """Main activity classifier that manages multiple person trackers."""
    
    def __init__(self, tracker_timeout: int = 30):
        """
        Initialize activity classifier.
        
        Args:
            tracker_timeout: Frames to keep tracker without updates
        """
        self.trackers: Dict[int, PersonTracker] = {}
        self.tracker_timeout = tracker_timeout
        self.frame_count = 0
        
        print("🏃 Activity Classifier initialized")
        print("📊 Activity states: Working, Idle, Sitting")
    
    def classify_activities(self, poses: List[PersonPose]) -> List[Tuple[int, ActivityState, float]]:
        """
        Classify activities for all detected poses.
        
        Args:
            poses: List of PersonPose objects
            
        Returns:
            List of tuples: (person_id, activity_state, confidence)
        """
        self.frame_count += 1
        results = []
        
        # Update existing trackers and create new ones
        for i, pose in enumerate(poses):
            person_id = i  # Simple ID based on detection order
            
            # Create tracker if doesn't exist
            if person_id not in self.trackers:
                self.trackers[person_id] = PersonTracker(person_id)
            
            # Update tracker with new pose
            tracker = self.trackers[person_id]
            activity = tracker.update(pose)
            confidence = tracker.get_activity_confidence()
            
            results.append((person_id, activity, confidence))
        
        # Clean up old trackers (if implementing persistent tracking)
        # For now, we reset trackers each frame for simplicity
        
        return results
    
    def get_activity_colors(self) -> Dict[ActivityState, Tuple[int, int, int]]:
        """Get colors for different activity states (BGR format)."""
        return {
            ActivityState.WORKING: (0, 255, 0),      # Green
            ActivityState.IDLE: (0, 255, 255),       # Yellow
            ActivityState.SITTING: (255, 0, 0),      # Blue
            ActivityState.UNKNOWN: (128, 128, 128)   # Gray
        }
    
    def get_all_statistics(self) -> Dict:
        """Get statistics for all tracked persons."""
        return {
            "frame_count": self.frame_count,
            "active_trackers": len(self.trackers),
            "trackers": {
                person_id: tracker.get_statistics() 
                for person_id, tracker in self.trackers.items()
            }
        }
    
    def reset_trackers(self):
        """Reset all person trackers."""
        self.trackers.clear()
        self.frame_count = 0
    
    def print_activity_summary(self, activities: List[Tuple[int, ActivityState, float]], 
                             zones: Optional[List[List[str]]] = None):
        """
        Print activity summary in the requested format.
        
        Args:
            activities: List of (person_id, activity, confidence) tuples
            zones: Optional list of zones for each person
        """
        if not activities:
            return
        
        print(f"\n📊 Frame {self.frame_count} Activity Summary:")
        print("Person ID | Machine Zone | Activity Status")
        print("-" * 45)
        
        for i, (person_id, activity, confidence) in enumerate(activities):
            # Get zone information
            zone_info = "No Zone"
            if zones and i < len(zones) and zones[i]:
                zone_info = ", ".join(zones[i])
            
            # Format activity with confidence
            activity_str = f"{activity.value}"
            if confidence > 0:
                activity_str += f" ({confidence:.1%})"
            
            print(f"Person {person_id:2d} | {zone_info:12s} | {activity_str}")


def create_activity_classifier() -> ActivityClassifier:
    """Factory function to create an activity classifier."""
    return ActivityClassifier() 