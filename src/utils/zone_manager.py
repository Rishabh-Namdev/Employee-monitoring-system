"""
Zone Manager for AI-Powered Employee Monitoring System
Handles machine zone definitions, loading/saving, and point-in-polygon testing.
"""

import json
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from datetime import datetime


class MachineZone:
    """Represents a single machine zone with polygon boundaries."""
    
    def __init__(self, name: str, points: List[Tuple[int, int]], zone_type: str = "polygon"):
        """
        Initialize a machine zone.
        
        Args:
            name: Zone identifier (e.g., "Machine_1", "Conveyor_Belt")
            points: List of (x, y) coordinates defining the zone boundary
            zone_type: Type of zone ("polygon" or "rectangle")
        """
        self.name = name
        self.points = points
        self.zone_type = zone_type
        self.polygon_array = np.array(points, dtype=np.int32)
        
        # Calculate bounding box for quick filtering
        self.bbox = self._calculate_bbox()
        
        # Zone statistics
        self.entry_count = 0
        self.current_occupants = set()
        self.last_activity: Optional[datetime] = None
    
    def _calculate_bbox(self) -> Tuple[int, int, int, int]:
        """Calculate bounding box (x, y, width, height) of the zone."""
        if not self.points:
            return (0, 0, 0, 0)
        
        x_coords = [p[0] for p in self.points]
        y_coords = [p[1] for p in self.points]
        
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        
        return (x_min, y_min, x_max - x_min, y_max - y_min)
    
    def contains_point(self, point: Tuple[int, int]) -> bool:
        """
        Check if a point is inside this zone.
        
        Args:
            point: (x, y) coordinates to test
            
        Returns:
            True if point is inside the zone
        """
        if len(self.points) < 3:
            return False
        
        # Use OpenCV's pointPolygonTest for accuracy
        result = cv2.pointPolygonTest(self.polygon_array, point, False)
        return result >= 0  # >= 0 means inside or on boundary
    
    def contains_bbox(self, bbox: Tuple[int, int, int, int], method: str = "center") -> bool:
        """
        Check if a bounding box intersects with this zone.
        
        Args:
            bbox: (x, y, width, height) bounding box
            method: "center", "any_corner", or "overlap"
            
        Returns:
            True if bbox satisfies the containment criteria
        """
        x, y, w, h = bbox
        
        if method == "center":
            # Check if center point is inside zone
            center_x, center_y = x + w // 2, y + h // 2
            return self.contains_point((center_x, center_y))
        
        elif method == "any_corner":
            # Check if any corner of the bbox is inside zone
            corners = [
                (x, y),           # top-left
                (x + w, y),       # top-right
                (x + w, y + h),   # bottom-right
                (x, y + h)        # bottom-left
            ]
            return any(self.contains_point(corner) for corner in corners)
        
        elif method == "overlap":
            # Check if zone polygon overlaps with bbox rectangle
            bbox_points = np.array([
                [x, y], [x + w, y], [x + w, y + h], [x, y + h]
            ], dtype=np.int32)
            
            # Use contour intersection (approximate)
            intersection = cv2.intersectConvexConvex(self.polygon_array, bbox_points)
            return intersection[0] > 0  # intersection exists
        
        return False
    
    def draw_on_frame(self, frame: np.ndarray, color: Tuple[int, int, int] = (0, 255, 255), 
                     thickness: int = 2, fill_alpha: float = 0.1) -> np.ndarray:
        """
        Draw this zone on a video frame.
        
        Args:
            frame: Input frame
            color: Zone color in BGR format
            thickness: Line thickness
            fill_alpha: Fill transparency (0.0 = transparent, 1.0 = opaque)
            
        Returns:
            Frame with zone drawn
        """
        if len(self.points) < 2:
            return frame
        
        frame_copy = frame.copy()
        
        # Draw filled polygon with transparency
        if fill_alpha > 0 and len(self.points) >= 3:
            overlay = frame_copy.copy()
            cv2.fillPoly(overlay, [self.polygon_array], color)
            cv2.addWeighted(overlay, fill_alpha, frame_copy, 1 - fill_alpha, 0, frame_copy)
        
        # Draw zone boundary
        if len(self.points) >= 3:
            cv2.polylines(frame_copy, [self.polygon_array], True, color, thickness)
        else:
            # Draw line for incomplete polygons
            for i in range(len(self.points) - 1):
                cv2.line(frame_copy, self.points[i], self.points[i + 1], color, thickness)
        
        # Draw zone name
        if self.points:
            label_pos = (self.bbox[0], self.bbox[1] - 10)
            cv2.putText(frame_copy, self.name, label_pos, cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, color, 2)
        
        return frame_copy
    
    def to_dict(self) -> Dict:
        """Convert zone to dictionary for JSON serialization."""
        return {
            "name": self.name,
            "points": self.points,
            "zone_type": self.zone_type,
            "bbox": self.bbox,
            "entry_count": self.entry_count
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'MachineZone':
        """Create zone from dictionary."""
        zone = cls(data["name"], data["points"], data.get("zone_type", "polygon"))
        zone.entry_count = data.get("entry_count", 0)
        return zone


class ZoneManager:
    """Manages multiple machine zones and provides zone testing functionality."""
    
    def __init__(self, zones_file: Optional[str] = None):
        """
        Initialize zone manager.
        
        Args:
            zones_file: Path to zones definition file (JSON)
        """
        self.zones: Dict[str, MachineZone] = {}
        self.zones_file = zones_file
        self.last_person_zones: Dict[int, Union[str, set]] = {}  # person_id -> zone_name(s)
        
        if zones_file and Path(zones_file).exists():
            self.load_zones(zones_file)
    
    def add_zone(self, zone: MachineZone) -> None:
        """Add a zone to the manager."""
        self.zones[zone.name] = zone
    
    def remove_zone(self, zone_name: str) -> bool:
        """Remove a zone by name."""
        if zone_name in self.zones:
            del self.zones[zone_name]
            return True
        return False
    
    def get_zone(self, zone_name: str) -> Optional[MachineZone]:
        """Get a zone by name."""
        return self.zones.get(zone_name)
    
    def get_all_zones(self) -> List[MachineZone]:
        """Get all zones as a list."""
        return list(self.zones.values())
    
    def check_person_zones(self, person_bbox: Tuple[int, int, int, int], 
                          person_id: int = 0, method: str = "center") -> List[str]:
        """
        Check which zones contain a person's bounding box.
        
        Args:
            person_bbox: (x, y, width, height) bounding box
            person_id: Unique person identifier
            method: Detection method ("center", "any_corner", "overlap")
            
        Returns:
            List of zone names containing the person
        """
        containing_zones = []
        
        for zone_name, zone in self.zones.items():
            if zone.contains_bbox(person_bbox, method):
                containing_zones.append(zone_name)
                
                # Update zone statistics
                if person_id not in zone.current_occupants:
                    zone.current_occupants.add(person_id)
                    zone.entry_count += 1
                    zone.last_activity = datetime.now()
        
        # Update tracking
        previous_zones = self.last_person_zones.get(person_id, set())
        if isinstance(previous_zones, str):
            previous_zones = {previous_zones}
        elif not isinstance(previous_zones, set):
            previous_zones = set(previous_zones) if previous_zones else set()
        
        current_zones = set(containing_zones)
        
        # Remove person from zones they left
        for zone_name in previous_zones - current_zones:
            if zone_name in self.zones:
                self.zones[zone_name].current_occupants.discard(person_id)
        
        # Update last known zones
        self.last_person_zones[person_id] = current_zones
        
        return containing_zones
    
    def draw_all_zones(self, frame: np.ndarray, show_labels: bool = True,
                      zone_colors: Optional[Dict[str, Tuple[int, int, int]]] = None) -> np.ndarray:
        """
        Draw all zones on a frame.
        
        Args:
            frame: Input frame
            show_labels: Whether to show zone labels
            zone_colors: Optional custom colors for zones
            
        Returns:
            Frame with all zones drawn
        """
        frame_with_zones = frame.copy()
        
        # Default colors for zones
        default_colors = [
            (0, 255, 255),    # Yellow
            (255, 0, 255),    # Magenta
            (0, 255, 0),      # Green
            (255, 0, 0),      # Blue
            (0, 128, 255),    # Orange
            (255, 255, 0),    # Cyan
            (128, 0, 128),    # Purple
            (0, 165, 255),    # Orange-red
        ]
        
        for i, (zone_name, zone) in enumerate(self.zones.items()):
            # Determine color
            if zone_colors and zone_name in zone_colors:
                color = zone_colors[zone_name]
            else:
                color = default_colors[i % len(default_colors)]
            
            # Draw zone
            frame_with_zones = zone.draw_on_frame(frame_with_zones, color)
            
            # Add occupancy info
            if show_labels and zone.current_occupants:
                occupancy_text = f"{zone_name}: {len(zone.current_occupants)} person(s)"
                text_pos = (zone.bbox[0], zone.bbox[1] + zone.bbox[3] + 20)
                cv2.putText(frame_with_zones, occupancy_text, text_pos, 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return frame_with_zones
    
    def save_zones(self, filepath: str) -> bool:
        """
        Save zones to a JSON file.
        
        Args:
            filepath: Path to save the zones file
            
        Returns:
            True if successful
        """
        try:
            zones_data = {
                "version": "1.0",
                "created": datetime.now().isoformat(),
                "zones": {name: zone.to_dict() for name, zone in self.zones.items()}
            }
            
            with open(filepath, 'w') as f:
                json.dump(zones_data, f, indent=2)
            
            self.zones_file = filepath
            print(f"✅ Saved {len(self.zones)} zones to {filepath}")
            return True
            
        except Exception as e:
            print(f"❌ Error saving zones: {e}")
            return False
    
    def load_zones(self, filepath: str) -> bool:
        """
        Load zones from a JSON file.
        
        Args:
            filepath: Path to the zones file
            
        Returns:
            True if successful
        """
        try:
            with open(filepath, 'r') as f:
                zones_data = json.load(f)
            
            self.zones.clear()
            
            if "zones" in zones_data:
                for zone_name, zone_dict in zones_data["zones"].items():
                    zone = MachineZone.from_dict(zone_dict)
                    self.zones[zone_name] = zone
            
            self.zones_file = filepath
            print(f"✅ Loaded {len(self.zones)} zones from {filepath}")
            return True
            
        except Exception as e:
            print(f"❌ Error loading zones: {e}")
            return False
    
    def get_zone_statistics(self) -> Dict[str, Dict]:
        """Get statistics for all zones."""
        stats = {}
        for zone_name, zone in self.zones.items():
            stats[zone_name] = {
                "current_occupants": len(zone.current_occupants),
                "total_entries": zone.entry_count,
                "last_activity": zone.last_activity.isoformat() if zone.last_activity else None,
                "zone_type": zone.zone_type,
                "area_bbox": zone.bbox
            }
        return stats
    
    def clear_all_zones(self) -> None:
        """Clear all zones."""
        self.zones.clear()
        self.last_person_zones.clear()
    
    def __len__(self) -> int:
        """Return number of zones."""
        return len(self.zones)
    
    def __contains__(self, zone_name: str) -> bool:
        """Check if zone exists."""
        return zone_name in self.zones 