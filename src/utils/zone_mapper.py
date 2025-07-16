"""
AI-Powered Employee Monitoring System - Zone Mapping Module
Interactive zone creation and mapping for machine monitoring areas.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import json

# Add project root to path for imports
import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.utils.zone_manager import ZoneManager, MachineZone


class InteractiveZoneMapper:
    """Interactive tool for drawing and managing machine zones on video frames."""
    
    def __init__(self, video_source: str = 0, zones_file: str = "machine_zones.json"):
        """
        Initialize the zone mapper.
        
        Args:
            video_source: Video source (webcam index or video file path)
            zones_file: Path to save/load zones
        """
        self.video_source = video_source
        self.zones_file = zones_file
        self.zone_manager = ZoneManager()
        
        # Drawing state
        self.current_points: List[Tuple[int, int]] = []
        self.drawing_mode = False
        self.current_zone_name = ""
        self.reference_frame: Optional[np.ndarray] = None
        
        # UI state
        self.show_zones = True
        self.show_help = True
        self.selected_zone = None
        
        # Colors for UI elements
        self.colors = {
            'current_polygon': (0, 255, 0),     # Green for current drawing
            'temp_line': (255, 255, 0),         # Cyan for temporary lines
            'point_marker': (0, 0, 255),        # Red for points
            'text': (255, 255, 255),            # White for text
            'help_bg': (0, 0, 0),               # Black for help background
        }
        
        print("🗺️  Interactive Zone Mapper initialized")
        print("📹 Use 'h' to toggle help menu")
    
    def mouse_callback(self, event: int, x: int, y: int, flags: int, param) -> None:
        """Handle mouse events for drawing zones."""
        
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.drawing_mode:
                # Add point to current polygon
                self.current_points.append((x, y))
                print(f"📍 Added point {len(self.current_points)}: ({x}, {y})")
        
        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.drawing_mode and len(self.current_points) >= 3:
                # Finish current polygon
                self.finish_current_zone()
        
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing_mode:
                # Update display with current mouse position
                pass
    
    def start_new_zone(self, zone_name: str) -> bool:
        """
        Start drawing a new zone.
        
        Args:
            zone_name: Name for the new zone
            
        Returns:
            True if successfully started
        """
        if zone_name in self.zone_manager:
            print(f"⚠️  Zone '{zone_name}' already exists!")
            return False
        
        self.current_zone_name = zone_name
        self.current_points = []
        self.drawing_mode = True
        
        print(f"🎯 Started drawing zone: '{zone_name}'")
        print("   📍 Left-click to add points")
        print("   🖱️  Right-click to finish (minimum 3 points)")
        print("   ❌ Press 'c' to cancel")
        
        return True
    
    def finish_current_zone(self) -> bool:
        """Finish drawing the current zone and add it to the manager."""
        if not self.drawing_mode or len(self.current_points) < 3:
            print("❌ Need at least 3 points to create a zone")
            return False
        
        # Create the zone
        zone = MachineZone(self.current_zone_name, self.current_points.copy())
        self.zone_manager.add_zone(zone)
        
        print(f"✅ Created zone '{self.current_zone_name}' with {len(self.current_points)} points")
        
        # Reset drawing state
        self.current_points = []
        self.drawing_mode = False
        self.current_zone_name = ""
        
        return True
    
    def cancel_current_zone(self) -> None:
        """Cancel the current zone being drawn."""
        if self.drawing_mode:
            print(f"❌ Cancelled drawing zone '{self.current_zone_name}'")
            self.current_points = []
            self.drawing_mode = False
            self.current_zone_name = ""
    
    def delete_zone(self, zone_name: str) -> bool:
        """Delete a zone by name."""
        if zone_name in self.zone_manager:
            self.zone_manager.remove_zone(zone_name)
            print(f"🗑️  Deleted zone '{zone_name}'")
            return True
        else:
            print(f"❌ Zone '{zone_name}' not found")
            return False
    
    def draw_current_polygon(self, frame: np.ndarray, mouse_pos: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        Draw the polygon currently being created.
        
        Args:
            frame: Input frame
            mouse_pos: Current mouse position (optional)
            
        Returns:
            Frame with current polygon drawn
        """
        if not self.current_points:
            return frame
        
        frame_copy = frame.copy()
        
        # Draw completed segments
        for i in range(len(self.current_points) - 1):
            cv2.line(frame_copy, self.current_points[i], self.current_points[i + 1], 
                    self.colors['current_polygon'], 2)
        
        # Draw line from last point to mouse (if mouse position available)
        if mouse_pos and len(self.current_points) > 0:
            cv2.line(frame_copy, self.current_points[-1], mouse_pos, 
                    self.colors['temp_line'], 1)
        
        # Draw closing line preview if we have enough points
        if len(self.current_points) >= 3 and mouse_pos:
            cv2.line(frame_copy, mouse_pos, self.current_points[0], 
                    self.colors['temp_line'], 1)
        
        # Draw points
        for point in self.current_points:
            cv2.circle(frame_copy, point, 4, self.colors['point_marker'], -1)
            cv2.circle(frame_copy, point, 4, self.colors['current_polygon'], 1)
        
        return frame_copy
    
    def draw_help_menu(self, frame: np.ndarray) -> np.ndarray:
        """Draw help menu on the frame."""
        if not self.show_help:
            return frame
        
        help_text = [
            "ZONE MAPPER CONTROLS:",
            "",
            "DRAWING:",
            "  n + [name] - Start new zone",
            "  Left click - Add point",
            "  Right click - Finish zone",
            "  c - Cancel current zone",
            "",
            "MANAGEMENT:",
            "  d + [name] - Delete zone",
            "  s - Save zones to file",
            "  l - Load zones from file",
            "  z - Toggle zone display",
            "",
            "GENERAL:",
            "  h - Toggle this help",
            "  r - Reset all zones",
            "  q - Quit",
            "",
            f"Current zones: {len(self.zone_manager)}",
            f"Drawing: {self.current_zone_name if self.drawing_mode else 'None'}",
        ]
        
        # Create semi-transparent background
        overlay = frame.copy()
        help_height = len(help_text) * 25 + 20
        help_width = 300
        cv2.rectangle(overlay, (10, 10), (help_width, help_height), 
                     self.colors['help_bg'], -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Draw text
        y_offset = 35
        for line in help_text:
            cv2.putText(frame, line, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, self.colors['text'], 1)
            y_offset += 25
        
        return frame
    
    def draw_zone_info(self, frame: np.ndarray) -> np.ndarray:
        """Draw zone information on the frame."""
        if not self.zone_manager.zones:
            return frame
        
        # Zone list in top-right corner
        zone_names = list(self.zone_manager.zones.keys())
        info_text = f"Zones ({len(zone_names)}):"
        
        # Background for zone info
        text_size = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
        info_width = max(200, text_size[0] + 20)
        info_height = (len(zone_names) + 2) * 25 + 10
        
        frame_height, frame_width = frame.shape[:2]
        start_x = frame_width - info_width - 10
        start_y = 10
        
        overlay = frame.copy()
        cv2.rectangle(overlay, (start_x, start_y), 
                     (start_x + info_width, start_y + info_height), 
                     self.colors['help_bg'], -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw zone list
        y_offset = start_y + 25
        cv2.putText(frame, info_text, (start_x + 10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 1)
        
        y_offset += 25
        for zone_name in zone_names[:8]:  # Limit to 8 zones in display
            zone_text = f"  {zone_name}"
            cv2.putText(frame, zone_text, (start_x + 10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
            y_offset += 25
        
        if len(zone_names) > 8:
            cv2.putText(frame, f"  ... +{len(zone_names) - 8} more", 
                       (start_x + 10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, self.colors['text'], 1)
        
        return frame
    
    def get_reference_frame(self) -> Optional[np.ndarray]:
        """Get a reference frame from the video source."""
        cap = cv2.VideoCapture(self.video_source)
        
        if not cap.isOpened():
            print(f"❌ Could not open video source: {self.video_source}")
            return None
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            print("❌ Could not read frame from video source")
            return None
        
        return frame
    
    def run(self) -> None:
        """Run the interactive zone mapper."""
        print("\n🗺️  Starting Interactive Zone Mapper")
        print("=" * 50)
        
        # Try to load existing zones
        if Path(self.zones_file).exists():
            if self.zone_manager.load_zones(self.zones_file):
                print(f"📂 Loaded existing zones from {self.zones_file}")
        
        # Get reference frame
        self.reference_frame = self.get_reference_frame()
        if self.reference_frame is None:
            return
        
        print(f"📹 Video source: {self.video_source}")
        print(f"💾 Zones file: {self.zones_file}")
        print("\nPress 'h' for help, 'q' to quit")
        
        # Set up OpenCV window
        window_name = "Zone Mapper - Employee Monitoring System"
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window_name, self.mouse_callback)
        
        # Track mouse position
        mouse_pos = None
        
        def mouse_move_callback(event, x, y, flags, param):
            nonlocal mouse_pos
            if event == cv2.EVENT_MOUSEMOVE:
                mouse_pos = (x, y)
            self.mouse_callback(event, x, y, flags, param)
        
        cv2.setMouseCallback(window_name, mouse_move_callback)
        
        try:
            while True:
                # Start with reference frame
                display_frame = self.reference_frame.copy()
                
                # Draw existing zones
                if self.show_zones:
                    display_frame = self.zone_manager.draw_all_zones(display_frame)
                
                # Draw current polygon being created
                if self.drawing_mode:
                    display_frame = self.draw_current_polygon(display_frame, mouse_pos)
                
                # Draw UI elements
                display_frame = self.draw_help_menu(display_frame)
                display_frame = self.draw_zone_info(display_frame)
                
                # Show frame
                cv2.imshow(window_name, display_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                elif key == ord('h'):
                    self.show_help = not self.show_help
                elif key == ord('z'):
                    self.show_zones = not self.show_zones
                elif key == ord('c'):
                    self.cancel_current_zone()
                elif key == ord('s'):
                    self.save_zones()
                elif key == ord('l'):
                    self.load_zones()
                elif key == ord('r'):
                    self.reset_all_zones()
                elif key == ord('n'):
                    self.prompt_new_zone()
                elif key == ord('d'):
                    self.prompt_delete_zone()
        
        except KeyboardInterrupt:
            print("\n⚡ Interrupted by user")
        
        finally:
            cv2.destroyAllWindows()
            print("🧹 Cleaned up OpenCV windows")
    
    def prompt_new_zone(self) -> None:
        """Prompt user to enter a new zone name."""
        if self.drawing_mode:
            print("❌ Already drawing a zone. Finish or cancel current zone first.")
            return
        
        print("\n📝 Enter zone name (e.g., 'Machine_1', 'Conveyor_Belt'):")
        zone_name = input("Zone name: ").strip()
        
        if not zone_name:
            print("❌ Zone name cannot be empty")
            return
        
        if zone_name in self.zone_manager:
            print(f"❌ Zone '{zone_name}' already exists!")
            return
        
        self.start_new_zone(zone_name)
    
    def prompt_delete_zone(self) -> None:
        """Prompt user to delete a zone."""
        if not self.zone_manager.zones:
            print("❌ No zones to delete")
            return
        
        print("\n🗑️  Available zones:")
        for zone_name in self.zone_manager.zones.keys():
            print(f"   - {zone_name}")
        
        print("Enter zone name to delete:")
        zone_name = input("Zone name: ").strip()
        
        if zone_name:
            self.delete_zone(zone_name)
    
    def save_zones(self) -> None:
        """Save current zones to file."""
        if self.zone_manager.save_zones(self.zones_file):
            print(f"💾 Zones saved to {self.zones_file}")
        else:
            print("❌ Failed to save zones")
    
    def load_zones(self) -> None:
        """Load zones from file."""
        if Path(self.zones_file).exists():
            if self.zone_manager.load_zones(self.zones_file):
                print(f"📂 Zones loaded from {self.zones_file}")
            else:
                print("❌ Failed to load zones")
        else:
            print(f"❌ Zone file {self.zones_file} not found")
    
    def reset_all_zones(self) -> None:
        """Reset all zones after confirmation."""
        if self.zone_manager.zones:
            print(f"\n⚠️  This will delete all {len(self.zone_manager)} zones!")
            response = input("Are you sure? (y/N): ").strip().lower()
            if response == 'y':
                self.zone_manager.clear_all_zones()
                print("🗑️  All zones cleared")
            else:
                print("❌ Reset cancelled")
        else:
            print("❌ No zones to reset")


def main():
    """Main function to run the zone mapper."""
    import sys
    
    print("🗺️  AI-Powered Employee Monitoring - Zone Mapper")
    print("=" * 55)
    
    # Parse command line arguments
    video_source = 0  # Default to webcam
    zones_file = "machine_zones.json"
    
    if len(sys.argv) > 1:
        # Use provided video source
        try:
            video_source = int(sys.argv[1])
        except ValueError:
            video_source = sys.argv[1]  # Assume it's a file path
    
    if len(sys.argv) > 2:
        zones_file = sys.argv[2]
    
    # Check if we should use the configured video source
    try:
        import config
        if hasattr(config, 'VIDEO_SOURCE'):
            video_source = config.VIDEO_SOURCE
            print(f"📋 Using video source from config: {video_source}")
    except ImportError:
        pass
    
    print(f"📹 Video source: {video_source}")
    print(f"💾 Zones file: {zones_file}")
    
    # Create and run mapper
    mapper = InteractiveZoneMapper(video_source, zones_file)
    mapper.run()
    
    print("\n✅ Zone mapping session completed!")
    
    if len(mapper.zone_manager) > 0:
        print(f"📊 Final zones created: {len(mapper.zone_manager)}")
        for zone_name in mapper.zone_manager.zones.keys():
            print(f"   - {zone_name}")
        
        # Auto-save zones
        mapper.save_zones()
    else:
        print("📝 No zones were created")


if __name__ == "__main__":
    main() 