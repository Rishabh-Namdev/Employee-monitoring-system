"""
Activity Logging System for Employee Monitoring

This module provides comprehensive logging of:
- Zone entry/exit events
- Time spent in each zone
- Activity status changes while in zones
- Timeline tracking for detailed analysis
- Machine utilization from video start time

Author: AI Assistant
Date: 2025
"""

import json
import csv
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from pathlib import Path
import pandas as pd

@dataclass
class ActivityEvent:
    """Represents a single activity event (activity change)"""
    timestamp: datetime
    frame_number: int
    activity: str
    confidence: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            'timestamp': self.timestamp.isoformat(),
            'frame_number': self.frame_number,
            'activity': self.activity,
            'confidence': self.confidence
        }

@dataclass
class ZoneSession:
    """Represents a single person's session in a specific zone"""
    person_id: int
    zone_name: str
    entry_time: datetime
    entry_frame: int
    exit_time: Optional[datetime] = None
    exit_frame: Optional[int] = None
    activity_timeline: List[ActivityEvent] = field(default_factory=list)
    is_active: bool = True
    
    @property
    def duration_seconds(self) -> float:
        """Calculate duration of the session in seconds"""
        end_time = self.exit_time if self.exit_time else datetime.now()
        return (end_time - self.entry_time).total_seconds()
    
    @property
    def duration_minutes(self) -> float:
        """Calculate duration of the session in minutes"""
        return self.duration_seconds / 60.0
    
    @property
    def total_frames(self) -> int:
        """Calculate total frames in the session"""
        end_frame = self.exit_frame if self.exit_frame else self.entry_frame
        return max(1, end_frame - self.entry_frame + 1)
    
    def add_activity(self, timestamp: datetime, frame_number: int, activity: str, confidence: float):
        """Add an activity event to the timeline"""
        # Only add if activity has changed or this is the first activity
        if not self.activity_timeline or self.activity_timeline[-1].activity != activity:
            event = ActivityEvent(timestamp, frame_number, activity, confidence)
            self.activity_timeline.append(event)
    
    def get_activity_summary(self) -> Dict[str, float]:
        """Get summary of time spent in each activity"""
        if not self.activity_timeline:
            return {}
        
        summary = {}
        current_time = self.entry_time
        
        for i, event in enumerate(self.activity_timeline):
            # Calculate time for previous activity
            if i > 0:
                prev_event = self.activity_timeline[i-1]
                duration = (event.timestamp - current_time).total_seconds()
                activity_name = prev_event.activity
                summary[activity_name] = summary.get(activity_name, 0) + duration
            
            current_time = event.timestamp
        
        # Add time for last activity
        if self.activity_timeline:
            last_event = self.activity_timeline[-1]
            end_time = self.exit_time if self.exit_time else datetime.now()
            duration = (end_time - current_time).total_seconds()
            summary[last_event.activity] = summary.get(last_event.activity, 0) + duration
        
        return summary
    
    def get_dominant_activity(self) -> Tuple[str, float]:
        """Get the activity that took the most time"""
        activity_summary = self.get_activity_summary()
        if not activity_summary:
            return "Unknown", 0.0
        
        dominant_activity = max(activity_summary.items(), key=lambda x: x[1])
        total_time = sum(activity_summary.values())
        raw_percentage = (dominant_activity[1] / total_time * 100) if total_time > 0 else 0
        percentage = min(raw_percentage, 100.0) 
        
        return dominant_activity[0], percentage
    
    def close_session(self, exit_time: datetime, exit_frame: int):
        """Close the session with exit time"""
        self.exit_time = exit_time
        self.exit_frame = exit_frame
        self.is_active = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        dominant_activity, dominance_pct = self.get_dominant_activity()
        
        return {
            'person_id': self.person_id,
            'zone_name': self.zone_name,
            'entry_time': self.entry_time.isoformat(),
            'entry_frame': self.entry_frame,
            'exit_time': self.exit_time.isoformat() if self.exit_time else None,
            'exit_frame': self.exit_frame,
            'duration_seconds': self.duration_seconds,
            'duration_minutes': self.duration_minutes,
            'total_frames': self.total_frames,
            'is_active': self.is_active,
            'dominant_activity': dominant_activity,
            'dominance_percentage': dominance_pct,
            'activity_summary': self.get_activity_summary(),
            'activity_timeline': [event.to_dict() for event in self.activity_timeline]
        }

@dataclass
class MachineUtilizationSession:
    """Represents machine utilization tracking from video start"""
    machine_id: str
    video_start_time: datetime
    video_start_frame: int
    video_end_time: Optional[datetime] = None
    video_end_frame: Optional[int] = None
    usage_periods: List[Tuple[datetime, Optional[datetime], int]] = field(default_factory=list)  # (start, end, person_id)
    
    @property
    def total_video_duration_minutes(self) -> float:
        """Total video duration in minutes"""
        end_time = self.video_end_time if self.video_end_time else datetime.now()
        return (end_time - self.video_start_time).total_seconds() / 60.0
    
    @property
    def total_usage_time_minutes(self) -> float:
        """Total time machine was in use in minutes"""
        total_seconds = 0
        for start_time, end_time, _ in self.usage_periods:
            actual_end = end_time if end_time else datetime.now()
            total_seconds += (actual_end - start_time).total_seconds()
        return total_seconds / 60.0
    
    @property
    def idle_time_minutes(self) -> float:
        """Total time machine was idle in minutes"""
        return self.total_video_duration_minutes - self.total_usage_time_minutes
    
    @property
    def utilization_percentage(self) -> float:
        
        if self.total_video_duration_minutes == 0:
            return 0.0
        # Ensure utilization never exceeds 100%
        raw_percentage = (self.total_usage_time_minutes / self.total_video_duration_minutes) * 100
        return min(raw_percentage, 100.0)
    
    @property
    def usage_session_count(self) -> int:
        """Number of usage sessions"""
        return len(self.usage_periods)
    
    def add_usage_period(self, start_time: datetime, person_id: int):
        """Add a new usage period"""
        self.usage_periods.append((start_time, None, person_id))
    
    def end_current_usage(self, end_time: datetime):
        """End the current usage period"""
        if self.usage_periods and self.usage_periods[-1][1] is None:
            start_time, _, person_id = self.usage_periods[-1]
            self.usage_periods[-1] = (start_time, end_time, person_id)
    
    def close_video_session(self, end_time: datetime, end_frame: int):
        """Close the video session"""
        self.video_end_time = end_time
        self.video_end_frame = end_frame
        # Close any open usage periods
        if self.usage_periods and self.usage_periods[-1][1] is None:
            start_time, _, person_id = self.usage_periods[-1]
            self.usage_periods[-1] = (start_time, end_time, person_id)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            'machine_id': self.machine_id,
            'video_start_time': self.video_start_time.isoformat(),
            'video_start_frame': self.video_start_frame,
            'video_end_time': self.video_end_time.isoformat() if self.video_end_time else None,
            'video_end_frame': self.video_end_frame,
            'total_video_duration_minutes': self.total_video_duration_minutes,
            'total_usage_time_minutes': self.total_usage_time_minutes,
            'idle_time_minutes': self.idle_time_minutes,
            'utilization_percentage': self.utilization_percentage,
            'usage_session_count': self.usage_session_count,
            'usage_periods': [
                {
                    'start_time': start.isoformat(),
                    'end_time': end.isoformat() if end else None,
                    'person_id': person_id
                }
                for start, end, person_id in self.usage_periods
            ]
        }

class ActivityLogger:
    """Main activity logging system"""
    
    def __init__(self, log_directory: str = "output/activity_logs"):
        """Initialize the activity logger"""
        self.log_directory = Path(log_directory)
        self.log_directory.mkdir(exist_ok=True)
        
        # Track current sessions (person_id -> {zone_name -> ZoneSession})
        self.active_sessions: Dict[int, Dict[str, ZoneSession]] = {}
        
        # Track completed sessions
        self.completed_sessions: List[ZoneSession] = []
        
        # Track previous person states for detecting zone changes
        self.previous_person_zones: Dict[int, List[str]] = {}
        
        # Session metadata
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.start_time = datetime.now()
        
        print(f"🏃 Activity Logger initialized")
        print(f"📁 Logs will be saved to: {self.log_directory}")
        print(f"🆔 Session ID: {self.session_id}")
    
    def update_person_zones(self, person_id: int, current_zones: List[str], 
                           current_activity: str, confidence: float, 
                           timestamp: datetime, frame_number: int):
        """Update zone information for a person and track entries/exits"""
        
        # Get previous zones for this person
        previous_zones = self.previous_person_zones.get(person_id, [])
        
        # Find zone entries (new zones not in previous)
        zone_entries = [zone for zone in current_zones if zone not in previous_zones]
        
        # Find zone exits (previous zones not in current)
        zone_exits = [zone for zone in previous_zones if zone not in current_zones]
        
        # Handle zone exits
        for zone_name in zone_exits:
            self._handle_zone_exit(person_id, zone_name, timestamp, frame_number)
        
        # Handle zone entries
        for zone_name in zone_entries:
            self._handle_zone_entry(person_id, zone_name, timestamp, frame_number)
        
        # Update activity for all current zones
        for zone_name in current_zones:
            if person_id in self.active_sessions and zone_name in self.active_sessions[person_id]:
                session = self.active_sessions[person_id][zone_name]
                session.add_activity(timestamp, frame_number, current_activity, confidence)
        
        # Update previous zones
        self.previous_person_zones[person_id] = current_zones.copy()
    
    def _handle_zone_entry(self, person_id: int, zone_name: str, 
                          timestamp: datetime, frame_number: int):
        """Handle a person entering a zone"""
        # Initialize person's sessions if not exists
        if person_id not in self.active_sessions:
            self.active_sessions[person_id] = {}
        
        # Create new session for this zone
        session = ZoneSession(
            person_id=person_id,
            zone_name=zone_name,
            entry_time=timestamp,
            entry_frame=frame_number
        )
        
        self.active_sessions[person_id][zone_name] = session
        
        print(f"🚪 Person {person_id} ENTERED zone '{zone_name}' at {timestamp.strftime('%H:%M:%S')}")
    
    def _handle_zone_exit(self, person_id: int, zone_name: str, 
                         timestamp: datetime, frame_number: int):
        """Handle a person exiting a zone"""
        if (person_id in self.active_sessions and 
            zone_name in self.active_sessions[person_id]):
            
            # Get the active session
            session = self.active_sessions[person_id][zone_name]
            
            # Close the session
            session.close_session(timestamp, frame_number)
            
            # Move to completed sessions
            self.completed_sessions.append(session)
            
            # Remove from active sessions
            del self.active_sessions[person_id][zone_name]
            
            # Clean up empty person entry
            if not self.active_sessions[person_id]:
                del self.active_sessions[person_id]
            
            dominant_activity, dominance_pct = session.get_dominant_activity()
            print(f"🚪 Person {person_id} EXITED zone '{zone_name}' at {timestamp.strftime('%H:%M:%S')}")
            print(f"   ⏱️  Duration: {session.duration_minutes:.1f} minutes")
            print(f"   🎯 Dominant activity: {dominant_activity} ({dominance_pct:.1f}%)")
    
    def force_exit_all_sessions(self, timestamp: datetime, frame_number: int):
        """Force exit all active sessions (e.g., at end of video)"""
        sessions_to_close = []
        
        # Collect all active sessions
        for person_id, person_sessions in self.active_sessions.items():
            for zone_name, session in person_sessions.items():
                sessions_to_close.append((person_id, zone_name, session))
        
        # Close all sessions
        for person_id, zone_name, session in sessions_to_close:
            self._handle_zone_exit(person_id, zone_name, timestamp, frame_number)
        
        print(f"🔚 Forced exit for {len(sessions_to_close)} active sessions")
    
    def get_session_summary(self) -> Dict[str, Any]:
        """Get summary statistics for the current session"""
        all_sessions = self.completed_sessions.copy()
        
        # Add active sessions (as if they ended now)
        for person_sessions in self.active_sessions.values():
            for session in person_sessions.values():
                all_sessions.append(session)
        
        if not all_sessions:
            return {"total_sessions": 0}
        
        # Calculate statistics
        total_sessions = len(all_sessions)
        total_time_minutes = sum(session.duration_minutes for session in all_sessions)
        avg_session_duration = total_time_minutes / total_sessions if total_sessions > 0 else 0
        
        # Zone statistics
        zone_stats = {}
        activity_stats = {}
        
        for session in all_sessions:
            # Zone stats
            zone_name = session.zone_name
            if zone_name not in zone_stats:
                zone_stats[zone_name] = {"sessions": 0, "total_time": 0, "unique_people": set()}
            
            zone_stats[zone_name]["sessions"] += 1
            zone_stats[zone_name]["total_time"] += session.duration_minutes
            zone_stats[zone_name]["unique_people"].add(session.person_id)
            
            # Activity stats
            for activity, time_spent in session.get_activity_summary().items():
                if activity not in activity_stats:
                    activity_stats[activity] = 0
                activity_stats[activity] += time_spent / 60.0  # Convert to minutes
        
        # Convert sets to counts
        for zone_data in zone_stats.values():
            zone_data["unique_people"] = len(zone_data["unique_people"])
        
        return {
            "session_id": self.session_id,
            "start_time": self.start_time.isoformat(),
            "total_sessions": total_sessions,
            "total_time_minutes": total_time_minutes,
            "average_session_duration": avg_session_duration,
            "active_sessions": len([s for person_sessions in self.active_sessions.values() 
                                  for s in person_sessions.values()]),
            "completed_sessions": len(self.completed_sessions),
            "zone_statistics": zone_stats,
            "activity_statistics": activity_stats
        }
    
    def export_to_csv(self, filename: Optional[str] = None) -> str:
        """Export activity logs to CSV format"""
        if filename is None:
            filename = f"activity_logs_{self.session_id}.csv"
        
        filepath = self.log_directory / filename
        
        # Prepare data for CSV
        csv_data = []
        all_sessions = self.completed_sessions.copy()
        
        # Add active sessions (as if they ended now)
        for person_sessions in self.active_sessions.values():
            for session in person_sessions.values():
                all_sessions.append(session)
        
        for session in all_sessions:
            dominant_activity, dominance_pct = session.get_dominant_activity()
            activity_summary = session.get_activity_summary()
            
            # Create timeline string
            timeline_str = " | ".join([
                f"{event.timestamp.strftime('%H:%M:%S')}={event.activity}({event.confidence:.1f}%)"
                for event in session.activity_timeline
            ])
            
            row = {
                'Machine_ID': session.zone_name,
                'Person_ID': session.person_id,
                'Entry_Time': session.entry_time.strftime('%Y-%m-%d %H:%M:%S'),
                'Exit_Time': session.exit_time.strftime('%Y-%m-%d %H:%M:%S') if session.exit_time else 'Active',
                'Duration_Minutes': round(session.duration_minutes, 2),
                'Total_Frames': session.total_frames,
                'Dominant_Activity': dominant_activity,
                'Dominance_Percentage': round(dominance_pct, 1),
                'Activity_Timeline': timeline_str,
                'Working_Time_Seconds': round(activity_summary.get('Working', 0), 1),
                'Idle_Time_Seconds': round(activity_summary.get('Idle', 0), 1),
                'Sitting_Time_Seconds': round(activity_summary.get('Sitting', 0), 1),
                'Unknown_Time_Seconds': round(activity_summary.get('Unknown', 0), 1),
                'Is_Active': session.is_active
            }
            csv_data.append(row)
        
        # Write CSV
        if csv_data:
            df = pd.DataFrame(csv_data)
            df.to_csv(filepath, index=False)
        else:
            # Create empty CSV with headers
            headers = ['Machine_ID', 'Person_ID', 'Entry_Time', 'Exit_Time', 'Duration_Minutes', 
                      'Total_Frames', 'Dominant_Activity', 'Dominance_Percentage', 'Activity_Timeline',
                      'Working_Time_Seconds', 'Idle_Time_Seconds', 'Sitting_Time_Seconds', 
                      'Unknown_Time_Seconds', 'Is_Active']
            pd.DataFrame(columns=headers).to_csv(filepath, index=False)
        
        print(f"📊 Activity logs exported to CSV: {filepath}")
        print(f"📈 Total sessions logged: {len(csv_data)}")
        
        return str(filepath)
    
    def export_to_json(self, filename: Optional[str] = None) -> str:
        """Export activity logs to JSON format"""
        if filename is None:
            filename = f"activity_logs_{self.session_id}.json"
        
        filepath = self.log_directory / filename
        
        # Prepare data for JSON
        all_sessions = self.completed_sessions.copy()
        
        # Add active sessions
        for person_sessions in self.active_sessions.values():
            for session in person_sessions.values():
                all_sessions.append(session)
        
        export_data = {
            "session_summary": self.get_session_summary(),
            "sessions": [session.to_dict() for session in all_sessions]
        }
        
        # Write JSON
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"📋 Activity logs exported to JSON: {filepath}")
        
        return str(filepath)
    
    def save_logs(self):
        """Save both CSV and JSON logs"""
        csv_file = self.export_to_csv()
        json_file = self.export_to_json()
        
        return csv_file, json_file
    
    def print_real_time_summary(self):
        """Print a real-time summary of current activity"""
        active_count = sum(len(person_sessions) for person_sessions in self.active_sessions.values())
        completed_count = len(self.completed_sessions)
        
        print(f"\n📊 ACTIVITY SUMMARY:")
        print(f"   🟢 Active sessions: {active_count}")
        print(f"   ✅ Completed sessions: {completed_count}")
        
        if self.active_sessions:
            print(f"   👥 Current zone occupancy:")
            for person_id, person_sessions in self.active_sessions.items():
                for zone_name, session in person_sessions.items():
                    dominant_activity, _ = session.get_dominant_activity()
                    duration = session.duration_minutes
                    print(f"      Person {person_id} in {zone_name}: {dominant_activity} ({duration:.1f}min)")


class EnhancedActivityLogger(ActivityLogger):
    """Enhanced activity logger with machine utilization tracking from video start"""
    
    def __init__(self, log_directory: str = "output/activity_logs", available_zones: Optional[List[str]] = None):
        """Initialize the enhanced activity logger"""
        super().__init__(log_directory)
        
        # Track machine utilization from video start
        self.machine_utilization: Dict[str, MachineUtilizationSession] = {}
        self.video_start_time: Optional[datetime] = None
        self.video_start_frame: int = 0
        self.available_zones = available_zones or []
        
        print(f"🏭 Enhanced Activity Logger with utilization tracking initialized")
        if self.available_zones:
            print(f"📍 Tracking {len(self.available_zones)} machines: {', '.join(self.available_zones)}")
    
    def initialize_video_session(self, start_time: datetime, start_frame: int, available_zones: List[str]):
        """Initialize video session and create machine utilization trackers"""
        self.video_start_time = start_time
        self.video_start_frame = start_frame
        self.available_zones = available_zones
        
        # Create utilization tracker for each machine
        for zone_name in available_zones:
            self.machine_utilization[zone_name] = MachineUtilizationSession(
                machine_id=zone_name,
                video_start_time=start_time,
                video_start_frame=start_frame
            )
        
        print(f"🎬 Video session initialized at {start_time.strftime('%H:%M:%S')}")
        print(f"🏭 Tracking utilization for {len(available_zones)} machines")
    
    def _handle_zone_entry(self, person_id: int, zone_name: str, 
                          timestamp: datetime, frame_number: int):
        """Handle a person entering a zone - enhanced with utilization tracking"""
        super()._handle_zone_entry(person_id, zone_name, timestamp, frame_number)
        
        # Update machine utilization
        if zone_name in self.machine_utilization:
            self.machine_utilization[zone_name].add_usage_period(timestamp, person_id)
    
    def _handle_zone_exit(self, person_id: int, zone_name: str, 
                         timestamp: datetime, frame_number: int):
        """Handle a person exiting a zone - enhanced with utilization tracking"""
        super()._handle_zone_exit(person_id, zone_name, timestamp, frame_number)
        
        # Update machine utilization
        if zone_name in self.machine_utilization:
            self.machine_utilization[zone_name].end_current_usage(timestamp)
    
    def close_video_session(self, end_time: datetime, end_frame: int):
        """Close the video session and finalize all utilization tracking"""
        # Close all active sessions first
        self.force_exit_all_sessions(end_time, end_frame)
        
        # Close all machine utilization sessions
        for utilization_session in self.machine_utilization.values():
            utilization_session.close_video_session(end_time, end_frame)
        
        print(f"🎬 Video session closed at {end_time.strftime('%H:%M:%S')}")
        self._print_utilization_summary()
    
    def _print_utilization_summary(self):
        """Print machine utilization summary"""
        if not self.machine_utilization:
            return
        
        print(f"\n🏭 MACHINE UTILIZATION SUMMARY:")
        for machine_id, util_session in self.machine_utilization.items():
            print(f"   📍 {machine_id}:")
            print(f"      Total video time: {util_session.total_video_duration_minutes:.1f} min")
            print(f"      Usage time: {util_session.total_usage_time_minutes:.1f} min")
            print(f"      Idle time: {util_session.idle_time_minutes:.1f} min")
            print(f"      Utilization: {util_session.utilization_percentage:.1f}%")
            print(f"      Usage sessions: {util_session.usage_session_count}")
    
    def get_utilization_summary(self) -> Dict[str, Any]:
        """Get machine utilization summary"""
        utilization_data = {}
        
        for machine_id, util_session in self.machine_utilization.items():
            utilization_data[machine_id] = {
                'total_video_time_minutes': util_session.total_video_duration_minutes,
                'usage_time_minutes': util_session.total_usage_time_minutes,
                'idle_time_minutes': util_session.idle_time_minutes,
                'utilization_percentage': util_session.utilization_percentage,
                'usage_session_count': util_session.usage_session_count
            }
        
        return utilization_data
    
    def export_utilization_to_csv(self, filename: Optional[str] = None) -> str:
        """Export machine utilization data to CSV"""
        if filename is None:
            filename = f"machine_utilization_{self.session_id}.csv"
        
        filepath = self.log_directory / filename
        
        # Prepare utilization data
        utilization_data = []
        for machine_id, util_session in self.machine_utilization.items():
            row = {
                'Machine_ID': machine_id,
                'Video_Start_Time': util_session.video_start_time.strftime('%Y-%m-%d %H:%M:%S'),
                'Video_End_Time': util_session.video_end_time.strftime('%Y-%m-%d %H:%M:%S') if util_session.video_end_time else 'Active',
                'Total_Video_Duration_Minutes': round(util_session.total_video_duration_minutes, 2),
                'Usage_Time_Minutes': round(util_session.total_usage_time_minutes, 2),
                'Idle_Time_Minutes': round(util_session.idle_time_minutes, 2),
                'Utilization_Percentage': round(util_session.utilization_percentage, 1),
                'Usage_Session_Count': util_session.usage_session_count
            }
            utilization_data.append(row)
        
        # Write CSV
        if utilization_data:
            df = pd.DataFrame(utilization_data)
            df.to_csv(filepath, index=False)
            print(f"📈 Machine utilization exported to CSV: {filepath}")
        
        return str(filepath)
    
    def export_to_json(self, filename: Optional[str] = None) -> str:
        """Export enhanced activity logs with utilization data to JSON format"""
        if filename is None:
            filename = f"activity_logs_{self.session_id}.json"
        
        filepath = self.log_directory / filename
        
        # Prepare data for JSON
        all_sessions = self.completed_sessions.copy()
        
        # Add active sessions
        for person_sessions in self.active_sessions.values():
            for session in person_sessions.values():
                all_sessions.append(session)
        
        export_data = {
            "session_summary": self.get_session_summary(),
            "machine_utilization": {
                machine_id: util_session.to_dict() 
                for machine_id, util_session in self.machine_utilization.items()
            },
            "utilization_summary": self.get_utilization_summary(),
            "sessions": [session.to_dict() for session in all_sessions]
        }
        
        # Write JSON
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"📋 Enhanced activity logs exported to JSON: {filepath}")
        
        return str(filepath)
    
    def save_logs(self):
        """Save both CSV and JSON logs including utilization data"""
        csv_file = self.export_to_csv()
        json_file = self.export_to_json()
        utilization_csv = self.export_utilization_to_csv()
        
        return csv_file, json_file, utilization_csv 