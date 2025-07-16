# Employee Monitoring System Dashboard
# Real-time monitoring and analytics for industrial workplace efficiency

"""
🏭 ENHANCED EMPLOYEE MONITORING DASHBOARD
==========================================

Comprehensive real-time analytics dashboard for industrial monitoring:
- Machine utilization tracking with efficiency percentages
- Activity classification with detailed breakdowns
- Zone-based monitoring with heatmaps
- Enhanced activity logging with session analysis
- Real-time performance metrics and insights
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
import json
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import cv2
import base64

# Add project root to path for imports
import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.ui.dashboard_heatmaps import display_heatmaps_section, create_3d_zone_visualization

# Page configuration
st.set_page_config(
    page_title="Employee Monitoring Dashboard",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        padding: 1rem;
        background: linear-gradient(90deg, #f0f2f6, #ffffff);
        border-radius: 10px;
    }
    .metric-container {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1f77b4;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #2196f3;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def load_activity_data():
    """Load activity logs from CSV and JSON files"""
    # Get absolute paths relative to project root
    activity_logs_dir = Path(project_root) / "activity_logs"
    detection_logs_dir = Path(project_root) / "detection_logs"
    
    # Find the most recent activity log files
    if activity_logs_dir.exists():
        csv_files = list(activity_logs_dir.glob("activity_logs_*.csv"))
        json_files = list(activity_logs_dir.glob("activity_logs_*.json"))
        utilization_files = list(activity_logs_dir.glob("machine_utilization_*.csv"))
        
        if csv_files and json_files:
            # Get the most recent files
            latest_csv = max(csv_files, key=lambda x: x.stat().st_mtime)
            latest_json = max(json_files, key=lambda x: x.stat().st_mtime)
            
            # Load CSV data
            df = pd.read_csv(latest_csv)
            
            # Load JSON data
            with open(latest_json, 'r') as f:
                json_data = json.load(f)
            
            # Load utilization data if available
            utilization_df = None
            if utilization_files:
                latest_utilization = max(utilization_files, key=lambda x: x.stat().st_mtime)
                utilization_df = pd.read_csv(latest_utilization)
            
            # Convert datetime columns
            if not df.empty:
                df['Entry_Time'] = pd.to_datetime(df['Entry_Time'])
                if 'Exit_Time' in df.columns:
                    df['Exit_Time'] = pd.to_datetime(df['Exit_Time'], errors='coerce')
                
            return df, json_data, utilization_df, latest_csv.name, latest_json.name
    
    return None, None, None, None, None

def load_detection_data():
    """Load detection logs from CSV files"""
    # Get absolute path relative to project root
    detection_logs_dir = Path(project_root) / "output" / "detection_logs"
    
    if detection_logs_dir.exists():
        csv_files = list(detection_logs_dir.glob("detections_*.csv"))
        
        if csv_files:
            latest_csv = max(csv_files, key=lambda x: x.stat().st_mtime)
            df = pd.read_csv(latest_csv)
            
            # Convert datetime column
            if not df.empty and 'datetime' in df.columns:
                df['datetime'] = pd.to_datetime(df['datetime'])
            
            return df, latest_csv.name
    
    return None, None

def calculate_summary_metrics(df, json_data, utilization_df=None):
    """Calculate summary metrics for the dashboard"""
    if df is None or df.empty:
        return {}
    
    metrics = {}
    
    # Basic counts
    metrics['total_sessions'] = len(df)
    metrics['unique_operators'] = df['Person_ID'].nunique()
    metrics['unique_machines'] = df['Machine_ID'].nunique()
    
    # Time metrics
    metrics['total_time_minutes'] = df['Duration_Minutes'].sum()
    metrics['avg_session_duration'] = df['Duration_Minutes'].mean()
    
    # Activity time breakdown
    metrics['total_working_time'] = df['Working_Time_Seconds'].sum() / 60
    metrics['total_idle_time'] = df['Idle_Time_Seconds'].sum() / 60
    metrics['total_sitting_time'] = df['Sitting_Time_Seconds'].sum() / 60
    
    # Machine usage from utilization data if available
    if utilization_df is not None and not utilization_df.empty:
        # Enhanced metrics with utilization data
        machine_utilization = utilization_df.set_index('Machine_ID')
        metrics['machine_utilization_enhanced'] = machine_utilization
        
        # Overall utilization metrics
        metrics['total_video_time'] = utilization_df['Total_Video_Duration_Minutes'].sum()
        metrics['total_machine_usage_time'] = utilization_df['Usage_Time_Minutes'].sum()
        metrics['total_idle_machine_time'] = utilization_df['Idle_Time_Minutes'].sum()
        metrics['average_utilization'] = utilization_df['Utilization_Percentage'].mean()
        
        # Individual machine stats
        machine_usage = utilization_df.set_index('Machine_ID')[['Usage_Time_Minutes', 'Utilization_Percentage', 'Usage_Session_Count']]
    else:
        # Fallback to session-based calculation
        machine_usage = df.groupby('Machine_ID').agg({
            'Duration_Minutes': 'sum',
            'Person_ID': 'count'
        }).rename(columns={'Person_ID': 'session_count'})
    
    metrics['machine_usage'] = machine_usage
    
    # Operator statistics
    operator_stats = df.groupby('Person_ID').agg({
        'Duration_Minutes': 'sum',
        'Working_Time_Seconds': 'sum',
        'Idle_Time_Seconds': 'sum',
        'Sitting_Time_Seconds': 'sum'
    })
    metrics['operator_stats'] = operator_stats
    
    # Break detection (sitting time > threshold)
    break_threshold = 30  # seconds
    breaks = df[df['Sitting_Time_Seconds'] > break_threshold]
    metrics['total_breaks'] = len(breaks)
    metrics['break_sessions'] = breaks
    
    # JSON summary if available
    if json_data and 'session_summary' in json_data:
        summary = json_data['session_summary']
        metrics['json_summary'] = summary
        
        if 'zone_statistics' in summary:
            metrics['zone_stats'] = summary['zone_statistics']
        
        if 'activity_statistics' in summary:
            metrics['activity_stats'] = summary['activity_statistics']
            
        # Enhanced utilization data from JSON
        if 'utilization_summary' in json_data:
            metrics['utilization_summary'] = json_data['utilization_summary']
    
    return metrics

def create_machine_usage_chart(metrics):
    """Create enhanced machine usage visualization with utilization data"""
    if 'machine_utilization_enhanced' in metrics:
        # Use enhanced utilization data
        machine_data = metrics['machine_utilization_enhanced'].reset_index()
        
        # Create subplot with utilization percentage and usage time
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Machine Utilization %', 'Usage vs Available Time'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Utilization percentage bar chart
        fig.add_trace(
            go.Bar(
                x=machine_data['Machine_ID'],
                y=machine_data['Utilization_Percentage'],
                name='Utilization %',
                marker_color='#1f77b4',
                text=[f"{val:.1f}%" for val in machine_data['Utilization_Percentage']],
                textposition='outside'
            ),
            row=1, col=1
        )
        
        # Stacked bar chart for usage vs idle time
        fig.add_trace(
            go.Bar(
                x=machine_data['Machine_ID'],
                y=machine_data['Usage_Time_Minutes'],
                name='Usage Time',
                marker_color='#2ecc71'
            ),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Bar(
                x=machine_data['Machine_ID'],
                y=machine_data['Idle_Time_Minutes'],
                name='Idle Time',
                marker_color='#e74c3c'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title_text="Enhanced Machine Utilization Analysis",
            barmode='stack',
            height=400
        )
        
        # Update y-axis labels
        fig.update_yaxes(title_text="Utilization %", row=1, col=1)
        fig.update_yaxes(title_text="Time (minutes)", row=1, col=2)
        
    elif 'machine_usage' in metrics and not metrics['machine_usage'].empty:
        # Fallback to original implementation
        machine_data = metrics['machine_usage'].reset_index()
        
        # Create subplot with secondary y-axis
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Total Usage Time', 'Number of Sessions'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Usage time bar chart
        fig.add_trace(
            go.Bar(
                x=machine_data['Machine_ID'],
                y=machine_data['Duration_Minutes'],
                name='Usage Time (minutes)',
                marker_color='#1f77b4'
            ),
            row=1, col=1
        )
        
        # Session count bar chart
        fig.add_trace(
            go.Bar(
                x=machine_data['Machine_ID'],
                y=machine_data['session_count'],
                name='Session Count',
                marker_color='#ff7f0e'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title_text="Machine Usage Analysis",
            showlegend=False,
            height=400
        )
    else:
        return None
    
    return fig

def create_activity_distribution_chart(metrics):
    """Create activity distribution pie chart"""
    if 'activity_stats' not in metrics:
        # Fallback to CSV data
        total_working = metrics.get('total_working_time', 0)
        total_idle = metrics.get('total_idle_time', 0)
        total_sitting = metrics.get('total_sitting_time', 0)
        
        labels = ['Working', 'Idle', 'Sitting']
        values = [total_working, total_idle, total_sitting]
    else:
        activity_data = metrics['activity_stats']
        labels = list(activity_data.keys())
        values = list(activity_data.values())
    
    # Filter out zero values
    filtered_data = [(l, v) for l, v in zip(labels, values) if v > 0]
    
    if not filtered_data:
        return None
    
    labels, values = zip(*filtered_data)
    
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.4,
        textinfo='label+percent',
        textposition='outside'
    )])
    
    fig.update_layout(
        title_text="Overall Activity Distribution",
        height=400
    )
    
    return fig

def create_timeline_chart(df):
    """Create timeline/Gantt chart for operator activities"""
    if df is None or df.empty:
        return None
    
    # Prepare data for timeline
    timeline_data = []
    
    for _, row in df.iterrows():
        start_time = row['Entry_Time']
        end_time = row['Exit_Time'] if pd.notna(row['Exit_Time']) else start_time + timedelta(minutes=row['Duration_Minutes'])
        
        timeline_data.append({
            'Task': f"Person {row['Person_ID']} - {row['Machine_ID']}",
            'Start': start_time,
            'Finish': end_time,
            'Resource': f"Person {row['Person_ID']}",
            'Activity': row['Dominant_Activity']
        })
    
    if not timeline_data:
        return None
    
    timeline_df = pd.DataFrame(timeline_data)
    
    # Create color mapping for activities
    activity_colors = {
        'Working': '#2ecc71',
        'Idle': '#f39c12', 
        'Sitting': '#e74c3c',
        'Unknown': '#95a5a6'
    }
    
    colors = [activity_colors.get(activity, '#95a5a6') for activity in timeline_df['Activity']]
    
    fig = ff.create_gantt(
        timeline_df,
        colors=colors,
        index_col='Resource',
        title='Operator Activity Timeline',
        show_colorbar=True,
        bar_width=0.3,
        showgrid_x=True,
        showgrid_y=True
    )
    
    fig.update_layout(height=500)
    
    return fig

def create_operator_performance_chart(metrics):
    """Create operator performance comparison"""
    if 'operator_stats' not in metrics or metrics['operator_stats'].empty:
        return None
    
    operator_data = metrics['operator_stats'].reset_index()
    
    # Convert seconds to minutes
    operator_data['Working_Minutes'] = operator_data['Working_Time_Seconds'] / 60
    operator_data['Idle_Minutes'] = operator_data['Idle_Time_Seconds'] / 60
    operator_data['Sitting_Minutes'] = operator_data['Sitting_Time_Seconds'] / 60
    
    fig = go.Figure()
    
    # Add bars for each activity type
    fig.add_trace(go.Bar(
        name='Working',
        x=operator_data['Person_ID'],
        y=operator_data['Working_Minutes'],
        marker_color='#2ecc71'
    ))
    
    fig.add_trace(go.Bar(
        name='Idle',
        x=operator_data['Person_ID'],
        y=operator_data['Idle_Minutes'],
        marker_color='#f39c12'
    ))
    
    fig.add_trace(go.Bar(
        name='Sitting',
        x=operator_data['Person_ID'],
        y=operator_data['Sitting_Minutes'],
        marker_color='#e74c3c'
    ))
    
    fig.update_layout(
        title='Operator Activity Breakdown',
        barmode='stack',
        xaxis_title='Person ID',
        yaxis_title='Time (minutes)',
        height=400
    )
    
    return fig

def display_summary_metrics(metrics):
    """Display enhanced summary metrics in the dashboard"""
    st.markdown('<div class="section-header">📊 Summary Metrics</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Total Sessions",
            value=metrics.get('total_sessions', 0),
            help="Number of zone entry/exit sessions"
        )
        
    with col2:
        st.metric(
            label="Unique Operators",
            value=metrics.get('unique_operators', 0),
            help="Number of different people detected"
        )
        
    with col3:
        st.metric(
            label="Machines Used",
            value=metrics.get('unique_machines', 0),
            help="Number of different machine zones accessed"
        )
        
    with col4:
        if 'total_video_time' in metrics:
            st.metric(
                label="Total Video Time",
                value=f"{metrics.get('total_video_time', 0):.1f} min",
                help="Total video duration processed"
            )
        else:
            st.metric(
                label="Total Operating Time",
                value=f"{metrics.get('total_time_minutes', 0):.1f} min",
                help="Total time spent in machine zones"
            )
    
    # Second row with enhanced metrics
    col5, col6, col7, col8 = st.columns(4)
    
    with col5:
        if 'total_machine_usage_time' in metrics:
            st.metric(
                label="Machine Usage Time",
                value=f"{metrics.get('total_machine_usage_time', 0):.1f} min",
                help="Total time machines were actively used"
            )
        else:
            st.metric(
                label="Working Time",
                value=f"{metrics.get('total_working_time', 0):.1f} min",
                help="Total time spent in working activity"
            )
        
    with col6:
        if 'total_idle_machine_time' in metrics:
            st.metric(
                label="Machine Idle Time", 
                value=f"{metrics.get('total_idle_machine_time', 0):.1f} min",
                help="Total time machines were idle"
            )
        else:
            st.metric(
                label="Idle Time", 
                value=f"{metrics.get('total_idle_time', 0):.1f} min",
                help="Total time spent in idle activity"
            )
        
    with col7:
        if 'average_utilization' in metrics:
            st.metric(
                label="Avg Utilization",
                value=f"{metrics.get('average_utilization', 0):.1f}%",
                help="Average machine utilization percentage"
            )
        else:
            st.metric(
                label="Break Periods",
                value=metrics.get('total_breaks', 0),
                help="Number of sitting/break periods detected"
            )
        
    with col8:
        avg_session = metrics.get('avg_session_duration', 0)
        st.metric(
            label="Avg Session Duration",
            value=f"{avg_session:.1f} min",
            help="Average time per machine zone session"
        )
    
    # Additional utilization insights if available
    if 'machine_utilization_enhanced' in metrics:
        st.markdown("### 🏭 Machine Utilization Overview")
        
        utilization_data = metrics['machine_utilization_enhanced']
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            highest_util = utilization_data['Utilization_Percentage'].max()
            best_machine = utilization_data['Utilization_Percentage'].idxmax()
            st.metric(
                label="Highest Utilization",
                value=f"{highest_util:.1f}%",
                delta=f"{best_machine}",
                help="Machine with highest utilization percentage"
            )
        
        with col2:
            lowest_util = utilization_data['Utilization_Percentage'].min()
            underused_machine = utilization_data['Utilization_Percentage'].idxmin()
            st.metric(
                label="Lowest Utilization",
                value=f"{lowest_util:.1f}%",
                delta=f"{underused_machine}",
                help="Machine with lowest utilization percentage"
            )
        
        with col3:
            total_sessions = utilization_data['Usage_Session_Count'].sum()
            st.metric(
                label="Total Usage Sessions",
                value=total_sessions,
                help="Total number of machine usage sessions"
            )

def display_visualizations(metrics, df):
    """Display all chart visualizations"""
    st.markdown('<div class="section-header">📈 Visualizations</div>', unsafe_allow_html=True)
    
    # Machine usage charts
    machine_chart = create_machine_usage_chart(metrics)
    if machine_chart:
        st.plotly_chart(machine_chart, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Activity distribution pie chart
        activity_chart = create_activity_distribution_chart(metrics)
        if activity_chart:
            st.plotly_chart(activity_chart, use_container_width=True)
    
    with col2:
        # Operator performance chart
        performance_chart = create_operator_performance_chart(metrics)
        if performance_chart:
            st.plotly_chart(performance_chart, use_container_width=True)
    
    # Timeline chart (full width)
    timeline_chart = create_timeline_chart(df)
    if timeline_chart:
        st.plotly_chart(timeline_chart, use_container_width=True)

def display_data_table(df):
    """Display interactive data table"""
    st.markdown('<div class="section-header">📋 Activity Log Data</div>', unsafe_allow_html=True)
    
    if df is None or df.empty:
        st.warning("No activity log data available.")
        return
    
    # Add filters
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if 'Machine_ID' in df.columns:
            selected_machines = st.multiselect(
                "Filter by Machine",
                options=df['Machine_ID'].unique(),
                default=df['Machine_ID'].unique()
            )
        else:
            selected_machines = []
    
    with col2:
        if 'Person_ID' in df.columns:
            selected_persons = st.multiselect(
                "Filter by Person",
                options=sorted(df['Person_ID'].unique()),
                default=sorted(df['Person_ID'].unique())
            )
        else:
            selected_persons = []
    
    with col3:
        if 'Dominant_Activity' in df.columns:
            selected_activities = st.multiselect(
                "Filter by Activity",
                options=df['Dominant_Activity'].unique(),
                default=df['Dominant_Activity'].unique()
            )
        else:
            selected_activities = []
    
    # Apply filters
    filtered_df = df.copy()
    
    if selected_machines and 'Machine_ID' in df.columns:
        filtered_df = filtered_df[filtered_df['Machine_ID'].isin(selected_machines)]
    
    if selected_persons and 'Person_ID' in df.columns:
        filtered_df = filtered_df[filtered_df['Person_ID'].isin(selected_persons)]
        
    if selected_activities and 'Dominant_Activity' in df.columns:
        filtered_df = filtered_df[filtered_df['Dominant_Activity'].isin(selected_activities)]
    
    # Display table
    st.dataframe(
        filtered_df,
        use_container_width=True,
        height=400
    )
    
    # Download button
    csv = filtered_df.to_csv(index=False)
    st.download_button(
        label="Download filtered data as CSV",
        data=csv,
        file_name=f"activity_logs_filtered_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )

def display_video_section():
    """Display video player section (optional)"""
    st.markdown('<div class="section-header">🎥 Video Analysis</div>', unsafe_allow_html=True)
    
    # Look for output videos
    video_files = list(Path(".").glob("output_detection_*.mp4"))
    
    if video_files:
        # Get the most recent video
        latest_video = max(video_files, key=lambda x: x.stat().st_mtime)
        
        st.info(f"Latest processed video: {latest_video.name}")
        
        # Video file selector
        selected_video = st.selectbox(
            "Select video to display:",
            options=video_files,
            format_func=lambda x: x.name
        )
        
        if selected_video:
            try:
                # Display video
                video_file = open(selected_video, 'rb')
                video_bytes = video_file.read()
                st.video(video_bytes)
                
                # Video info
                cap = cv2.VideoCapture(str(selected_video))
                if cap.isOpened():
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    duration = frame_count / fps if fps > 0 else 0
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Duration", f"{duration:.1f} sec")
                    with col2:
                        st.metric("FPS", f"{fps:.1f}")
                    with col3:
                        st.metric("Frames", f"{int(frame_count)}")
                    with col4:
                        st.metric("Resolution", f"{width}x{height}")
                    
                    cap.release()
                    
            except Exception as e:
                st.error(f"Error loading video: {str(e)}")
    else:
        st.info("No processed videos found. Run the monitoring system to generate videos.")

def main():
    """Main dashboard application"""
    
    # Header
    st.markdown('<div class="main-header">🏭 Employee Monitoring Dashboard</div>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Select Page",
        ["Overview", "Detailed Analysis", "Data Explorer", "Heatmaps", "Video Analysis"]
    )
    
    # Load data
    df, json_data, utilization_df, csv_file, json_file = load_activity_data()
    detection_df, detection_file = load_detection_data()
    
    # Data status in sidebar
    st.sidebar.markdown("### Data Status")
    if df is not None:
        st.sidebar.success(f"✅ Activity data loaded")
        st.sidebar.info(f"📄 {csv_file}")
        st.sidebar.info(f"📊 {len(df)} sessions")
    else:
        st.sidebar.warning("⚠️ No activity data found")
        st.sidebar.info("Run the monitoring system to generate data")
    
    if detection_df is not None:
        st.sidebar.success(f"✅ Detection data loaded")
        st.sidebar.info(f"📄 {detection_file}")
        st.sidebar.info(f"🎯 {len(detection_df)} detections")
    else:
        st.sidebar.info("ℹ️ No detection data found")
    
    # Calculate metrics
    if df is not None:
        metrics = calculate_summary_metrics(df, json_data, utilization_df)
    else:
        metrics = {}
    
    # Page content
    if page == "Overview":
        st.markdown("### Real-time monitoring dashboard for industrial employee activity")
        
        if df is not None:
            display_summary_metrics(metrics)
            
            # Quick visualizations
            col1, col2 = st.columns(2)
            
            with col1:
                activity_chart = create_activity_distribution_chart(metrics)
                if activity_chart:
                    st.plotly_chart(activity_chart, use_container_width=True)
            
            with col2:
                machine_chart = create_machine_usage_chart(metrics)
                if machine_chart:
                    st.plotly_chart(machine_chart, use_container_width=True)
        else:
            st.info("No data available. Please run the monitoring system first.")
            
            # Instructions
            st.markdown("""
            ### Getting Started
            
            1. **Run the monitoring system**:
               ```bash
               python run_activity_monitoring.py
               ```
            
            2. **Process your video** to generate activity logs
            
            3. **Refresh this dashboard** to see the results
            """)
    
    elif page == "Detailed Analysis":
        st.markdown("### Comprehensive analysis of operator activity and machine usage")
        
        if df is not None:
            display_summary_metrics(metrics)
            display_visualizations(metrics, df)
        else:
            st.warning("No data available for detailed analysis.")
    
    elif page == "Data Explorer":
        st.markdown("### Explore and filter the raw activity data")
        display_data_table(df)
        
        # Additional data insights
        if df is not None and not df.empty:
            st.markdown("### Data Insights")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Session Statistics")
                st.write(f"**Total sessions:** {len(df)}")
                st.write(f"**Date range:** {df['Entry_Time'].min().date()} to {df['Entry_Time'].max().date()}")
                st.write(f"**Time range:** {df['Entry_Time'].min().time()} to {df['Exit_Time'].max().time()}")
                
            with col2:
                st.markdown("#### Activity Breakdown")
                if 'Dominant_Activity' in df.columns:
                    activity_counts = df['Dominant_Activity'].value_counts()
                    for activity, count in activity_counts.items():
                        percentage = (count / len(df)) * 100
                        st.write(f"**{activity}:** {count} sessions ({percentage:.1f}%)")
    
    elif page == "Heatmaps":
        st.markdown("### Heat map visualizations of operator presence and activity")
        display_heatmaps_section(df)
        
        # Optional 3D visualization
        if df is not None and not df.empty:
            st.markdown("### 3D Zone Visualization")
            try:
                from dashboard_heatmaps import load_zone_coordinates
                zones_data = load_zone_coordinates()
                viz_3d = create_3d_zone_visualization(df, zones_data)
                if viz_3d:
                    st.plotly_chart(viz_3d, use_container_width=True)
                else:
                    st.info("3D visualization not available with current data")
            except Exception as e:
                st.warning(f"3D visualization unavailable: {str(e)}")
    
    elif page == "Video Analysis":
        st.markdown("### Video playback with activity overlays")
        display_video_section()
    
    # Footer
    st.markdown("---")
    st.markdown("*Dashboard powered by Streamlit | Employee Monitoring System v1.0*")

if __name__ == "__main__":
    main() 