"""
Heatmap Visualization Module for Employee Monitoring Dashboard

This module provides heatmap visualizations for operator presence and activity
in different machine zones.

Author: AI Assistant
Date: 2025
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from datetime import datetime, timedelta
import json
from pathlib import Path

def load_zone_coordinates():
    """Load zone coordinates from machine_zones.json"""
    try:
        with open('config/machine_zones.json', 'r') as f:
            zones = json.load(f)
        return zones
    except FileNotFoundError:
        return {}

def create_zone_heatmap(df, zones_data):
    """Create a heatmap showing operator presence in different zones"""
    if df is None or df.empty or not zones_data:
        return None
    
    # Calculate zone usage statistics
    zone_stats = df.groupby('Machine_ID').agg({
        'Duration_Minutes': 'sum',
        'Person_ID': 'count'
    }).rename(columns={'Person_ID': 'visit_count'})
    
    if zone_stats.empty:
        return None
    
    # Create heatmap data
    zone_names = list(zone_stats.index)
    duration_values = zone_stats['Duration_Minutes'].values
    visit_values = zone_stats['visit_count'].values
    
    # Normalize values for color intensity
    max_duration = max(duration_values) if duration_values.size > 0 else 1
    max_visits = max(visit_values) if visit_values.size > 0 else 1
    
    # Create figure with subplots
    from plotly.subplots import make_subplots
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Zone Usage Time (minutes)', 'Zone Visit Frequency'),
        specs=[[{"type": "xy"}, {"type": "xy"}]]
    )
    
    # Duration heatmap
    fig.add_trace(
        go.Heatmap(
            z=[duration_values],
            x=zone_names,
            y=['Duration'],
            colorscale='Reds',
            text=[[f"{val:.1f} min" for val in duration_values]],
            texttemplate="%{text}",
            textfont={"size": 12},
            showscale=True,
            colorbar=dict(x=0.4)
        ),
        row=1, col=1
    )
    
    # Visit frequency heatmap
    fig.add_trace(
        go.Heatmap(
            z=[visit_values],
            x=zone_names,
            y=['Visits'],
            colorscale='Blues',
            text=[[f"{val} visits" for val in visit_values]],
            texttemplate="%{text}",
            textfont={"size": 12},
            showscale=True,
            colorbar=dict(x=1.0)
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        title_text="Zone Activity Heatmaps",
        height=300
    )
    
    return fig

def create_temporal_heatmap(df):
    """Create a temporal heatmap showing activity over time"""
    if df is None or df.empty:
        return None
    
    # Extract hour from entry time
    df_copy = df.copy()
    df_copy['hour'] = df_copy['Entry_Time'].dt.hour
    df_copy['day'] = df_copy['Entry_Time'].dt.day
    
    # Create pivot table for heatmap
    temporal_data = df_copy.groupby(['day', 'hour']).agg({
        'Duration_Minutes': 'sum',
        'Person_ID': 'count'
    }).reset_index()
    
    if temporal_data.empty:
        return None
    
    # Create pivot for heatmap
    heatmap_data = temporal_data.pivot(index='day', columns='hour', values='Duration_Minutes')
    heatmap_data = heatmap_data.fillna(0)
    
    fig = go.Figure(data=go.Heatmap(
        z=heatmap_data.values,
        x=heatmap_data.columns,
        y=heatmap_data.index,
        colorscale='Viridis',
        hovertemplate='Day %{y}<br>Hour %{x}<br>Duration: %{z:.1f} min<extra></extra>'
    ))
    
    fig.update_layout(
        title='Activity Intensity by Time',
        xaxis_title='Hour of Day',
        yaxis_title='Day',
        height=400
    )
    
    return fig

def create_operator_heatmap(df):
    """Create heatmap showing operator activity distribution"""
    if df is None or df.empty:
        return None
    
    # Create operator vs machine heatmap
    operator_machine = df.groupby(['Person_ID', 'Machine_ID']).agg({
        'Duration_Minutes': 'sum'
    }).reset_index()
    
    if operator_machine.empty:
        return None
    
    # Pivot for heatmap
    heatmap_data = operator_machine.pivot(index='Person_ID', columns='Machine_ID', values='Duration_Minutes')
    heatmap_data = heatmap_data.fillna(0)
    
    fig = go.Figure(data=go.Heatmap(
        z=heatmap_data.values,
        x=heatmap_data.columns,
        y=[f"Person {pid}" for pid in heatmap_data.index],
        colorscale='RdYlBu_r',
        text=[[f"{val:.1f}" if val > 0 else "" for val in row] for row in heatmap_data.values],
        texttemplate="%{text}",
        textfont={"size": 10},
        hovertemplate='%{y}<br>%{x}<br>Duration: %{z:.1f} min<extra></extra>'
    ))
    
    fig.update_layout(
        title='Operator-Machine Usage Matrix',
        xaxis_title='Machine Zone',
        yaxis_title='Operator',
        height=400
    )
    
    return fig

def create_activity_state_heatmap(df):
    """Create heatmap showing activity states across operators and machines"""
    if df is None or df.empty:
        return None
    
    # Calculate activity percentages
    activity_data = []
    
    for _, row in df.iterrows():
        total_time = row['Duration_Minutes'] * 60  # Convert to seconds
        if total_time > 0:
            working_pct = (row['Working_Time_Seconds'] / total_time) * 100
            idle_pct = (row['Idle_Time_Seconds'] / total_time) * 100
            sitting_pct = (row['Sitting_Time_Seconds'] / total_time) * 100
            
            activity_data.append({
                'Person_Machine': f"P{row['Person_ID']}-{row['Machine_ID']}",
                'Working': working_pct,
                'Idle': idle_pct,
                'Sitting': sitting_pct
            })
    
    if not activity_data:
        return None
    
    activity_df = pd.DataFrame(activity_data)
    
    # Create stacked bar chart as heatmap alternative
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Working',
        x=activity_df['Person_Machine'],
        y=activity_df['Working'],
        marker_color='#2ecc71'
    ))
    
    fig.add_trace(go.Bar(
        name='Idle',
        x=activity_df['Person_Machine'],
        y=activity_df['Idle'],
        marker_color='#f39c12'
    ))
    
    fig.add_trace(go.Bar(
        name='Sitting',
        x=activity_df['Person_Machine'],
        y=activity_df['Sitting'],
        marker_color='#e74c3c'
    ))
    
    fig.update_layout(
        title='Activity State Distribution by Person-Machine',
        barmode='stack',
        xaxis_title='Person-Machine Combination',
        yaxis_title='Percentage (%)',
        height=400,
        xaxis={'tickangle': 45}
    )
    
    return fig

def display_heatmaps_section(df):
    """Display all heatmap visualizations"""
    st.markdown('<div class="section-header">🔥 Activity Heatmaps</div>', unsafe_allow_html=True)
    
    if df is None or df.empty:
        st.warning("No data available for heatmap generation.")
        return
    
    # Load zone data
    zones_data = load_zone_coordinates()
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Zone activity heatmap
        zone_heatmap = create_zone_heatmap(df, zones_data)
        if zone_heatmap:
            st.plotly_chart(zone_heatmap, use_container_width=True)
        else:
            st.info("Zone heatmap not available")
    
    with col2:
        # Temporal heatmap
        temporal_heatmap = create_temporal_heatmap(df)
        if temporal_heatmap:
            st.plotly_chart(temporal_heatmap, use_container_width=True)
        else:
            st.info("Temporal heatmap not available")
    
    # Operator heatmap (full width)
    operator_heatmap = create_operator_heatmap(df)
    if operator_heatmap:
        st.plotly_chart(operator_heatmap, use_container_width=True)
    
    # Activity state heatmap (full width)
    activity_heatmap = create_activity_state_heatmap(df)
    if activity_heatmap:
        st.plotly_chart(activity_heatmap, use_container_width=True)

def create_3d_zone_visualization(df, zones_data):
    """Create 3D visualization of zone activity (bonus feature)"""
    if df is None or df.empty or not zones_data:
        return None
    
    # This would require zone coordinate data to be properly formatted
    # For now, create a simplified 3D scatter plot
    
    zone_stats = df.groupby('Machine_ID').agg({
        'Duration_Minutes': 'sum',
        'Person_ID': 'count',
        'Working_Time_Seconds': 'sum'
    }).reset_index()
    
    if zone_stats.empty:
        return None
    
    fig = go.Figure(data=[go.Scatter3d(
        x=zone_stats['Duration_Minutes'],
        y=zone_stats['Person_ID'],
        z=zone_stats['Working_Time_Seconds'] / 60,  # Convert to minutes
        mode='markers+text',
        text=zone_stats['Machine_ID'],
        textposition='top center',
        marker=dict(
            size=zone_stats['Duration_Minutes'] * 2,
            color=zone_stats['Working_Time_Seconds'],
            colorscale='Viridis',
            opacity=0.8,
            colorbar=dict(title="Working Time (seconds)")
        )
    )])
    
    fig.update_layout(
        title='3D Zone Activity Visualization',
        scene=dict(
            xaxis_title='Total Duration (minutes)',
            yaxis_title='Number of Visits',
            zaxis_title='Working Time (minutes)'
        ),
        height=500
    )
    
    return fig 