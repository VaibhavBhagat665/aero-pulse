"""
Streamlit dashboard for AERO-PULSE monitoring.

Provides:
- Real-time RUL predictions
- Fleet health overview
- Model performance metrics
- Drift monitoring alerts
- Maintenance schedule viewer
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import requests
from datetime import datetime, timedelta


# Page config
st.set_page_config(
    page_title="AERO-PULSE Dashboard",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.title("✈️ AERO-PULSE Dashboard")
st.markdown("**Real-time Turbofan Engine Health Monitoring**")

# Sidebar
st.sidebar.header("Configuration")
api_url = st.sidebar.text_input("API URL", "http://localhost:8000")
refresh_rate = st.sidebar.slider("Refresh Rate (seconds)", 5, 60, 30)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🏥 Fleet Health", 
    "📊 Model Performance", 
    "⚠️ Alerts & Drift",
    "📅 Maintenance Schedule"
])

# Tab 1: Fleet Health Overview
with tab1:
    st.header("Fleet Health Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Assets", "50", delta=None)
    
    with col2:
        st.metric("Critical (S4)", "2", delta="+1", delta_color="inverse")
    
    with col3:
        st.metric("Warning (S3)", "5", delta="-2", delta_color="normal")
    
    with col4:
        st.metric("Healthy (S0-S2)", "43", delta="+1", delta_color="normal")
    
    # Fleet status distribution
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.subheader("RUL Distribution")
        
        # Mock data
        np.random.seed(42)
        fleet_data = pd.DataFrame({
            'asset_id': [f'TF-{i:03d}' for i in range(50)],
            'rul': np.random.exponential(80, 50),
            'health_state': np.random.choice(['S0', 'S1', 'S2', 'S3', 'S4'], 50, p=[0.5, 0.2, 0.2, 0.08, 0.02])
        })
        
        fig = px.histogram(
            fleet_data, 
            x='rul', 
            color='health_state',
            nbins=20,
            labels={'rul': 'Remaining Useful Life (cycles)', 'count': 'Number of Assets'},
            color_discrete_map={
                'S0': '#00CC96',
                'S1': '#19D3F3',
                'S2': '#FFA15A',
                'S3': '#FF6692',
                'S4': '#EF553B'
            }
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col_right:
        st.subheader("Health State Distribution")
        
        state_counts = fleet_data['health_state'].value_counts()
        
        fig = go.Figure(data=[go.Pie(
            labels=state_counts.index,
            values=state_counts.values,
            hole=0.4,
            marker=dict(colors=['#00CC96', '#19D3F3', '#FFA15A', '#FF6692', '#EF553B'])
        )])
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Critical assets table
    st.subheader("🚨 Critical Assets Requiring Attention")
    
    critical = fleet_data[fleet_data['health_state'].isin(['S3', 'S4'])].sort_values('rul')
    critical['action'] = critical['health_state'].map({
        'S3': 'Schedule Maintenance',
        'S4': 'URGENT - Immediate Action'
    })
    
    st.dataframe(
        critical[['asset_id', 'rul', 'health_state', 'action']],
        use_container_width=True,
        hide_index=True
    )

# Tab 2: Model Performance
with tab2:
    st.header("Model Performance Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("RMSE", "12.34", delta="-0.5", delta_color="inverse")
    
    with col2:
        st.metric("MAE", "9.87", delta="-0.3", delta_color="inverse")
    
    with col3:
        st.metric("PHM Score", "234.5", delta="-15", delta_color="inverse")
    
    with col4:
        st.metric("Coverage", "91.2%", delta="+1.2%", delta_color="normal")
    
    # Prediction accuracy over time
    st.subheader("Prediction Accuracy Over Time")
    
    dates = pd.date_range(end=datetime.now(), periods=30, freq='D')
    accuracy_data = pd.DataFrame({
        'date': dates,
        'rmse': 12 + np.random.randn(30) * 2,
        'mae': 10 + np.random.randn(30) * 1.5,
        'phm_score': 240 + np.random.randn(30) * 20
    })
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=accuracy_data['date'], y=accuracy_data['rmse'], 
                            mode='lines+markers', name='RMSE'))
    fig.add_trace(go.Scatter(x=accuracy_data['date'], y=accuracy_data['mae'], 
                            mode='lines+markers', name='MAE'))
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Error Metric",
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Model comparison
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("Model Comparison")
        
        model_perf = pd.DataFrame({
            'Model': ['LightGBM', 'TCN-BiLSTM', 'Ensemble'],
            'RMSE': [13.5, 14.2, 12.3],
            'MAE': [10.5, 11.0, 9.9],
            'PHM Score': [245, 258, 235]
        })
        
        st.dataframe(model_perf, use_container_width=True, hide_index=True)
    
    with col_right:
        st.subheader("Confidence Calibration")
        
        # Calibration plot
        predicted_prob = np.linspace(0, 1, 11)
        observed_freq = predicted_prob + np.random.randn(11) * 0.05
        observed_freq = np.clip(observed_freq, 0, 1)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=predicted_prob, y=observed_freq, 
                                mode='markers', name='Actual'))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], 
                                mode='lines', name='Perfect Calibration', 
                                line=dict(dash='dash', color='gray')))
        fig.update_layout(
            xaxis_title="Predicted Coverage",
            yaxis_title="Observed Coverage",
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)

# Tab 3: Alerts & Drift
with tab3:
    st.header("⚠️ Alerts & Drift Detection")
    
    # Active alerts
    st.subheader("Active Alerts")
    
    alerts = pd.DataFrame({
        'timestamp': [datetime.now() - timedelta(hours=i) for i in range(5)],
        'severity': ['Critical', 'Warning', 'Warning', 'Info', 'Warning'],
        'type': ['Drift Detected', 'Low Confidence', 'Model Degradation', 'New Asset', 'High RUL Variance'],
        'message': [
            'Feature T24 shows significant drift (PSI=0.25)',
            'Asset TF-042 prediction confidence below 70%',
            'Model RMSE increased by 15% over last week',
            'New asset TF-051 added to fleet',
            'Asset TF-033 RUL variance exceeds threshold'
        ]
    })
    
    # Color code by severity
    def color_severity(val):
        colors = {
            'Critical': 'background-color: #ffcccc',
            'Warning': 'background-color: #fff4cc',
            'Info': 'background-color: #e6f7ff'
        }
        return colors.get(val, '')
    
    styled_alerts = alerts.style.applymap(color_severity, subset=['severity'])
    st.dataframe(styled_alerts, use_container_width=True, hide_index=True)
    
    # Drift monitoring
    st.subheader("Feature Drift Monitoring")
    
    drift_data = pd.DataFrame({
        'feature': ['T24', 'T30', 'T50', 'P2', 'P15', 'Nf', 'Nc', 'epr'],
        'psi': [0.25, 0.08, 0.12, 0.05, 0.19, 0.03, 0.07, 0.15],
        'status': ['High', 'Low', 'Moderate', 'Low', 'Moderate', 'Low', 'Low', 'Moderate']
    })
    
    fig = px.bar(
        drift_data, 
        x='feature', 
        y='psi',
        color='status',
        labels={'psi': 'Population Stability Index', 'feature': 'Feature'},
        color_discrete_map={
            'Low': '#00CC96',
            'Moderate': '#FFA15A',
            'High': '#EF553B'
        }
    )
    fig.add_hline(y=0.1, line_dash="dash", line_color="orange", 
                 annotation_text="Moderate Threshold")
    fig.add_hline(y=0.2, line_dash="dash", line_color="red", 
                 annotation_text="High Threshold")
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

# Tab 4: Maintenance Schedule
with tab4:
    st.header("📅 Maintenance Schedule")
    
    # Timeline view
    st.subheader("Upcoming Maintenance")
    
    schedule = pd.DataFrame({
        'asset_id': [f'TF-{i:03d}' for i in [12, 23, 42, 7, 33]],
        'task': ['Inspection', 'Bearing Replacement', 'Critical Repair', 'Routine Service', 'Bearing Replacement'],
        'scheduled_date': [
            datetime.now() + timedelta(days=2),
            datetime.now() + timedelta(days=5),
            datetime.now() + timedelta(days=1),
            datetime.now() + timedelta(days=10),
            datetime.now() + timedelta(days=7)
        ],
        'priority': ['Medium', 'High', 'Critical', 'Low', 'High'],
        'estimated_hours': [4, 8, 12, 2, 8],
        'crew_assigned': ['Crew A', 'Crew B', 'Crew A+C', 'Crew C', 'Crew B']
    })
    
    schedule = schedule.sort_values('scheduled_date')
    
    st.dataframe(
        schedule.style.applymap(
            lambda x: 'background-color: #ffcccc' if x == 'Critical' else (
                'background-color: #fff4cc' if x == 'High' else ''
            ),
            subset=['priority']
        ),
        use_container_width=True,
        hide_index=True
    )
    
    # Gantt chart
    st.subheader("Maintenance Timeline")
    
    fig = px.timeline(
        schedule, 
        x_start='scheduled_date',
        x_end=[d + timedelta(hours=h) for d, h in zip(schedule['scheduled_date'], schedule['estimated_hours'])],
        y='asset_id',
        color='priority',
        hover_data=['task', 'crew_assigned'],
        color_discrete_map={
            'Critical': '#EF553B',
            'High': '#FF6692',
            'Medium': '#FFA15A',
            'Low': '#00CC96'
        }
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Cost summary
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Scheduled Maintenance Cost", "$125,000")
    
    with col2:
        st.metric("Potential Cost Avoidance", "$450,000")
    
    with col3:
        st.metric("RoI This Quarter", "260%")

# Footer
st.markdown("---")
st.markdown("**AERO-PULSE** | Predictive Maintenance Dashboard | Last updated: " + 
           datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


# Auto-refresh
if st.sidebar.checkbox("Auto-refresh", value=False):
    import time
    time.sleep(refresh_rate)
    st.rerun()
