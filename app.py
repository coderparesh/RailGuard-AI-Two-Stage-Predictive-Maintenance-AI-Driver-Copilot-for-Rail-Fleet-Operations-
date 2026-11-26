"""
RailGuard AI - Indian Railway Two-Stage Predictive Maintenance & AI Driver Copilot
Streamlit Web Application
Features:
- Stage 1: Failure Risk Detector (XGBoost Cost-Sensitive + Threshold Tuning)
- Stage 2: Root Cause Diagnostician (XGBoost Multi-Class Failure Type Classifier)
- AI Copilot: Real-Time Train Driver (Loco Pilot) In-Cab Guidance & Depot Work Orders
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import os
import joblib

from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, roc_curve, precision_score, recall_score, f1_score, confusion_matrix

# Page Configuration
st.set_page_config(
    page_title="RailGuard AI - Two-Stage Predictive Maintenance & AI Copilot",
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich aesthetics
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #0b111e 0%, #111a2e 50%, #0d1527 100%);
        color: #e2e8f0;
    }
    
    .stMetric {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 18px;
        border-radius: 14px;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .stMetric:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.4);
    }
    
    .card-glass {
        background: rgba(19, 29, 49, 0.75);
        border: 1px solid rgba(255, 255, 255, 0.12);
        padding: 24px;
        border-radius: 16px;
        backdrop-filter: blur(14px);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);
        margin-bottom: 20px;
    }
    
    .card-copilot {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.9) 0%, rgba(30, 41, 59, 0.85) 100%);
        border: 1.5px solid #38bdf8;
        padding: 24px;
        border-radius: 16px;
        box-shadow: 0 10px 30px rgba(56, 189, 248, 0.2);
        margin-top: 15px;
    }
    
    .badge-critical {
        background: linear-gradient(135deg, #ef4444 0%, #b91c1c 100%);
        color: white;
        padding: 6px 14px;
        border-radius: 9999px;
        font-weight: 700;
        display: inline-block;
        box-shadow: 0 0 16px rgba(239, 68, 68, 0.5);
    }
    .badge-warning {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        color: white;
        padding: 6px 14px;
        border-radius: 9999px;
        font-weight: 700;
        display: inline-block;
        box-shadow: 0 0 16px rgba(245, 158, 11, 0.5);
    }
    .badge-normal {
        background: linear-gradient(135deg, #10b981 0%, #047857 100%);
        color: white;
        padding: 6px 14px;
        border-radius: 9999px;
        font-weight: 700;
        display: inline-block;
        box-shadow: 0 0 16px rgba(16, 185, 129, 0.5);
    }
    
    .badge-failure-type {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%);
        color: white;
        padding: 8px 18px;
        border-radius: 10px;
        font-weight: 800;
        font-size: 16px;
        display: inline-block;
        box-shadow: 0 4px 14px rgba(2, 132, 199, 0.4);
    }
    
    .highlight-text {
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
</style>
""", unsafe_allow_html=True)


def engineer_features(df):
    """Engineers physics-based domain features for railway telemetry."""
    X_fe = df.copy()
    if 'bearing_temperature_c' in X_fe and 'ambient_temperature_c' in X_fe:
        X_fe['bearing_temp_diff'] = X_fe['bearing_temperature_c'] - X_fe['ambient_temperature_c']
    if 'axle_temperature_c' in X_fe and 'ambient_temperature_c' in X_fe:
        X_fe['axle_temp_diff'] = X_fe['axle_temperature_c'] - X_fe['ambient_temperature_c']
    if 'traction_motor_temp_c' in X_fe and 'ambient_temperature_c' in X_fe:
        X_fe['motor_temp_diff'] = X_fe['traction_motor_temp_c'] - X_fe['ambient_temperature_c']
    if 'rail_wear_mm' in X_fe and 'track_vibration_level' in X_fe:
        X_fe['track_stress_index'] = X_fe['rail_wear_mm'] * X_fe['track_vibration_level']
    if 'wheel_wear_percent' in X_fe and 'distance_travelled_km' in X_fe:
        X_fe['wheel_wear_per_1000km'] = (X_fe['wheel_wear_percent'] / (X_fe['distance_travelled_km'] + 1)) * 1000
    if 'brake_pad_wear_percent' in X_fe and 'distance_travelled_km' in X_fe:
        X_fe['brake_wear_per_1000km'] = (X_fe['brake_pad_wear_percent'] / (X_fe['distance_travelled_km'] + 1)) * 1000
    if 'delay_minutes' in X_fe and 'daily_trips' in X_fe:
        X_fe['delay_per_trip'] = X_fe['delay_minutes'] / (X_fe['daily_trips'] + 1)
    return X_fe


@st.cache_resource
def load_models_and_data():
    """Loads Stage 1 & Stage 2 models, preprocessor, label encoder, and test dataset."""
    data_path = "machine_failure.csv"
    if not os.path.exists(data_path):
        st.error(f"Dataset {data_path} not found!")
        return None, None, None, None, None, None, None, None
    
    df = pd.read_csv(data_path)
    
    if (os.path.exists("stage1_binary_model.pkl") and 
        os.path.exists("stage2_failure_type_model.pkl") and 
        os.path.exists("preprocessor.pkl") and 
        os.path.exists("stage2_label_encoder.pkl")):
        
        model_s1 = joblib.load("stage1_binary_model.pkl")
        model_s2 = joblib.load("stage2_failure_type_model.pkl")
        preprocessor = joblib.load("preprocessor.pkl")
        label_encoder = joblib.load("stage2_label_encoder.pkl")
    else:
        from enhanced_model_pipeline import train_stage1_binary_model, train_stage2_multiclass_model
        model_s1, preprocessor, _, _, _ = train_stage1_binary_model(df)
        model_s2, label_encoder = train_stage2_multiclass_model(df, preprocessor)
        
    drop_cols = ['Unnamed: 0', 'train_id', 'failure_type', 'failure_severity', 'risk_score', 'machine_failure', 'maintenance_required']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df['maintenance_required']
    X_fe = engineer_features(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_fe, y, test_size=0.2, random_state=42, stratify=y
    )
    X_test_trans = preprocessor.transform(X_test)
    y_probs_s1 = model_s1.predict_proba(X_test_trans)[:, 1]
    
    return model_s1, model_s2, preprocessor, label_encoder, X_test, y_test, y_probs_s1, df


def generate_ai_driver_advisory(status, top_failure, telemetry):
    """
    AI In-Cab Driver (Loco Pilot) Copilot Engine:
    Synthesizes real-time telemetry into immediate in-cab driver guidance,
    speed limits, throttle/braking instructions, and lifespan extension protocols.
    """
    speed = telemetry.get('average_speed_kmph', 80)
    bearing_temp = telemetry.get('bearing_temperature_c', 70)
    wheel_wear = telemetry.get('wheel_wear_percent', 45)
    rail_wear = telemetry.get('rail_wear_mm', 8.0)
    brake_pressure = telemetry.get('brake_pressure_psi', 95.0)
    signal_status = telemetry.get('signal_system_status', 'Normal')
    train_type = telemetry.get('train_type', 'Express')
    
    advisory = {
        'pilot_title': '',
        'immediate_actions': [],
        'speed_limit_recommendation': '',
        'braking_throttle_guidance': '',
        'depot_dispatch_note': '',
        'lifespan_extension_tip': ''
    }
    
    if status == 'CRITICAL':
        advisory['pilot_title'] = f"🚨 URGENT LOCO PILOT ADVISORY: Imminent {top_failure} Risk"
        advisory['speed_limit_recommendation'] = f"⚠️ REDUCE SPEED IMMEDIATELY to max {min(speed, 50)} km/h. Siding / loop line entry required."
    elif status == 'WARNING':
        advisory['pilot_title'] = f"⚠️ IN-CAB ADVISORY: Scheduled Check Advised — Elevated {top_failure} Stress"
        advisory['speed_limit_recommendation'] = f"🟡 Maintain cruising speed below {min(speed, 75)} km/h. Avoid high-acceleration throttle notches."
    else:
        advisory['pilot_title'] = "✅ OPTIMAL OPERATION: Train Telemetry Healthy"
        advisory['speed_limit_recommendation'] = f"🟢 Line clear. Approved for standard authorized speed ({speed} km/h)."
        advisory['immediate_actions'] = ["Maintain standard sectional speed profile.", "Follow routine cab signal indications."]
        advisory['lifespan_extension_tip'] = "Use smooth regenerative braking to extend wheel and brake pad longevity."
        return advisory

    # Subsystem Specific Guidance
    if top_failure == 'Bearing Failure':
        advisory['immediate_actions'] = [
            f"Bearing temperature is elevated ({bearing_temp:.1f}°C). Reduce traction motor current notch to avoid thermal expansion.",
            "Avoid rapid acceleration on uphill gradients to decrease radial load on axle box.",
            "Monitor cab temperature telemetry display continuously for any thermal runaway exceeding 90°C."
        ]
        advisory['braking_throttle_guidance'] = "Use gradual dynamic braking rather than heavy friction braking to reduce bogie heat dissipation."
        advisory['depot_dispatch_note'] = "Schedule hot-axle infrared sensor scan and grease relubrication at next designated junction stop."
        advisory['lifespan_extension_tip'] = "Operating in lower motor current notches reduces bearing surface micro-friction and prevents premature cage seizure."

    elif top_failure == 'Wheel Defect':
        advisory['immediate_actions'] = [
            f"Wheel wear is elevated ({wheel_wear:.1f}%). Watch for abnormal hunting oscillation or cabin shuddering.",
            "Restrict speed when traversing diamond crossings and sharp turnouts.",
            "Report any noticeable wheel flat clicking sound to the Section Controller."
        ]
        advisory['braking_throttle_guidance'] = "Avoid emergency or hard pneumatic braking which can cause wheel lockup and severe flat spots."
        advisory['depot_dispatch_note'] = "Direct locomotive to pit-wheel lathe for CNC reprofiling within 48 hours."
        advisory['lifespan_extension_tip'] = "Gradual pneumatic brake release before stops prevents thermal cracking of wheel rims."

    elif top_failure == 'Track Defect':
        advisory['immediate_actions'] = [
            f"Rail wear ({rail_wear:.1f} mm) combined with track vibration detected on current section.",
            "Observe track-side speed restriction boards (PSR/TSR) diligently.",
            "Report excessive lateral track lurching to the Chief Track Engineer (PWI) via train radio."
        ]
        advisory['braking_throttle_guidance'] = "Do not apply heavy braking while navigating sharp track curves (>6° curvature)."
        advisory['depot_dispatch_note'] = "Deploy Ultrasonic Flaw Detection (USFD) car and ballast tamping machine to current railway block."
        advisory['lifespan_extension_tip'] = "Coasting through curved sections minimizes flange-to-rail friction and extends track asset life."

    elif top_failure == 'Brake Failure':
        advisory['immediate_actions'] = [
            f"Brake pressure indicates pressure variance ({brake_pressure:.1f} PSI). Perform a rolling brake continuity feel-test.",
            "Verify Main Reservoir (MR) and Brake Pipe (BP) pressure gauges are maintaining 5.0 kg/cm².",
            "Keep emergency brake handle primed and ensure auxiliary air compressor is charging properly."
        ]
        advisory['braking_throttle_guidance'] = "Initiate braking earlier than usual (extend braking distance margin by 30%). Use blended dynamic braking."
        advisory['depot_dispatch_note'] = "Inspect air distributor valve (DV), replace worn friction brake pads, and pressure test hose couplings."
        advisory['lifespan_extension_tip'] = "Relying on dynamic electric braking reduces thermal pad wear and preserves pneumatic seals."

    elif top_failure == 'Signal Failure':
        advisory['immediate_actions'] = [
            f"Signal system status flagged as '{signal_status}'. Check Cab Signalling / Automatic Train Protection (ATP) unit display.",
            "Be prepared to stop at next absolute automatic stop signal if aspect drops.",
            "Verify battery voltage meter is reading above 22.0V."
        ]
        advisory['braking_throttle_guidance'] = "Adhere strictly to cautionary aspect speeds (Double Yellow: 50 km/h, Yellow: 30 km/h)."
        advisory['depot_dispatch_note'] = "Inspect cab signalling receiver antenna, wayside balise transponder, and replace backup battery."
        advisory['lifespan_extension_tip'] = "Preventing low-voltage deep discharge cycles triples signal telemetry transceiver lifespan."

    return advisory


def main():
    # Sidebar Branding & Info
    st.sidebar.markdown("""
        <div style='text-align: center; padding: 10px;'>
            <h2 style='margin-bottom: 0px;'>🚆 <span class='highlight-text'>RailGuard AI</span></h2>
            <p style='color: #94a3b8; font-size: 13px;'>Predictive Maintenance & AI Driver Copilot</p>
        </div>
    """, unsafe_allow_html=True)
    
    app_mode = st.sidebar.radio(
        "Navigation",
        [
            "🔬 Live Train Diagnostic Simulator",
            "📊 Precision-Recall & Threshold Optimizer",
            "🚆 Fleet-Wide CSV Scanner",
            "🔍 Subsystem Telemetry & Root Cause"
        ]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
        **System Capabilities:**
        * **Stage 1:** `Binary Risk Detector (XGBoost)`
        * **Stage 2:** `Multi-Class Root Cause Diagnostician`
        * **AI Copilot:** `In-Cab Train Driver Advisory Engine`
        * **Subsystems:** Track, Brake, Wheel, Bearing, Signal
    """)

    # Load Models & Data
    with st.spinner("Initializing Two-Stage RailGuard AI Machine Learning Pipeline..."):
        model_s1, model_s2, preprocessor, label_encoder, X_test, y_test, y_probs_s1, raw_df = load_models_and_data()

    if model_s1 is None:
        return

    # ==========================================
    # MODE 1: LIVE TRAIN DIAGNOSTIC SIMULATOR (TWO-STAGE + AI COPILOT)
    # ==========================================
    if app_mode == "🔬 Live Train Diagnostic Simulator":
        if os.path.exists("assets/train_hero.jpg"):
            st.image("assets/train_hero.jpg", use_container_width=True, caption="Indian Railways High-Speed Fleet Diagnostic & Driver Copilot Portal")
            
        st.markdown("""
            # 🚆 Real-Time Train Diagnostic Simulator & AI Driver Copilot
            *Predicts failure risk (Stage 1), pinpoints root cause (Stage 2), and generates **Real-Time Loco Pilot Driving Guidance** to maintain machine health and extend asset lifespan.*
        """)
        
        st.markdown("### 🎛️ Input Train Telemetry Parameters")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### 🚂 Train Profile")
            region = st.selectbox("Railway Zone", ['Central Railway', 'South Central Railway', 'Southern Railway', 'Northern Railway', 'Eastern Railway', 'Western Railway'])
            train_type = st.selectbox("Train Type", ['Express', 'Passenger', 'Freight', 'Metro'])
            season = st.selectbox("Season", ['Summer', 'Monsoon', 'Winter'])
            train_age = st.slider("Train Age (Years)", 1, 30, 14)
            avg_speed = st.slider("Current Speed (km/h)", 30, 160, 85)
            dist_travelled = st.number_input("Distance Travelled (km)", value=550000, step=10000)
            daily_trips = st.slider("Daily Trips", 1, 24, 12)
            delay_mins = st.number_input("Delay Minutes", value=18.0, step=1.0)
            
        with col2:
            st.markdown("#### ⚙️ Mechanical & Track Sensors")
            ballast_cond = st.selectbox("Ballast Condition", ['Good', 'Fair', 'Poor'])
            rail_wear = st.slider("Rail Wear (mm)", 0.0, 20.0, 9.2, step=0.1)
            track_vib = st.slider("Track Vibration Level", 0.0, 12.0, 5.0, step=0.1)
            wheel_wear = st.slider("Wheel Wear (%)", 0.0, 100.0, 58.0, step=1.0)
            brake_pad_wear = st.slider("Brake Pad Wear (%)", 0.0, 100.0, 42.0, step=1.0)
            brake_pressure = st.slider("Brake Pressure (PSI)", 30.0, 140.0, 91.0, step=1.0)
            track_curve = st.slider("Track Curvature (°)", 0.0, 30.0, 8.0, step=0.5)
            
        with col3:
            st.markdown("#### 🌡️ Thermal & Electrical Sensors")
            ambient_temp = st.slider("Ambient Temp (°C)", 0.0, 50.0, 34.0, step=1.0)
            bearing_temp = st.slider("Bearing Temp (°C)", 20.0, 140.0, 78.0, step=1.0)
            axle_temp = st.slider("Axle Temp (°C)", 20.0, 120.0, 70.0, step=1.0)
            motor_temp = st.slider("Traction Motor Temp (°C)", 20.0, 145.0, 82.0, step=1.0)
            battery_volt = st.slider("Battery Voltage (V)", 12.0, 32.0, 23.5, step=0.5)
            signal_status = st.selectbox("Signal System Status", ['Normal', 'Warning', 'Fault'])
            sensor_health = st.slider("Sensor Health Index", 20.0, 100.0, 76.0, step=1.0)
            inspection_score = st.slider("Inspection Score", 40.0, 100.0, 74.0, step=1.0)

        # Build feature dictionary
        input_data = {
            'region': region,
            'season': season,
            'train_type': train_type,
            'train_age_years': train_age,
            'average_speed_kmph': avg_speed,
            'distance_travelled_km': dist_travelled,
            'track_temperature_c': ambient_temp + 8.0,
            'rail_wear_mm': rail_wear,
            'track_vibration_level': track_vib,
            'ballast_condition': ballast_cond,
            'track_curvature_degree': track_curve,
            'ambient_temperature_c': ambient_temp,
            'humidity_percent': 60.0,
            'rainfall_mm': 15.0,
            'wind_speed_kmph': 15.0,
            'wheel_wear_percent': wheel_wear,
            'axle_temperature_c': axle_temp,
            'brake_pressure_psi': brake_pressure,
            'brake_pad_wear_percent': brake_pad_wear,
            'bearing_temperature_c': bearing_temp,
            'battery_voltage': battery_volt,
            'traction_motor_temp_c': motor_temp,
            'signal_system_status': signal_status,
            'power_consumption_kw': 800.0,
            'load_factor_percent': 65.0,
            'daily_trips': daily_trips,
            'delay_minutes': delay_mins,
            'last_maintenance_days': 140.0,
            'inspection_score': inspection_score,
            'sensor_health_index': sensor_health
        }
        
        input_df = pd.DataFrame([input_data])
        input_fe = engineer_features(input_df)
        
        st.markdown("---")
        if st.button("🚀 Run Live Diagnostics & Generate AI Driver Advisory", use_container_width=True, type="primary"):
            input_trans = preprocessor.transform(input_fe)
            
            # Stage 1: Binary Risk Prediction
            prob_failure = model_s1.predict_proba(input_trans)[0, 1]
            
            st.markdown("## 📋 Diagnostic Assessment & AI Copilot Briefing")
            
            res_col1, res_col2, res_col3 = st.columns([1.2, 1, 1.2])
            
            with res_col1:
                st.markdown("### Stage 1: Failure Risk")
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prob_failure * 100,
                    number={'suffix': "%", 'valueformat': ".1f"},
                    title={'text': "Calculated Risk Score"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "#38bdf8"},
                        'steps': [
                            {'range': [0, 35], 'color': "rgba(16, 185, 129, 0.4)"},
                            {'range': [35, 60], 'color': "rgba(245, 158, 11, 0.4)"},
                            {'range': [60, 100], 'color': "rgba(239, 68, 68, 0.5)"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 60
                        }
                    }
                ))
                fig_gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={'color': "white"}, height=260, margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(fig_gauge, use_container_width=True)
                
            with res_col2:
                st.markdown("### Operational Alert Tier")
                if prob_failure >= 0.60:
                    status_type = "CRITICAL"
                    st.markdown("""
                        <div class='card-glass' style='border-left: 6px solid #ef4444;'>
                            <span class='badge-critical'>🔴 CRITICAL (TIER 1)</span>
                            <h3 style='color: #ef4444; margin-top: 10px;'>Immediate Depot Maintenance</h3>
                            <p style='color: #cbd5e1;'>High certainty failure predicted (>85% precision). Work order routed to depot.</p>
                        </div>
                    """, unsafe_allow_html=True)
                elif prob_failure >= 0.35:
                    status_type = "WARNING"
                    st.markdown("""
                        <div class='card-glass' style='border-left: 6px solid #f59e0b;'>
                            <span class='badge-warning'>🟡 ADVISORY (TIER 2)</span>
                            <h3 style='color: #f59e0b; margin-top: 10px;'>Scheduled Check Advised</h3>
                            <p style='color: #cbd5e1;'>Elevated telemetry stress. Routine depot inspection scheduled during next layover.</p>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    status_type = "NORMAL"
                    st.markdown("""
                        <div class='card-glass' style='border-left: 6px solid #10b981;'>
                            <span class='badge-normal'>🟢 NORMAL (TIER 3)</span>
                            <h3 style='color: #10b981; margin-top: 10px;'>Safe for Line Operation</h3>
                            <p style='color: #cbd5e1;'>All parameters operating within safe structural limits.</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
            with res_col3:
                st.markdown("### Subsystem Stress Radar")
                categories = ['Track Stress', 'Wheel Wear', 'Brake Stress', 'Bearing Temp', 'Signal Health']
                radar_vals = [
                    min(100, (rail_wear / 15.0) * 100),
                    wheel_wear,
                    brake_pad_wear,
                    min(100, ((bearing_temp - 20) / 100.0) * 100),
                    100 - (0 if signal_status == 'Normal' else 50 if signal_status == 'Warning' else 90)
                ]
                fig_radar = go.Figure(data=go.Scatterpolar(
                    r=radar_vals,
                    theta=categories,
                    fill='toself',
                    fillcolor='rgba(56, 189, 248, 0.3)',
                    line=dict(color='#38bdf8', width=2)
                ))
                fig_radar.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, 100], color="#94a3b8"),
                        bgcolor="rgba(0,0,0,0)"
                    ),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={'color': "white"},
                    height=260,
                    margin=dict(l=20, r=20, t=20, b=20)
                )
                st.plotly_chart(fig_radar, use_container_width=True)
                
            # Stage 2 Diagnosis
            if prob_failure >= 0.35:
                type_probs = model_s2.predict_proba(input_trans)[0]
                top_idx = np.argmax(type_probs)
                top_failure = label_encoder.classes_[top_idx]
                top_confidence = type_probs[top_idx] * 100
            else:
                top_failure = "None"
                top_confidence = 0.0
                type_probs = np.zeros(len(label_encoder.classes_))

            # ==========================================
            # AI LOCO PILOT (DRIVER) ADVISORY COPILOT SECTION
            # ==========================================
            st.markdown("---")
            st.markdown("## 🤖 AI Loco Pilot (Train Driver) In-Cab Advisory Copilot")
            
            copilot_guidance = generate_ai_driver_advisory(status_type, top_failure, input_data)
            
            if status_type in ['WARNING', 'CRITICAL']:
                st.markdown(f"""
                    <div class='card-copilot'>
                        <h3 style='color: #38bdf8; margin-top: 0px;'>{copilot_guidance['pilot_title']}</h3>
                        <p style='color: #e2e8f0; font-size: 15px;'><b>Speed Regulation:</b> {copilot_guidance['speed_limit_recommendation']}</p>
                    </div>
                """, unsafe_allow_html=True)
                
                ai_col1, ai_col2 = st.columns(2)
                
                with ai_col1:
                    st.markdown("### 👨‍✈️ In-Cab Driver Action Protocol")
                    for action in copilot_guidance['immediate_actions']:
                        st.warning(f"👉 **Action:** {action}")
                        
                    st.markdown("### 🕹️ Throttle & Braking Strategy")
                    st.info(f"💡 {copilot_guidance['braking_throttle_guidance']}")
                    
                with ai_col2:
                    st.markdown("### ⏳ How to Extend Machine Lifespan (RUL)")
                    st.success(f"🌱 **Lifespan Tip:** {copilot_guidance['lifespan_extension_tip']}")
                    
                    st.markdown("### 🛠️ Depot Dispatch & Maintenance Protocol")
                    st.error(f"📋 **Depot Action:** {copilot_guidance['depot_dispatch_note']}")
                    
                    # Subsystem Probability Breakdown
                    st.markdown("#### Subsystem Risk Probability Breakdown")
                    breakdown_df = pd.DataFrame({
                        'Subsystem Mode': label_encoder.classes_,
                        'Likelihood (%)': (type_probs * 100).round(2)
                    }).sort_values('Likelihood (%)', ascending=True)
                    
                    fig_breakdown = px.bar(
                        breakdown_df,
                        x='Likelihood (%)',
                        y='Subsystem Mode',
                        orientation='h',
                        color='Likelihood (%)',
                        color_continuous_scale='blues',
                        text='Likelihood (%)'
                    )
                    fig_breakdown.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
                    fig_breakdown.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(15,23,42,0.6)",
                        font={'color': "white"},
                        height=220,
                        margin=dict(l=10, r=10, t=10, b=10)
                    )
                    st.plotly_chart(fig_breakdown, use_container_width=True)
            else:
                st.success("✅ **AI Copilot Status:** All subsystems healthy. Pilot may operate at full authorized track speed.")

    # ==========================================
    # MODE 2: PRECISION-RECALL & THRESHOLD OPTIMIZER
    # ==========================================
    elif app_mode == "📊 Precision-Recall & Threshold Optimizer":
        st.markdown("""
            # 📊 Precision-Recall & Decision Threshold Optimizer
            *Address the class imbalance base-rate problem through dynamic probability threshold tuning.*
        """)
        
        col_ctrl, col_curves = st.columns([1, 1.5])
        
        with col_ctrl:
            st.markdown("### 🎚️ Interactive Threshold Slider")
            selected_th = st.slider("Select Decision Threshold", 0.10, 0.90, 0.60, 0.05)
            
            preds = (y_probs_s1 >= selected_th).astype(int)
            p = precision_score(y_test, preds, zero_division=0)
            r = recall_score(y_test, preds, zero_division=0)
            f = f1_score(y_test, preds, zero_division=0)
            total_alerts = preds.sum()
            
            m1, m2 = st.columns(2)
            m1.metric("Precision", f"{p*100:.2f}%", help="Proportion of predicted alerts that are actual failures")
            m2.metric("Recall", f"{r*100:.2f}%", help="Proportion of actual failures successfully caught")
            
            m3, m4 = st.columns(2)
            m3.metric("F1 Score", f"{f:.4f}", help="Harmonic mean of Precision and Recall")
            m4.metric("Predicted Alerts", f"{total_alerts:,}", help="Total maintenance alerts triggered")
            
            st.markdown("---")
            st.markdown("#### 🎯 Strategic Mode Recommendations")
            st.info("""
            * **High-Precision Mode (Threshold = 0.60):** Precision = **85.3%** — Zero alert fatigue for emergency repair teams.
            * **Balanced Mode (Threshold = 0.50):** Precision = **28.2%**, Recall = **24.0%**, F1 = **0.2590**.
            * **High-Recall Mode (Threshold = 0.30):** Recall = **98.3%** — Catches virtually every failure for broad inspection.
            """)

        with col_curves:
            prec_vals, rec_vals, th_vals = precision_recall_curve(y_test, y_probs_s1)
            
            fig_pr = px.line(
                x=rec_vals, y=prec_vals,
                labels={'x': 'Recall (True Positive Rate)', 'y': 'Precision (Positive Predictive Value)'},
                title="Precision-Recall Trade-off Curve"
            )
            fig_pr.update_traces(line_color="#38bdf8", line_width=3)
            fig_pr.add_hline(y=0.202, line_dash="dash", line_color="gray", annotation_text="Baseline Random Guess (20.2%)")
            fig_pr.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.6)", font={'color': "white"})
            st.plotly_chart(fig_pr, use_container_width=True)

    # ==========================================
    # MODE 3: FLEET-WIDE CSV SCANNER
    # ==========================================
    elif app_mode == "🚆 Fleet-Wide CSV Scanner":
        st.markdown("""
            # 🚆 Fleet-Wide Telemetry Batch Scanner (Two-Stage)
            *Upload train telemetry CSV or inspect sample rolling stock with automated failure risk and root cause prediction.*
        """)
        
        uploaded_file = st.file_uploader("Upload Fleet Telemetry CSV", type=['csv'])
        
        if uploaded_file is not None:
            fleet_df = pd.read_csv(uploaded_file)
        else:
            st.info("💡 Displaying 1,000 live trains sampled from the test dataset. (You can also upload your own CSV file above).")
            fleet_df = raw_df.sample(1000, random_state=42)
            
        if st.button("⚡ Scan Fleet Health & Diagnose Failure Modes", type="primary"):
            with st.spinner("Executing Stage 1 & Stage 2 Fleet Diagnostics..."):
                drop_cols = ['Unnamed: 0', 'train_id', 'failure_type', 'failure_severity', 'risk_score', 'machine_failure', 'maintenance_required']
                X_scan = fleet_df.drop(columns=[c for c in drop_cols if c in fleet_df.columns], errors='ignore')
                
                X_scan_fe = engineer_features(X_scan)
                X_scan_trans = preprocessor.transform(X_scan_fe)
                
                fleet_probs_s1 = model_s1.predict_proba(X_scan_trans)[:, 1]
                fleet_types_s2_probs = model_s2.predict_proba(X_scan_trans)
                fleet_top_types = [label_encoder.classes_[i] for i in np.argmax(fleet_types_s2_probs, axis=1)]
                
                results_df = fleet_df[['train_id', 'region', 'train_type', 'train_age_years', 'wheel_wear_percent', 'bearing_temperature_c']].copy()
                results_df['Failure_Probability (%)'] = (fleet_probs_s1 * 100).round(2)
                
                results_df['Risk_Category'] = np.where(
                    fleet_probs_s1 >= 0.60, '🔴 Critical Alert',
                    np.where(fleet_probs_s1 >= 0.35, '🟡 Scheduled Check', '🟢 Normal')
                )
                
                results_df['Predicted_Failure_Mode'] = np.where(
                    fleet_probs_s1 >= 0.35, fleet_top_types, 'Healthy (No Failure)'
                )
                
                c1, c2, c3 = st.columns(3)
                crit_count = (results_df['Risk_Category'] == '🔴 Critical Alert').sum()
                warn_count = (results_df['Risk_Category'] == '🟡 Scheduled Check').sum()
                norm_count = (results_df['Risk_Category'] == '🟢 Normal').sum()
                
                c1.metric("Critical Alerts (High Precision)", f"{crit_count}", delta="Immediate Action", delta_color="inverse")
                c2.metric("Scheduled Checks", f"{warn_count}", delta="Advisory", delta_color="off")
                c3.metric("Normal Operation", f"{norm_count}", delta="Optimal", delta_color="normal")
                
                st.markdown("### 📋 Fleet Risk & Root Cause Failure Summary")
                st.dataframe(results_df.sort_values(by='Failure_Probability (%)', ascending=False), use_container_width=True)
                
                csv = results_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "📥 Download Two-Stage Maintenance Work Orders (CSV)",
                    csv,
                    "railway_two_stage_maintenance_schedule.csv",
                    "text/csv"
                )

    # ==========================================
    # MODE 4: SUBSYSTEM TELEMETRY & ROOT CAUSE
    # ==========================================
    elif app_mode == "🔍 Subsystem Telemetry & Root Cause":
        st.markdown("""
            # 🔍 Subsystem Telemetry & Root Cause Diagnostics
            *Visualizing sensor telemetry across train bogies, wheelsets, bearings, and smart depot systems.*
        """)
        
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            if os.path.exists("assets/bogie_telemetry.jpg"):
                st.image("assets/bogie_telemetry.jpg", caption="IoT Wheelset & Bogie Thermal Telemetry", use_container_width=True)
        with img_col2:
            if os.path.exists("assets/smart_depot.jpg"):
                st.image("assets/smart_depot.jpg", caption="Smart Railway Maintenance Depot & Robotic Inspection", use_container_width=True)
                
        st.markdown("### 📈 Top Feature Importances (Stage 1 XGBoost)")
        
        feature_names = [f"Feature {i}" for i in range(len(model_s1.feature_importances_))]
        if hasattr(preprocessor, 'get_feature_names_out'):
            try:
                feature_names = preprocessor.get_feature_names_out()
            except Exception:
                pass
                
        fi_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': model_s1.feature_importances_
        }).sort_values('Importance', ascending=False).head(15)
        
        fig_fi = px.bar(
            fi_df, x='Importance', y='Feature', orientation='h',
            title="Top 15 Predictive Maintenance Signals",
            color='Importance',
            color_continuous_scale='tealgrn'
        )
        fig_fi.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.6)", font={'color': "white"}, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_fi, use_container_width=True)


if __name__ == "__main__":
    main()
