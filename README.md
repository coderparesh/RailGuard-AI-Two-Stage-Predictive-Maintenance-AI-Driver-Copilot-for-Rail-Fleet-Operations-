# RailGuard AI: Indian Railway Predictive Maintenance & Fleet Intelligence

An end-to-end Machine Learning web application and Two-Stage Cascaded AI diagnostic system for predicting railway equipment failures and root cause subsystem breakdowns from IoT telemetry.

---

## 🌟 Key Features

1. **Two-Stage Cascaded ML Architecture**:
   - **Stage 1 (Failure Risk Detector)**: Cost-Sensitive XGBoost model with precision-recall decision thresholding ($T = 0.60$ for 85.3% Precision on critical alerts).
   - **Stage 2 (Root Cause Diagnostician)**: Multi-Class XGBoost model predicting specific failure types (Track, Brake, Wheel, Bearing, Signal).

2. **AI Loco Pilot (Train Driver) In-Cab Copilot**:
   - Real-time in-cab driving guidance (speed regulation, throttle notch management, dynamic braking advice, and asset lifespan extension tips).

3. **Interactive Streamlit Web Dashboard**:
   - Live Diagnostic Simulator with Failure Gauge and Subsystem Stress Radar chart.
   - Precision-Recall & Threshold Optimizer.
   - Fleet-Wide CSV Batch Scanner with downloadable work order schedules.

---

## 🚀 How to Run Locally

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd <repo-folder>
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

---

## ☁️ How to Deploy to Streamlit Community Cloud

1. Push this clean project repository to **GitHub**.
2. Go to [share.streamlit.io](https://share.streamlit.io) and log in with GitHub.
3. Click **"New app"**, select your repository and branch (`main`), and set **Main file path** to `app.py`.
4. Click **"Deploy"**!

---

## 📁 Repository Structure

```
├── app.py                                       # Main Streamlit Web Application
├── assets/                                      # UI and Telemetry High-Res Images
│   ├── train_hero.jpg
│   ├── bogie_telemetry.jpg
│   └── smart_depot.jpg
├── enhanced_model_pipeline.py                   # Two-Stage ML Training Pipeline Script
├── stage1_binary_model.pkl                      # Pre-trained Stage 1 XGBoost Model
├── stage2_failure_type_model.pkl                # Pre-trained Stage 2 Multi-Class Model
├── preprocessor.pkl                             # Data Preprocessor Pipeline
├── stage2_label_encoder.pkl                     # Stage 2 Label Encoder
├── machine_failure.csv                          # Railway Telemetry Dataset
├── Predictive_Maintenance_Complete_Solution.ipynb # Complete Jupyter Notebook Solution
├── Predictive_Maintenance_Project_Report.pdf    # Comprehensive Technical Project Report
├── requirements.txt                             # Python Dependencies for Deployment
├── .gitignore                                   # Git Ignore Rules
└── README.md                                    # Documentation & Deployment Guide
```
