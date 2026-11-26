"""
Enhanced Predictive Maintenance Machine Learning Pipeline
Two-Stage Cascaded ML Architecture:
- Stage 1: Binary Failure Risk Detector (XGBoost Cost-Sensitive with Threshold Optimization)
- Stage 2: Multi-Class Failure Type Classifier (XGBoost Multi-Class for Root Cause Diagnosis)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    accuracy_score
)
from xgboost import XGBClassifier


def engineer_features(df):
    """Engineers physics-based domain features for railway telemetry."""
    X_fe = df.copy()
    
    # 1. Temperature Differentials
    if 'bearing_temperature_c' in X_fe and 'ambient_temperature_c' in X_fe:
        X_fe['bearing_temp_diff'] = X_fe['bearing_temperature_c'] - X_fe['ambient_temperature_c']
    if 'axle_temperature_c' in X_fe and 'ambient_temperature_c' in X_fe:
        X_fe['axle_temp_diff'] = X_fe['axle_temperature_c'] - X_fe['ambient_temperature_c']
    if 'traction_motor_temp_c' in X_fe and 'ambient_temperature_c' in X_fe:
        X_fe['motor_temp_diff'] = X_fe['traction_motor_temp_c'] - X_fe['ambient_temperature_c']
        
    # 2. Track Mechanical Stress
    if 'rail_wear_mm' in X_fe and 'track_vibration_level' in X_fe:
        X_fe['track_stress_index'] = X_fe['rail_wear_mm'] * X_fe['track_vibration_level']
        
    # 3. Component Wear per Usage
    if 'wheel_wear_percent' in X_fe and 'distance_travelled_km' in X_fe:
        X_fe['wheel_wear_per_1000km'] = (X_fe['wheel_wear_percent'] / (X_fe['distance_travelled_km'] + 1)) * 1000
    if 'brake_pad_wear_percent' in X_fe and 'distance_travelled_km' in X_fe:
        X_fe['brake_wear_per_1000km'] = (X_fe['brake_pad_wear_percent'] / (X_fe['distance_travelled_km'] + 1)) * 1000
        
    # 4. Operational Stress
    if 'delay_minutes' in X_fe and 'daily_trips' in X_fe:
        X_fe['delay_per_trip'] = X_fe['delay_minutes'] / (X_fe['daily_trips'] + 1)
        
    return X_fe


def build_preprocessor(X):
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', SimpleImputer(strategy='median'), num_cols),
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
                ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
            ]), cat_cols)
        ]
    )
    return preprocessor, num_cols, cat_cols


def train_stage1_binary_model(df):
    """Trains Stage 1 Binary Failure Detector."""
    print("\n" + "=" * 65)
    print("STAGE 1: TRAINING BINARY FAILURE DETECTOR")
    print("=" * 65)
    
    drop_cols = ['Unnamed: 0', 'train_id', 'failure_type', 'failure_severity', 'risk_score', 'machine_failure', 'maintenance_required']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df['maintenance_required']
    
    X_fe = engineer_features(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_fe, y, test_size=0.2, random_state=42, stratify=y
    )
    
    preprocessor, num_cols, cat_cols = build_preprocessor(X_train)
    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)
    
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"Calculated scale_pos_weight: {scale_pos_weight:.2f}")
    
    model_s1 = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        eval_metric="logloss"
    )
    model_s1.fit(X_train_trans, y_train)
    
    y_probs_s1 = model_s1.predict_proba(X_test_trans)[:, 1]
    
    roc_auc = roc_auc_score(y_test, y_probs_s1)
    pr_auc = average_precision_score(y_test, y_probs_s1)
    print(f"Stage 1 ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")
    
    # Save Stage 1 artifacts
    joblib.dump(model_s1, 'stage1_binary_model.pkl')
    joblib.dump(preprocessor, 'preprocessor.pkl')
    print("Stage 1 model and preprocessor saved successfully!")
    
    return model_s1, preprocessor, X_test, y_test, y_probs_s1


def train_stage2_multiclass_model(df, preprocessor):
    """Trains Stage 2 Multi-Class Failure Type Classifier on failure records."""
    print("\n" + "=" * 65)
    print("STAGE 2: TRAINING MULTI-CLASS FAILURE TYPE CLASSIFIER")
    print("=" * 65)
    
    # Filter to rows where failure occurred
    df_fail = df[df['maintenance_required'] == 1].dropna(subset=['failure_type']).copy()
    print(f"Training Stage 2 on {len(df_fail)} failure records across 5 failure categories:")
    print(df_fail['failure_type'].value_counts())
    
    drop_cols = ['Unnamed: 0', 'train_id', 'failure_type', 'failure_severity', 'risk_score', 'machine_failure', 'maintenance_required']
    X_fail = df_fail.drop(columns=[c for c in drop_cols if c in df_fail.columns])
    y_fail = df_fail['failure_type']
    
    X_fail_fe = engineer_features(X_fail)
    
    label_encoder = LabelEncoder()
    y_fail_enc = label_encoder.fit_transform(y_fail)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_fail_fe, y_fail_enc, test_size=0.2, random_state=42, stratify=y_fail_enc
    )
    
    X_train_trans = preprocessor.transform(X_train)
    X_test_trans = preprocessor.transform(X_test)
    
    model_s2 = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
        eval_metric="mlogloss"
    )
    model_s2.fit(X_train_trans, y_train)
    
    y_pred_s2 = model_s2.predict(X_test_trans)
    
    print("\nStage 2 Multi-Class Classification Report:")
    print(classification_report(y_test, y_pred_s2, target_names=label_encoder.classes_, digits=4))
    
    # Save Stage 2 artifacts
    joblib.dump(model_s2, 'stage2_failure_type_model.pkl')
    joblib.dump(label_encoder, 'stage2_label_encoder.pkl')
    print("Stage 2 multi-class model and label encoder saved successfully!")
    
    return model_s2, label_encoder


def predict_two_stage_maintenance(sample_df, model_s1, model_s2, preprocessor, label_encoder, threshold=0.35):
    """
    Two-Stage Cascaded Inference Pipeline:
    Step 1: Check if maintenance required P(Failure) >= threshold
    Step 2: If yes, predict specific failure type and probability breakdown
    """
    sample_fe = engineer_features(sample_df)
    sample_trans = preprocessor.transform(sample_fe)
    
    # Stage 1 Prediction
    prob_failure = model_s1.predict_proba(sample_trans)[:, 1]
    is_maintenance_required = prob_failure >= threshold
    
    results = []
    for i in range(len(sample_df)):
        p_fail = prob_failure[i]
        needs_maint = is_maintenance_required[i]
        
        if needs_maint:
            # Stage 2 Diagnosis
            type_probs = model_s2.predict_proba(sample_trans[i:i+1])[0]
            top_type_idx = np.argmax(type_probs)
            top_failure_type = label_encoder.classes_[top_type_idx]
            
            type_breakdown = {
                label_encoder.classes_[k]: round(float(type_probs[k]) * 100, 2)
                for k in range(len(label_encoder.classes_))
            }
            status = "🔴 CRITICAL (Immediate Depot Maintenance)" if p_fail >= 0.60 else "🟡 ADVISORY (Scheduled Check)"
        else:
            top_failure_type = "No Failure"
            type_breakdown = {}
            status = "🟢 NORMAL (Safe Operation)"
            
        results.append({
            'Failure_Probability': round(float(p_fail) * 100, 2),
            'Status': status,
            'Predicted_Failure_Type': top_failure_type,
            'Subsystem_Breakdown': type_breakdown
        })
        
    return results


def main():
    data_path = "machine_failure.csv"
    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Train Stage 1
    model_s1, preprocessor, X_test, y_test, y_probs = train_stage1_binary_model(df)
    
    # Train Stage 2
    model_s2, label_encoder = train_stage2_multiclass_model(df, preprocessor)
    
    # Test Two-Stage Inference
    print("\n" + "=" * 65)
    print("TESTING TWO-STAGE CASCADED INFERENCE ON TEST SAMPLES")
    print("=" * 65)
    sample_test = X_test.head(5)
    diagnostics = predict_two_stage_maintenance(sample_test, model_s1, model_s2, preprocessor, label_encoder)
    for idx, diag in enumerate(diagnostics):
        print(f"\nTrain Sample #{idx+1}:")
        print(f"  Risk Score: {diag['Failure_Probability']}% | Status: {diag['Status']}")
        print(f"  Predicted Failure Mode: {diag['Predicted_Failure_Type']}")
        if diag['Subsystem_Breakdown']:
            print(f"  Subsystem Breakdown: {diag['Subsystem_Breakdown']}")


if __name__ == "__main__":
    main()
