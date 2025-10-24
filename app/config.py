"""
Configuration module for Heart Disease Predictor
Centralizes all feature names, constants, and configuration
"""
import os
from typing import List, Dict

# Feature names (canonical - used throughout the application)
FEATURE_NAMES = [
    "age",
    "sex",
    "chest pain type",
    "resting bp s",
    "cholesterol",
    "fasting blood sugar",
    "resting ecg",
    "max heart rate",
    "exercise angina",
    "oldpeak",
    "ST slope"
]

# Feature display names for UI
FEATURE_DISPLAY_NAMES = {
    "age": "Age",
    "sex": "Sex",
    "chest pain type": "Chest Pain Type",
    "resting bp s": "Resting Blood Pressure",
    "cholesterol": "Cholesterol",
    "fasting blood sugar": "Fasting Blood Sugar",
    "resting ecg": "Resting ECG",
    "max heart rate": "Max Heart Rate",
    "exercise angina": "Exercise Angina",
    "oldpeak": "Oldpeak",
    "ST slope": "ST Slope"
}

# Mapping from API/form field names to canonical names
FIELD_NAME_MAPPING = {
    "chest_pain_type": "chest pain type",
    "resting_blood_pressure": "resting bp s",
    "fasting_blood_sugar": "fasting blood sugar",
    "resting_ecg": "resting ecg",
    "max_heart_rate": "max heart rate",
    "exercise_angina": "exercise angina",
    "st_slope": "ST slope"
}

# Validation ranges
VALIDATION_RANGES = {
    "age": {"min": 1, "max": 120, "type": "float"},
    "sex": {"min": 0, "max": 1, "type": "int"},
    "chest pain type": {"min": 0, "max": 3, "type": "int"},
    "resting bp s": {"min": 50, "max": 250, "type": "float"},
    "cholesterol": {"min": 100, "max": 600, "type": "float"},
    "fasting blood sugar": {"min": 0, "max": 1, "type": "int"},
    "resting ecg": {"min": 0, "max": 2, "type": "int"},
    "max heart rate": {"min": 50, "max": 250, "type": "float"},
    "exercise angina": {"min": 0, "max": 1, "type": "int"},
    "oldpeak": {"min": -5.0, "max": 10.0, "type": "float"},
    "ST slope": {"min": 0, "max": 2, "type": "int"}
}

# File paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.join(BASE_DIR, "app")

MODEL_PATH = os.path.join(APP_DIR, "model.pkl")
FEEDBACK_PATH = os.path.join(APP_DIR, "feedback_data.json")
META_PATH = os.path.join(APP_DIR, "model_meta.json")
DATASET_PATH = os.path.join(BASE_DIR, "dataset.csv")
REPORT_PATH = os.path.join(BASE_DIR, "report.pdf")

# Model configuration
MODEL_CONFIG = {
    "n_estimators": 100,
    "max_depth": 5,
    "random_state": 42,
    "test_size": 0.2
}

# App configuration
APP_CONFIG = {
    "title": "Heart Disease Predictor with Feedback",
    "version": "v4.0",
    "description": "Production-ready heart disease prediction API with ML model retraining",
    "max_feedback_size": 10000,  # Maximum feedback entries before archiving
    "rate_limit": "100/minute"
}

# Health thresholds
HEALTH_THRESHOLDS = {
    "high_cholesterol": 240,
    "high_bp": 140,
    "high_age": 60
}


def get_canonical_name(field_name: str) -> str:
    """Convert any field name variant to canonical name"""
    return FIELD_NAME_MAPPING.get(field_name, field_name)


def validate_feature_value(feature_name: str, value: float) -> bool:
    """Validate a feature value against defined ranges"""
    if feature_name not in VALIDATION_RANGES:
        return True
    
    ranges = VALIDATION_RANGES[feature_name]
    return ranges["min"] <= value <= ranges["max"]
