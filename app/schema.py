# app/schema.py

from pydantic import BaseModel, Field, field_validator
from typing import Optional


class PatientData(BaseModel):
    """Patient data schema with comprehensive validation"""
    
    age: float = Field(
        ..., 
        ge=1, 
        le=120, 
        description="Patient's age in years"
    )
    sex: int = Field(
        ..., 
        ge=0, 
        le=1, 
        description="Sex (0 = Female, 1 = Male)"
    )
    chest_pain_type: int = Field(
        ..., 
        ge=0, 
        le=3, 
        description="Type of chest pain (0-3)"
    )
    resting_blood_pressure: float = Field(
        ..., 
        ge=50, 
        le=250, 
        description="Resting blood pressure in mm Hg"
    )
    cholesterol: float = Field(
        ..., 
        ge=100, 
        le=600, 
        description="Serum cholesterol in mg/dl"
    )
    fasting_blood_sugar: int = Field(
        ..., 
        ge=0, 
        le=1, 
        description="Fasting blood sugar > 120 mg/dl (0 = No, 1 = Yes)"
    )
    resting_ecg: int = Field(
        ..., 
        ge=0, 
        le=2, 
        description="Resting electrocardiographic results (0-2)"
    )
    max_heart_rate: float = Field(
        ..., 
        ge=50, 
        le=250, 
        description="Maximum heart rate achieved"
    )
    exercise_angina: int = Field(
        ..., 
        ge=0, 
        le=1, 
        description="Exercise induced angina (0 = No, 1 = Yes)"
    )
    oldpeak: float = Field(
        ..., 
        ge=-5.0, 
        le=10.0, 
        description="ST depression induced by exercise"
    )
    st_slope: int = Field(
        ..., 
        ge=0, 
        le=2, 
        description="Slope of peak exercise ST segment (0-2)"
    )

    @field_validator('cholesterol')
    @classmethod
    def validate_cholesterol(cls, v):
        if v < 100:
            raise ValueError('Cholesterol value seems too low. Please verify.')
        if v > 500:
            raise ValueError('Cholesterol value seems extremely high. Please verify.')
        return v

    @field_validator('resting_blood_pressure')
    @classmethod
    def validate_bp(cls, v):
        if v < 70:
            raise ValueError('Blood pressure value seems too low. Please verify.')
        if v > 200:
            raise ValueError('Blood pressure value seems extremely high. Please verify.')
        return v

    @field_validator('age')
    @classmethod
    def validate_age(cls, v):
        if v < 18:
            raise ValueError('This model is designed for adult patients (18+).')
        return v


class FeedbackData(PatientData):
    """Feedback data schema including the correct label"""
    correct_label: int = Field(
        ..., 
        ge=0, 
        le=1, 
        description="Correct diagnosis (0 = Normal, 1 = Heart Disease)"
    )


class PredictionResponse(BaseModel):
    """Prediction response schema"""
    prediction: int
    probability: float
    result: str
    confidence: str
    recommendations: Optional[list] = None


class HealthStatus(BaseModel):
    """Health status response"""
    model_config = {"protected_namespaces": ()}
    
    status: str
    model_version: str
    last_trained: str
    feedback_count: int
