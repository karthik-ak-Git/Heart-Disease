"""
Heart Disease Predictor - Production-ready FastAPI Application
Features: ML prediction, feedback system, PDF reports, comprehensive error handling
"""
from fastapi import FastAPI, Request, Form, HTTPException, status
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.schema import PatientData, FeedbackData, PredictionResponse, HealthStatus
from app.config import (
    FEATURE_NAMES, MODEL_PATH, FEEDBACK_PATH, META_PATH, REPORT_PATH,
    APP_CONFIG, HEALTH_THRESHOLDS, FIELD_NAME_MAPPING
)
from app.utils import (
    safe_model_load, safe_model_save, safe_json_read, safe_json_write,
    append_feedback, get_model_metadata, update_model_metadata,
    format_patient_data_for_display, calculate_confidence_level, logger
)
from app.report_generator import generate_pdf_report
from app.model_trainer import retrain_model_safe

# Initialize rate limiter
limiter = Limiter(key_func=get_remote_address)

# Initialize FastAPI app
app = FastAPI(
    title=APP_CONFIG["title"],
    version=APP_CONFIG["version"],
    description=APP_CONFIG["description"],
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)

# Add rate limiting
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize templates
templates = Jinja2Templates(directory="app/templates")

# Global model variable
model = None
model_meta = {}


def load_model_on_startup():
    """Load model on application startup"""
    global model, model_meta
    try:
        model = safe_model_load(MODEL_PATH)
        if model is None:
            logger.error("Failed to load model. Application may not function correctly.")
        else:
            logger.info("Model loaded successfully")
        
        model_meta = get_model_metadata()
        logger.info(f"Model metadata loaded: {model_meta}")
    except Exception as e:
        logger.error(f"Error during startup: {str(e)}")


@app.on_event("startup")
async def startup_event():
    """Execute on application startup"""
    load_model_on_startup()
    logger.info("Application started successfully")


@app.on_event("shutdown")
async def shutdown_event():
    """Execute on application shutdown"""
    logger.info("Application shutting down")


@app.get("/", response_class=HTMLResponse)
@limiter.limit("30/minute")
async def render_form(request: Request):
    """Render main prediction form"""
    try:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "model_version": model_meta.get("version", "Unknown"),
            "last_trained": model_meta.get("last_trained", "Not available"),
            "prediction": None,
            "form_data": {},
            "message": None
        })
    except Exception as e:
        logger.error(f"Error rendering form: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error loading application"
        )


@app.get("/api-status")
@limiter.limit("60/minute")
async def api_status(request: Request):
    """Get API health status"""
    try:
        return {
            "status": "healthy" if model is not None else "degraded",
            "message": "🚑 Heart Disease Prediction API is active",
            "model_loaded": model is not None,
            "version": APP_CONFIG["version"],
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error in api_status: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.get("/metrics")
@limiter.limit("30/minute")
async def model_metrics(request: Request) -> HealthStatus:
    """Get model metrics and statistics"""
    try:
        meta = get_model_metadata()
        return HealthStatus(
            status="✅ Model ready for prediction" if model is not None else "⚠️ Model not loaded",
            model_version=meta.get("version", "Unknown"),
            last_trained=meta.get("last_trained", "Not available"),
            feedback_count=meta.get("feedback_count", 0)
        )
    except Exception as e:
        logger.error(f"Error getting metrics: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


def generate_recommendations(data: PatientData, prediction: int) -> List[str]:
    """Generate personalized health recommendations"""
    tips = []
    
    try:
        # Base recommendation by prediction
        if prediction == 1:
            tips.append("❗️ High risk of heart disease detected. Please consult a cardiologist immediately.")
            tips.append("🩺 Schedule a comprehensive cardiac evaluation including stress test and ECG.")
            tips.append("💊 Monitor blood pressure, cholesterol, and glucose levels regularly.")
            tips.append("🚨 Seek immediate medical attention if you experience chest pain or shortness of breath.")
        else:
            tips.append("✅ No current indication of heart disease based on provided data.")
            tips.append("🏃 Maintain regular physical activity (150 minutes moderate exercise per week).")
            tips.append("🥗 Continue a heart-healthy diet low in saturated fats and sodium.")
            tips.append("📅 Schedule regular check-ups with your healthcare provider.")
        
        # Conditional health-specific tips
        if data.cholesterol > HEALTH_THRESHOLDS["high_cholesterol"]:
            tips.append(f"⚠️ Cholesterol level ({data.cholesterol} mg/dl) is high. Consider dietary changes and consult your doctor.")
        
        if data.resting_blood_pressure > HEALTH_THRESHOLDS["high_bp"]:
            tips.append(f"⚠️ Blood pressure ({data.resting_blood_pressure} mm Hg) is elevated. Reduce sodium intake and manage stress.")
        
        if data.fasting_blood_sugar == 1:
            tips.append("⚠️ Elevated fasting blood sugar detected. Monitor glucose levels and reduce sugar intake.")
        
        if data.age > HEALTH_THRESHOLDS["high_age"]:
            tips.append("🔁 Regular cardiac screenings are especially important for individuals over 60.")
        
        if data.exercise_angina == 1:
            tips.append("⚠️ Exercise-induced angina reported. Discuss this with your cardiologist.")
        
        if data.max_heart_rate < 100:
            tips.append("💓 Lower maximum heart rate detected. Discuss exercise capacity with your doctor.")
        
    except Exception as e:
        logger.error(f"Error generating recommendations: {str(e)}")
        tips.append("Unable to generate detailed recommendations. Please consult with healthcare provider.")
    
    return tips


def prepare_input_dataframe(data: PatientData) -> pd.DataFrame:
    """Prepare input data as DataFrame with correct column names"""
    try:
        # Create DataFrame with canonical column names
        input_data = pd.DataFrame([[
            data.age,
            data.sex,
            data.chest_pain_type,
            data.resting_blood_pressure,
            data.cholesterol,
            data.fasting_blood_sugar,
            data.resting_ecg,
            data.max_heart_rate,
            data.exercise_angina,
            data.oldpeak,
            data.st_slope
        ]], columns=FEATURE_NAMES)
        
        return input_data
    except Exception as e:
        logger.error(f"Error preparing input data: {str(e)}")
        raise


@app.post("/predict", response_model=PredictionResponse)
@limiter.limit("20/minute")
async def predict(request: Request, data: PatientData):
    """Make heart disease prediction"""
    try:
        if model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded. Please contact administrator."
            )
        
        # Prepare input data
        input_df = prepare_input_dataframe(data)
        
        # Make prediction
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1] * 100)
        
        # Generate recommendations
        recommendations = generate_recommendations(data, prediction)
        
        logger.info(f"Prediction made: {prediction}, probability: {probability:.2f}%")
        
        return PredictionResponse(
            prediction=prediction,
            probability=round(probability, 2),
            result="Heart Disease" if prediction == 1 else "Normal",
            confidence=calculate_confidence_level(probability),
            recommendations=recommendations
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in predict endpoint: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}"
        )


@app.post("/feedback")
@limiter.limit("10/minute")
async def submit_feedback(request: Request, feedback: FeedbackData):
    """Submit feedback for model improvement"""
    try:
        feedback_entry = feedback.dict()
        feedback_entry["timestamp"] = datetime.now().isoformat()
        
        success = append_feedback(feedback_entry)
        
        if not success:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to save feedback"
            )
        
        logger.info("Feedback saved successfully")
        
        return {
            "message": "✅ Feedback saved successfully!",
            "feedback_count": len(safe_json_read(FEEDBACK_PATH, []))
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error submitting feedback: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Feedback submission error: {str(e)}"
        )


@app.post("/retrain")
@limiter.limit("2/hour")
async def trigger_retrain(request: Request):
    """Trigger model retraining (admin endpoint)"""
    try:
        logger.info("Retraining requested")
        
        # Call safe retraining function
        success, message, accuracy = retrain_model_safe()
        
        if success:
            # Reload model
            global model, model_meta
            model = safe_model_load(MODEL_PATH)
            model_meta = get_model_metadata()
            
            logger.info(f"Model retrained successfully. Accuracy: {accuracy}")
            
            return {
                "message": "✅ Model retrained successfully!",
                "accuracy": accuracy,
                "version": model_meta.get("version"),
                "timestamp": datetime.now().isoformat()
            }
        else:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Retraining failed: {message}"
            )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in retrain endpoint: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retraining error: {str(e)}"
        )


@app.delete("/reset-feedback")
@limiter.limit("1/hour")
async def reset_feedback(request: Request):
    """Clear feedback log (admin endpoint)"""
    try:
        success = safe_json_write(FEEDBACK_PATH, [])
        
        if not success:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to reset feedback"
            )
        
        logger.info("Feedback log cleared")
        return {"message": "🧹 Feedback log cleared successfully."}
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error resetting feedback: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/predict-ui", response_class=HTMLResponse)
@limiter.limit("20/minute")
async def predict_ui(
    request: Request,
    age: str = Form(""),
    sex: str = Form(""),
    chest_pain_type: str = Form(""),
    resting_blood_pressure: str = Form(""),
    cholesterol: str = Form(""),
    fasting_blood_sugar: str = Form(""),
    resting_ecg: str = Form(""),
    max_heart_rate: str = Form(""),
    exercise_angina: str = Form(""),
    oldpeak: str = Form(""),
    st_slope: str = Form("")
):
    """Handle prediction from UI form"""
    form_data = {
        "age": age, "sex": sex, "chest_pain_type": chest_pain_type,
        "resting_blood_pressure": resting_blood_pressure, "cholesterol": cholesterol,
        "fasting_blood_sugar": fasting_blood_sugar, "resting_ecg": resting_ecg,
        "max_heart_rate": max_heart_rate, "exercise_angina": exercise_angina,
        "oldpeak": oldpeak, "st_slope": st_slope
    }
    
    try:
        # Check for empty values
        empty_fields = [field for field, value in form_data.items() if not value.strip()]
        if empty_fields:
            return templates.TemplateResponse("index.html", {
                "request": request,
                "prediction": None,
                "form_data": form_data,
                "message": f"⚠️ Please fill in all fields. Missing: {', '.join(empty_fields)}",
                "model_version": model_meta.get("version"),
                "last_trained": model_meta.get("last_trained")
            })
        
        # Validate and convert types
        try:
            patient_data = PatientData(
                age=float(age),
                sex=int(sex),
                chest_pain_type=int(chest_pain_type),
                resting_blood_pressure=float(resting_blood_pressure),
                cholesterol=float(cholesterol),
                fasting_blood_sugar=int(fasting_blood_sugar),
                resting_ecg=int(resting_ecg),
                max_heart_rate=float(max_heart_rate),
                exercise_angina=int(exercise_angina),
                oldpeak=float(oldpeak),
                st_slope=int(st_slope)
            )
        except ValueError as ve:
            return templates.TemplateResponse("index.html", {
                "request": request,
                "prediction": None,
                "form_data": form_data,
                "message": f"❌ Invalid input values: {str(ve)}",
                "model_version": model_meta.get("version"),
                "last_trained": model_meta.get("last_trained")
            })
        
        # Make prediction
        input_df = prepare_input_dataframe(patient_data)
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1] * 100)
        recommendations = generate_recommendations(patient_data, prediction)
        
        return templates.TemplateResponse("index.html", {
            "request": request,
            "prediction": prediction,
            "form_data": form_data,
            "probability": round(probability, 2),
            "confidence": calculate_confidence_level(probability),
            "message": None,
            "recommendations": recommendations,
            "model_version": model_meta.get("version"),
            "last_trained": model_meta.get("last_trained")
        })
    
    except Exception as e:
        logger.error(f"Error in predict_ui: {str(e)}")
        return templates.TemplateResponse("index.html", {
            "request": request,
            "prediction": None,
            "form_data": form_data,
            "message": f"❌ Prediction error: {str(e)}",
            "model_version": model_meta.get("version"),
            "last_trained": model_meta.get("last_trained")
        })


@app.post("/feedback-ui", response_class=HTMLResponse)
@limiter.limit("10/minute")
async def feedback_ui(
    request: Request,
    age: float = Form(...),
    sex: int = Form(...),
    chest_pain_type: int = Form(...),
    resting_blood_pressure: float = Form(...),
    cholesterol: float = Form(...),
    fasting_blood_sugar: int = Form(...),
    resting_ecg: int = Form(...),
    max_heart_rate: float = Form(...),
    exercise_angina: int = Form(...),
    oldpeak: float = Form(...),
    st_slope: int = Form(...),
    correct_label: int = Form(...)
):
    """Handle feedback submission from UI and trigger retraining"""
    try:
        feedback_data = FeedbackData(
            age=age, sex=sex, chest_pain_type=chest_pain_type,
            resting_blood_pressure=resting_blood_pressure, cholesterol=cholesterol,
            fasting_blood_sugar=fasting_blood_sugar, resting_ecg=resting_ecg,
            max_heart_rate=max_heart_rate, exercise_angina=exercise_angina,
            oldpeak=oldpeak, st_slope=st_slope, correct_label=correct_label
        )
        
        feedback_entry = feedback_data.dict()
        feedback_entry["timestamp"] = datetime.now().isoformat()
        
        success = append_feedback(feedback_entry)
        
        if not success:
            raise Exception("Failed to save feedback")
        
        # Trigger retraining
        success, message, accuracy = retrain_model_safe()
        
        if success:
            # Reload model
            global model, model_meta
            model = safe_model_load(MODEL_PATH)
            model_meta = get_model_metadata()
            
            return templates.TemplateResponse("index.html", {
                "request": request,
                "prediction": None,
                "form_data": {},
                "message": f"✅ Feedback submitted and model retrained successfully! New accuracy: {accuracy:.2%}",
                "model_version": model_meta.get("version"),
                "last_trained": model_meta.get("last_trained")
            })
        else:
            return templates.TemplateResponse("index.html", {
                "request": request,
                "prediction": None,
                "form_data": {},
                "message": f"✅ Feedback saved, but retraining failed: {message}",
                "model_version": model_meta.get("version"),
                "last_trained": model_meta.get("last_trained")
            })
    
    except Exception as e:
        logger.error(f"Error in feedback_ui: {str(e)}")
        return templates.TemplateResponse("index.html", {
            "request": request,
            "prediction": None,
            "form_data": {},
            "message": f"❌ Error: {str(e)}",
            "model_version": model_meta.get("version"),
            "last_trained": model_meta.get("last_trained")
        })


@app.post("/download-report")
@limiter.limit("10/minute")
async def download_report(
    request: Request,
    age: float = Form(...),
    sex: int = Form(...),
    chest_pain_type: int = Form(...),
    resting_blood_pressure: float = Form(...),
    cholesterol: float = Form(...),
    fasting_blood_sugar: int = Form(...),
    resting_ecg: int = Form(...),
    max_heart_rate: float = Form(...),
    exercise_angina: int = Form(...),
    oldpeak: float = Form(...),
    st_slope: int = Form(...)
):
    """Generate and download PDF report"""
    try:
        patient_data = PatientData(
            age=age, sex=sex, chest_pain_type=chest_pain_type,
            resting_blood_pressure=resting_blood_pressure, cholesterol=cholesterol,
            fasting_blood_sugar=fasting_blood_sugar, resting_ecg=resting_ecg,
            max_heart_rate=max_heart_rate, exercise_angina=exercise_angina,
            oldpeak=oldpeak, st_slope=st_slope
        )
        
        # Make prediction
        input_df = prepare_input_dataframe(patient_data)
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1] * 100)
        recommendations = generate_recommendations(patient_data, prediction)
        
        # Generate PDF
        pdf_path = generate_pdf_report(
            patient_data=patient_data,
            prediction=prediction,
            probability=probability,
            recommendations=recommendations,
            model_meta=model_meta
        )
        
        if not os.path.exists(pdf_path):
            raise Exception("Failed to generate PDF")
        
        logger.info("PDF report generated successfully")
        
        return FileResponse(
            pdf_path,
            filename=f"heart_disease_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            media_type="application/pdf"
        )
    
    except Exception as e:
        logger.error(f"Error generating report: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Report generation error: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
