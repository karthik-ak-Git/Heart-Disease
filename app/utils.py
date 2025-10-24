"""
Utility functions for Heart Disease Predictor
Includes safe file operations, logging, and helper functions
"""
import json
import os
import pickle
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional
from filelock import FileLock
from contextlib import contextmanager
from app.config import FEEDBACK_PATH, MODEL_PATH, META_PATH

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app/app.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


@contextmanager
def safe_file_lock(file_path: str, timeout: int = 10):
    """Context manager for safe file locking"""
    lock_path = f"{file_path}.lock"
    lock = FileLock(lock_path, timeout=timeout)
    try:
        with lock:
            yield
    except Exception as e:
        logger.error(f"Error acquiring lock for {file_path}: {str(e)}")
        raise


def safe_json_read(file_path: str, default: Any = None) -> Any:
    """Safely read JSON file with error handling"""
    try:
        if not os.path.exists(file_path):
            logger.warning(f"File {file_path} does not exist. Returning default.")
            return default if default is not None else []
        
        if os.path.getsize(file_path) == 0:
            logger.warning(f"File {file_path} is empty. Returning default.")
            return default if default is not None else []
        
        with open(file_path, 'r') as f:
            data = json.load(f)
            logger.info(f"Successfully read {file_path}")
            return data
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error in {file_path}: {str(e)}")
        return default if default is not None else []
    except Exception as e:
        logger.error(f"Error reading {file_path}: {str(e)}")
        return default if default is not None else []


def safe_json_write(file_path: str, data: Any, use_lock: bool = True) -> bool:
    """Safely write JSON file with error handling and optional locking"""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        if use_lock:
            with safe_file_lock(file_path):
                with open(file_path, 'w') as f:
                    json.dump(data, f, indent=4)
        else:
            with open(file_path, 'w') as f:
                json.dump(data, f, indent=4)
        
        logger.info(f"Successfully wrote to {file_path}")
        return True
    except Exception as e:
        logger.error(f"Error writing to {file_path}: {str(e)}")
        return False


def safe_model_load(model_path: str) -> Optional[Any]:
    """Safely load pickled model with error handling"""
    try:
        if not os.path.exists(model_path):
            logger.error(f"Model file {model_path} does not exist")
            return None
        
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        logger.info(f"Successfully loaded model from {model_path}")
        return model
    except Exception as e:
        logger.error(f"Error loading model from {model_path}: {str(e)}")
        return None


def safe_model_save(model: Any, model_path: str) -> bool:
    """Safely save model with error handling"""
    try:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        logger.info(f"Successfully saved model to {model_path}")
        return True
    except Exception as e:
        logger.error(f"Error saving model to {model_path}: {str(e)}")
        return False


def append_feedback(feedback_entry: Dict) -> bool:
    """Safely append feedback entry to feedback file"""
    try:
        with safe_file_lock(FEEDBACK_PATH):
            feedback_data = safe_json_read(FEEDBACK_PATH, [])
            feedback_data.append(feedback_entry)
            return safe_json_write(FEEDBACK_PATH, feedback_data, use_lock=False)
    except Exception as e:
        logger.error(f"Error appending feedback: {str(e)}")
        return False


def get_model_metadata() -> Dict:
    """Get model metadata with defaults"""
    default_meta = {
        "version": "Unknown",
        "last_trained": "Not available",
        "accuracy": "Unknown",
        "feedback_count": 0
    }
    
    meta = safe_json_read(META_PATH, default_meta)
    
    # Add feedback count
    feedback_data = safe_json_read(FEEDBACK_PATH, [])
    meta["feedback_count"] = len(feedback_data)
    
    return meta


def update_model_metadata(version: str, accuracy: Optional[float] = None) -> bool:
    """Update model metadata"""
    try:
        meta = {
            "version": version,
            "last_trained": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        
        if accuracy is not None:
            meta["accuracy"] = round(accuracy, 4)
        
        return safe_json_write(META_PATH, meta)
    except Exception as e:
        logger.error(f"Error updating metadata: {str(e)}")
        return False


def format_patient_data_for_display(data: Dict) -> Dict:
    """Format patient data for display in UI"""
    return {
        "Age": data.get("age"),
        "Sex": "Male" if data.get("sex") == 1 else "Female",
        "Chest Pain Type": data.get("chest_pain_type"),
        "Resting BP": f"{data.get('resting_blood_pressure')} mm Hg",
        "Cholesterol": f"{data.get('cholesterol')} mg/dl",
        "Fasting Blood Sugar": "High" if data.get("fasting_blood_sugar") == 1 else "Normal",
        "Resting ECG": data.get("resting_ecg"),
        "Max Heart Rate": data.get("max_heart_rate"),
        "Exercise Angina": "Yes" if data.get("exercise_angina") == 1 else "No",
        "Oldpeak": data.get("oldpeak"),
        "ST Slope": data.get("st_slope")
    }


def calculate_confidence_level(probability: float) -> str:
    """Calculate confidence level from probability"""
    if probability >= 80:
        return "Very High"
    elif probability >= 60:
        return "High"
    elif probability >= 40:
        return "Moderate"
    elif probability >= 20:
        return "Low"
    else:
        return "Very Low"
