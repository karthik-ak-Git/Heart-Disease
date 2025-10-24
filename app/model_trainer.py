"""
Safe Model Training and Retraining Module
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from datetime import datetime
from typing import Tuple
import os

from app.config import (
    FEATURE_NAMES, DATASET_PATH, FEEDBACK_PATH, MODEL_PATH, META_PATH, MODEL_CONFIG
)
from app.utils import (
    safe_json_read, safe_model_save, update_model_metadata, logger
)


def load_and_prepare_data() -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load and prepare training data from original dataset and feedback
    
    Returns:
        Tuple of (X, y) - features and labels
    """
    try:
        # Load original dataset
        if not os.path.exists(DATASET_PATH):
            raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")
        
        df = pd.read_csv(DATASET_PATH)
        logger.info(f"Loaded original dataset: {df.shape}")
        
        # Standardize column names
        if 'class' in df.columns:
            df.rename(columns={'class': 'label'}, inplace=True)
        elif 'target' in df.columns:
            df.rename(columns={'target': 'label'}, inplace=True)
        
        # Load feedback data
        feedback_data = safe_json_read(FEEDBACK_PATH, [])
        
        if feedback_data:
            logger.info(f"Loading {len(feedback_data)} feedback entries")
            feedback_df = pd.DataFrame(feedback_data)
            
            # Map feedback column names to canonical names
            column_mapping = {
                "chest_pain_type": "chest pain type",
                "resting_blood_pressure": "resting bp s",
                "fasting_blood_sugar": "fasting blood sugar",
                "resting_ecg": "resting ecg",
                "max_heart_rate": "max heart rate",
                "exercise_angina": "exercise angina",
                "st_slope": "ST slope",
                "correct_label": "label"
            }
            
            # Only rename columns that exist
            existing_mappings = {k: v for k, v in column_mapping.items() if k in feedback_df.columns}
            feedback_df.rename(columns=existing_mappings, inplace=True)
            
            # Select only relevant columns
            relevant_cols = FEATURE_NAMES + ['label']
            feedback_df = feedback_df[[col for col in relevant_cols if col in feedback_df.columns]]
            
            # Combine datasets
            df = pd.concat([df, feedback_df], ignore_index=True)
            logger.info(f"Combined dataset shape: {df.shape}")
        
        # Separate features and labels
        if 'label' not in df.columns:
            raise ValueError("Label column not found in dataset")
        
        X = df[FEATURE_NAMES]
        y = df['label']
        
        # Check for missing values
        if X.isnull().any().any():
            logger.warning("Missing values detected in features. Filling with median.")
            X = X.fillna(X.median())
        
        logger.info(f"Final dataset - Features: {X.shape}, Labels: {y.shape}")
        logger.info(f"Label distribution: {y.value_counts().to_dict()}")
        
        return X, y
    
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise


def train_model(X: pd.DataFrame, y: pd.Series) -> Tuple[Pipeline, float, str]:
    """
    Train the heart disease prediction model
    
    Args:
        X: Feature matrix
        y: Label vector
    
    Returns:
        Tuple of (trained_pipeline, accuracy, report)
    """
    try:
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=MODEL_CONFIG["test_size"],
            stratify=y,
            random_state=MODEL_CONFIG["random_state"]
        )
        
        logger.info(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
        
        # Create pipeline
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=MODEL_CONFIG["n_estimators"],
                max_depth=MODEL_CONFIG["max_depth"],
                random_state=MODEL_CONFIG["random_state"],
                n_jobs=-1  # Use all CPU cores
            ))
        ])
        
        # Train model
        logger.info("Training model...")
        pipeline.fit(X_train, y_train)
        
        # Evaluate
        y_pred = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Generate detailed report
        report = classification_report(y_test, y_pred, output_dict=False)
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        logger.info(f"\nModel Evaluation:")
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"\nClassification Report:\n{report}")
        logger.info(f"Confusion Matrix:\n{conf_matrix}")
        
        return pipeline, accuracy, report
    
    except Exception as e:
        logger.error(f"Error training model: {str(e)}")
        raise


def retrain_model_safe() -> Tuple[bool, str, float]:
    """
    Safely retrain the model with error handling
    
    Returns:
        Tuple of (success, message, accuracy)
    """
    try:
        logger.info("Starting model retraining...")
        
        # Load and prepare data
        X, y = load_and_prepare_data()
        
        if len(X) < 50:
            return False, "Insufficient data for training (minimum 50 samples required)", 0.0
        
        # Train model
        pipeline, accuracy, report = train_model(X, y)
        
        # Save model
        success = safe_model_save(pipeline, MODEL_PATH)
        
        if not success:
            return False, "Failed to save trained model", 0.0
        
        # Update metadata
        version = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        update_model_metadata(version, accuracy)
        
        logger.info(f"Model retraining completed successfully. Accuracy: {accuracy:.4f}")
        
        return True, "Model retrained successfully", accuracy
    
    except FileNotFoundError as e:
        error_msg = f"Dataset file not found: {str(e)}"
        logger.error(error_msg)
        return False, error_msg, 0.0
    
    except ValueError as e:
        error_msg = f"Data validation error: {str(e)}"
        logger.error(error_msg)
        return False, error_msg, 0.0
    
    except Exception as e:
        error_msg = f"Unexpected error during retraining: {str(e)}"
        logger.error(error_msg)
        return False, error_msg, 0.0


if __name__ == "__main__":
    """Allow running this module directly for manual retraining"""
    success, message, accuracy = retrain_model_safe()
    
    if success:
        print(f"✅ {message}")
        print(f"📊 Accuracy: {accuracy:.2%}")
    else:
        print(f"❌ {message}")
