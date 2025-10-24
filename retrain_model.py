"""
Legacy retraining script - kept for backward compatibility
Use app.model_trainer.retrain_model_safe() for production
"""
import sys
import os

# Add app to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.model_trainer import retrain_model_safe
from app.utils import logger

if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("Starting Legacy Retrain Script")
    logger.info("=" * 60)
    
    success, message, accuracy = retrain_model_safe()
    
    if success:
        print(f"✅ {message}")
        print(f"📊 Model Accuracy: {accuracy:.2%}")
        logger.info(f"Retraining completed with accuracy: {accuracy:.2%}")
    else:
        print(f"❌ Retraining failed: {message}")
        logger.error(f"Retraining failed: {message}")
        sys.exit(1)
