import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import os
import sys

# Add app to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.config import FEATURE_NAMES, MODEL_PATH, DATASET_PATH, MODEL_CONFIG
from app.utils import update_model_metadata, logger

# Load dataset
try:
    df = pd.read_csv(DATASET_PATH)
    logger.info(f"Dataset loaded: {df.shape}")
except FileNotFoundError:
    logger.error(f"Dataset not found at {DATASET_PATH}")
    print(f"❌ Error: Dataset not found at {DATASET_PATH}")
    sys.exit(1)

# Rename target column if needed
if 'target' in df.columns:
    df.rename(columns={'target': 'label'}, inplace=True)
elif 'class' in df.columns:
    df.rename(columns={'class': 'label'}, inplace=True)

# Ensure all required features are present
X = df[FEATURE_NAMES]
y = df["label"]

logger.info(f"Features: {X.shape}, Labels: {y.shape}")
logger.info(f"Label distribution: {y.value_counts().to_dict()}")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=MODEL_CONFIG["test_size"], 
    stratify=y, 
    random_state=MODEL_CONFIG["random_state"]
)

# Pipeline: Scaler + Classifier
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(
        n_estimators=MODEL_CONFIG["n_estimators"],
        max_depth=MODEL_CONFIG["max_depth"],
        random_state=MODEL_CONFIG["random_state"],
        n_jobs=-1
    ))
])

# Train model
logger.info("Training model...")
pipeline.fit(X_train, y_train)

# Evaluate
y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "="*60)
print("Model Evaluation Report")
print("="*60)
print(f"\nAccuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
with open(MODEL_PATH, "wb") as f:
    pickle.dump(pipeline, f)

# Update metadata
update_model_metadata("v1.0_initial", accuracy)

logger.info(f"Model saved to {MODEL_PATH}")
print(f"\n✅ Model trained and saved successfully to {MODEL_PATH}")
print(f"📊 Accuracy: {accuracy:.2%}")

