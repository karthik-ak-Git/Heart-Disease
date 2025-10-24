# Heart Disease Predictor

A professional FastAPI-based web application for predicting heart disease risk using machine learning. Features comprehensive validation, feedback-driven model retraining, and PDF report generation.

## Features

- **ML-Powered Predictions**: Random Forest classifier with 11 clinical parameters
- **Web Interface**: User-friendly form for predictions
- **REST API**: JSON endpoints for integration
- **PDF Reports**: Downloadable health assessment reports
- **Feedback System**: Continuous model improvement through user feedback
- **Rate Limiting**: Protected endpoints for production use
- **Comprehensive Validation**: Input validation with realistic medical ranges

## Quick Start

### Installation

1. **Install dependencies**
```bash
pip install -r requirements.txt
```

2. **Train the model** (if model.pkl doesn't exist)
```bash
python train_model.py
```

3. **Run the application**
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Or use the quick start script:
```bash
python start.py
```

### Access the Application

- **Web UI**: http://localhost:8000
- **API Documentation**: http://localhost:8000/api/docs
- **Alternative Docs**: http://localhost:8000/api/redoc

## Docker Deployment

```bash
# Build and run
docker-compose up -d

# Stop
docker-compose down
```

## Project Structure

```
Heart-Disease/
├── app/
│   ├── config.py              # Configuration & constants
│   ├── main.py                # FastAPI application
│   ├── schema.py              # Pydantic models
│   ├── utils.py               # Utility functions
│   ├── model_trainer.py       # Model training logic
│   ├── report_generator.py    # PDF generation
│   ├── templates/             # HTML templates
│   ├── model.pkl              # Trained model
│   ├── model_meta.json        # Model metadata
│   └── feedback_data.json     # User feedback
├── tests/
│   └── test_api.py            # Test suite
├── dataset.csv                # Training dataset
├── train_model.py             # Initial training script
├── retrain_model.py           # Retraining script
├── requirements.txt           # Dependencies
└── Dockerfile                 # Container definition
```

## API Endpoints

### Health & Status
- `GET /` - Web UI interface
- `GET /api-status` - API health check
- `GET /metrics` - Model metrics

### Predictions
- `POST /predict` - Make prediction (JSON)
- `POST /predict-ui` - Make prediction (Form)
- `POST /download-report` - Generate PDF report

### Feedback & Management
- `POST /feedback` - Submit feedback (JSON)
- `POST /feedback-ui` - Submit feedback (Form)
- `POST /retrain` - Trigger model retraining
- `DELETE /reset-feedback` - Clear feedback log

## API Usage Example

```python
import requests

data = {
    "age": 55.0,
    "sex": 1,
    "chest_pain_type": 2,
    "resting_blood_pressure": 130.0,
    "cholesterol": 250.0,
    "fasting_blood_sugar": 1,
    "resting_ecg": 1,
    "max_heart_rate": 150.0,
    "exercise_angina": 0,
    "oldpeak": 1.5,
    "st_slope": 1
}

response = requests.post("http://localhost:8000/predict", json=data)
print(response.json())
```

## Input Features

| Feature | Description | Range | Unit |
|---------|-------------|-------|------|
| Age | Patient's age | 18-120 | years |
| Sex | Gender | 0-1 | 0=Female, 1=Male |
| Chest Pain Type | Type of chest pain | 0-3 | categorical |
| Resting BP | Resting blood pressure | 50-250 | mm Hg |
| Cholesterol | Serum cholesterol | 100-600 | mg/dl |
| Fasting Blood Sugar | > 120 mg/dl | 0-1 | boolean |
| Resting ECG | ECG results | 0-2 | categorical |
| Max Heart Rate | Maximum heart rate | 50-250 | bpm |
| Exercise Angina | Exercise induced angina | 0-1 | boolean |
| Oldpeak | ST depression | -5 to 10 | numeric |
| ST Slope | ST segment slope | 0-2 | categorical |

## Model Information

- **Algorithm**: Random Forest Classifier
- **Features**: 11 clinical parameters
- **Preprocessing**: StandardScaler normalization
- **Hyperparameters**: 100 estimators, max depth 5
- **Validation**: Train-test split with stratification

## Feedback System

The application collects user feedback to improve model accuracy:
1. Users provide corrections for predictions
2. Feedback stored in `app/feedback_data.json`
3. Run `retrain_model.py` to incorporate feedback
4. Model automatically updates with improved accuracy

## Testing

```bash
# Install test dependencies
pip install -r requirements-dev.txt

# Run tests
pytest

# Run with coverage
pytest --cov=app --cov-report=html
```

## Configuration

Edit `app/config.py` to customize:
- Model hyperparameters
- Validation ranges
- File paths
- Rate limits
- Health thresholds

## Requirements

- Python 3.9+
- FastAPI
- Uvicorn
- Pandas
- Scikit-learn
- ReportLab
- Other dependencies in requirements.txt

## Security Features

- Input validation with Pydantic
- Rate limiting on all endpoints
- CORS configuration
- Safe file operations with locking
- Comprehensive error handling

## Troubleshooting

### Model Not Found
```bash
python train_model.py
```

### Import Errors
```bash
pip install -r requirements.txt
```

### Port Already in Use
```bash
uvicorn app.main:app --port 8001
```

## License

MIT License

## Acknowledgments

- Dataset: UCI Heart Disease Dataset
- Framework: FastAPI
- ML Library: scikit-learn

---

**Made with ❤️ for better healthcare through AI**
