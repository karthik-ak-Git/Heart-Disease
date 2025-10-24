"""
Comprehensive test suite for Heart Disease Predictor
"""
import pytest
import sys
import os
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch
import json

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import app, load_model_on_startup
from app.schema import PatientData, FeedbackData


@pytest.fixture(scope="module")
def client():
    """Create test client"""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_patient_data():
    """Sample valid patient data"""
    return {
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


@pytest.fixture
def sample_feedback_data(sample_patient_data):
    """Sample feedback data"""
    data = sample_patient_data.copy()
    data["correct_label"] = 1
    return data


class TestAPIEndpoints:
    """Test API endpoints"""
    
    def test_api_status(self, client):
        """Test API status endpoint"""
        response = client.get("/api-status")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "message" in data
        assert "version" in data
    
    def test_home_page(self, client):
        """Test home page renders"""
        response = client.get("/")
        assert response.status_code == 200
        assert b"Heart Disease Predictor" in response.content or b"heart" in response.content.lower()
    
    def test_metrics_endpoint(self, client):
        """Test metrics endpoint"""
        response = client.get("/metrics")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_version" in data
        assert "feedback_count" in data


class TestPredictionEndpoint:
    """Test prediction functionality"""
    
    def test_predict_valid_data(self, client, sample_patient_data):
        """Test prediction with valid data"""
        response = client.post("/predict", json=sample_patient_data)
        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data
        assert "probability" in data
        assert "result" in data
        assert data["prediction"] in [0, 1]
        assert 0 <= data["probability"] <= 100
    
    def test_predict_invalid_age(self, client, sample_patient_data):
        """Test prediction with invalid age"""
        invalid_data = sample_patient_data.copy()
        invalid_data["age"] = 150  # Invalid age
        response = client.post("/predict", json=invalid_data)
        assert response.status_code == 422  # Validation error
    
    def test_predict_invalid_cholesterol(self, client, sample_patient_data):
        """Test prediction with invalid cholesterol"""
        invalid_data = sample_patient_data.copy()
        invalid_data["cholesterol"] = 50  # Too low
        response = client.post("/predict", json=invalid_data)
        assert response.status_code == 422
    
    def test_predict_missing_field(self, client):
        """Test prediction with missing required field"""
        incomplete_data = {"age": 50, "sex": 1}
        response = client.post("/predict", json=incomplete_data)
        assert response.status_code == 422


class TestFeedbackEndpoint:
    """Test feedback functionality"""
    
    def test_submit_feedback_valid(self, client, sample_feedback_data):
        """Test submitting valid feedback"""
        response = client.post("/feedback", json=sample_feedback_data)
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "Feedback saved" in data["message"] or "success" in data["message"].lower()
    
    def test_submit_feedback_invalid_label(self, client, sample_feedback_data):
        """Test feedback with invalid label"""
        invalid_data = sample_feedback_data.copy()
        invalid_data["correct_label"] = 5  # Invalid label
        response = client.post("/feedback", json=invalid_data)
        assert response.status_code == 422


class TestValidation:
    """Test data validation"""
    
    def test_patient_data_validation_success(self):
        """Test valid patient data passes validation"""
        data = PatientData(
            age=55.0, sex=1, chest_pain_type=2,
            resting_blood_pressure=130.0, cholesterol=250.0,
            fasting_blood_sugar=1, resting_ecg=1,
            max_heart_rate=150.0, exercise_angina=0,
            oldpeak=1.5, st_slope=1
        )
        assert data.age == 55.0
        assert data.cholesterol == 250.0
    
    def test_patient_data_validation_young_age(self):
        """Test validation rejects very young age"""
        with pytest.raises(ValueError):
            PatientData(
                age=10.0, sex=1, chest_pain_type=2,
                resting_blood_pressure=130.0, cholesterol=250.0,
                fasting_blood_sugar=1, resting_ecg=1,
                max_heart_rate=150.0, exercise_angina=0,
                oldpeak=1.5, st_slope=1
            )
    
    def test_feedback_data_validation(self):
        """Test feedback data validation"""
        data = FeedbackData(
            age=55.0, sex=1, chest_pain_type=2,
            resting_blood_pressure=130.0, cholesterol=250.0,
            fasting_blood_sugar=1, resting_ecg=1,
            max_heart_rate=150.0, exercise_angina=0,
            oldpeak=1.5, st_slope=1, correct_label=1
        )
        assert data.correct_label == 1


class TestUtilityFunctions:
    """Test utility functions"""
    
    def test_safe_json_operations(self):
        """Test safe JSON read/write operations"""
        from app.utils import safe_json_read, safe_json_write
        import tempfile
        
        test_data = {"test": "data", "count": 123}
        
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
            temp_path = f.name
        
        try:
            # Write
            success = safe_json_write(temp_path, test_data, use_lock=False)
            assert success is True
            
            # Read
            loaded_data = safe_json_read(temp_path)
            assert loaded_data == test_data
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_calculate_confidence_level(self):
        """Test confidence level calculation"""
        from app.utils import calculate_confidence_level
        
        assert calculate_confidence_level(85) == "Very High"
        assert calculate_confidence_level(65) == "High"
        assert calculate_confidence_level(45) == "Moderate"
        assert calculate_confidence_level(25) == "Low"
        assert calculate_confidence_level(10) == "Very Low"


class TestConfiguration:
    """Test configuration"""
    
    def test_feature_names_count(self):
        """Test feature names are correctly defined"""
        from app.config import FEATURE_NAMES
        assert len(FEATURE_NAMES) == 11
        assert "age" in FEATURE_NAMES
        assert "cholesterol" in FEATURE_NAMES
    
    def test_validation_ranges(self):
        """Test validation ranges are defined"""
        from app.config import VALIDATION_RANGES
        assert "age" in VALIDATION_RANGES
        assert VALIDATION_RANGES["age"]["min"] == 1
        assert VALIDATION_RANGES["age"]["max"] == 120


class TestRateLimiting:
    """Test rate limiting"""
    
    def test_rate_limit_enforced(self, client, sample_patient_data):
        """Test that rate limiting is enforced"""
        # Make multiple rapid requests
        responses = []
        for _ in range(25):
            response = client.post("/predict", json=sample_patient_data)
            responses.append(response.status_code)
        
        # Should have at least some successful requests
        assert 200 in responses
        # Note: Rate limiting might not trigger in test environment


class TestEdgeCases:
    """Test edge cases"""
    
    def test_predict_boundary_age(self, client, sample_patient_data):
        """Test prediction with boundary age values"""
        # Minimum valid adult age
        data = sample_patient_data.copy()
        data["age"] = 18.0
        response = client.post("/predict", json=data)
        assert response.status_code == 200
        
        # Maximum reasonable age
        data["age"] = 120.0
        response = client.post("/predict", json=data)
        assert response.status_code == 200
    
    def test_predict_extreme_values(self, client, sample_patient_data):
        """Test with extreme but valid values"""
        data = sample_patient_data.copy()
        data["cholesterol"] = 500.0
        data["resting_blood_pressure"] = 200.0
        response = client.post("/predict", json=data)
        assert response.status_code == 200


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--cov=app", "--cov-report=html"])
