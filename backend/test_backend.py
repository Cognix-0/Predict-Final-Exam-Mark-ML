import unittest
import sys
import os
from fastapi.testclient import TestClient

# Ensure project root is in path so we can import from backend
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

from backend.main import app

class TestFastAPIBackend(unittest.TestCase):
    
    def setUp(self):
        # Instantiate test client with context manager entry to trigger startup lifecycle events
        self.client = TestClient(app)
        self.client.__enter__()
        
    def tearDown(self):
        self.client.__exit__(None, None, None)
        
    def test_get_root(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        json_data = response.json()
        self.assertIn("project", json_data)
        self.assertIn("version", json_data)
        self.assertEqual(json_data["project"], "EduPredict AI - Student Exam Score Prediction System")
        
    def test_get_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.json()["status"], ["healthy", "degraded"])
        
    def test_predict_success_endpoint(self):
        # Valid student parameters payload
        payload = {
            "Gender": "Female",
            "Study_Hours_per_Week": 18.0,
            "Attendance_Rate": 90.0,
            "Past_Exam_Scores": 85.0,
            "Parental_Education_Level": "Bachelors",
            "Internet_Access_at_Home": "Yes",
            "Extracurricular_Activities": "No"
        }
        
        response = self.client.post("/predict", json=payload)
        
        # If parameters were not trained/loaded properly, response code might be 503 degraded,
        # but since we ran train.py first, it should return 200 OK. Let's assert status code is 200.
        self.assertEqual(response.status_code, 200)
        
        json_data = response.json()
        self.assertIn("predicted_final_score", json_data)
        self.assertIn("pass_fail_status", json_data)
        self.assertIsInstance(json_data["predicted_final_score"], float)
        self.assertIn(json_data["pass_fail_status"], ["Pass", "Fail"])
        
    def test_predict_invalid_categories(self):
        # Invalid categorical entry: Parental_Education_Level = "Primary" (not in allowed list)
        payload = {
            "Gender": "Female",
            "Study_Hours_per_Week": 15.0,
            "Attendance_Rate": 80.0,
            "Past_Exam_Scores": 75.0,
            "Parental_Education_Level": "Primary", # invalid category value
            "Internet_Access_at_Home": "Yes",
            "Extracurricular_Activities": "No"
        }
        
        response = self.client.post("/predict", json=payload)
        # Should fail with 422 Unprocessable Entity due to Pydantic Literal validation
        self.assertEqual(response.status_code, 422)
        
    def test_predict_out_of_bounds(self):
        # Invalid numeric entries: Attendance_Rate = 120.0 (max is 100)
        payload = {
            "Gender": "Male",
            "Study_Hours_per_Week": -5.0, # invalid negative number
            "Attendance_Rate": 120.0,     # invalid boundary score
            "Past_Exam_Scores": 75.0,
            "Parental_Education_Level": "Masters",
            "Internet_Access_at_Home": "No",
            "Extracurricular_Activities": "Yes"
        }
        
        response = self.client.post("/predict", json=payload)
        # Should fail with 422 Unprocessable Entity due to Field boundary validation
        self.assertEqual(response.status_code, 422)

    def test_get_analytics(self):
        response = self.client.get("/analytics")
        self.assertEqual(response.status_code, 200)
        
        json_data = response.json()
        self.assertIn("cost_history", json_data)
        self.assertIn("predictions", json_data)
        self.assertIn("feature_importance", json_data)
        self.assertIn("dataset_stats", json_data)
        self.assertIn("model_info", json_data)
        
        # Verify structure types
        self.assertIsInstance(json_data["cost_history"], list)
        self.assertIsInstance(json_data["predictions"], list)
        self.assertIsInstance(json_data["feature_importance"], list)
        self.assertIsInstance(json_data["dataset_stats"], dict)
        self.assertIsInstance(json_data["model_info"], dict)
        
        # Spot check prediction point keys
        if len(json_data["predictions"]) > 0:
            point = json_data["predictions"][0]
            self.assertIn("actual", point)
            self.assertIn("predicted", point)
            self.assertIn("residual", point)

if __name__ == "__main__":
    unittest.main()
