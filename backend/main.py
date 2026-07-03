import os
import sys
import numpy as np
from typing import Literal
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

# Ensure project root is in path so we can import from ml
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

from fastapi.middleware.cors import CORSMiddleware
from ml.persistence import load_model

app = FastAPI(
    title="EduPredict AI - Student Exam Score Prediction API",
    description="Production-quality API serving a custom Multiple Linear Regression model from scratch.",
    version="1.0.0"
)

# Load configuration paths and environment settings
MODEL_DIR = os.getenv("MODEL_DIR", os.path.join(project_root, "results"))
DATA_DIR = os.getenv("DATA_DIR", os.path.join(project_root, "data"))
CORS_ORIGINS_STR = os.getenv("CORS_ORIGINS", "*")
CORS_ORIGINS = [orig.strip() for orig in CORS_ORIGINS_STR.split(",") if orig.strip()]

# Enable CORS for frontend cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model state and telemetry caches
model = None
scaler = None
cost_history = []
actual_vs_predicted_points = []
feature_importance_list = []
dataset_stats = {}
model_info = {}

# 1. Pydantic Schemas for Input Validation
class StudentPredictionInput(BaseModel):
    Gender: Literal["Male", "Female"] = Field(
        ..., 
        description="Gender of the student"
    )
    Study_Hours_per_Week: float = Field(
        ..., 
        ge=0.0, 
        le=168.0, 
        description="Average number of study hours per week (0 to 168)"
    )
    Attendance_Rate: float = Field(
        ..., 
        ge=0.0, 
        le=100.0, 
        description="Attendance percentage rate (0 to 100)"
    )
    Past_Exam_Scores: float = Field(
        ..., 
        ge=0.0, 
        le=100.0, 
        description="Average score of previous exams (0 to 100)"
    )
    Parental_Education_Level: Literal["High School", "Bachelors", "Masters", "PhD"] = Field(
        ..., 
        description="Education level of the student's parents"
    )
    Internet_Access_at_Home: Literal["Yes", "No"] = Field(
        ..., 
        description="Whether the student has home internet access"
    )
    Extracurricular_Activities: Literal["Yes", "No"] = Field(
        ..., 
        description="Whether the student participates in extracurricular activities"
    )

class StudentPredictionResponse(BaseModel):
    predicted_final_score: float = Field(
        ..., 
        description="Predicted final exam score (50 to 100)"
    )
    pass_fail_status: Literal["Pass", "Fail"] = Field(
        ..., 
        description="Passing status based on a passing threshold of 60%"
    )


# 2. Lifecycle Events (Startup model load)
@app.on_event("startup")
def startup_load_assets():
    global model, scaler, cost_history, actual_vs_predicted_points, feature_importance_list, dataset_stats, model_info
    try:
        # Load weights, bias, and scaler
        model, scaler = load_model(MODEL_DIR)
        
        # Load training cost convergence history
        cost_history_path = os.path.join(MODEL_DIR, "cost_history.npy")
        if os.path.exists(cost_history_path):
            cost_history = np.load(cost_history_path).tolist()
        else:
            cost_history = []
            
        # Load test sets and features definitions
        test_x_path = os.path.join(DATA_DIR, "X_test_scaled.npy")
        test_y_path = os.path.join(DATA_DIR, "y_test.npy")
        train_x_path = os.path.join(DATA_DIR, "X_train_scaled.npy")
        feature_names_path = os.path.join(DATA_DIR, "feature_names.txt")
        
        feature_names = []
        if os.path.exists(feature_names_path):
            with open(feature_names_path, "r") as f:
                feature_names = f.read().splitlines()
                
        # Generate feature weights importance
        if model.w is not None and len(feature_names) == len(model.w):
            feature_importance_list = [
                {"name": name, "weight": float(model.w[i])}
                for i, name in enumerate(feature_names)
            ]
            feature_importance_list.sort(key=lambda x: abs(x["weight"]), reverse=True)
            
        # Generate predictions comparison on the test split
        if os.path.exists(test_x_path) and os.path.exists(test_y_path):
            X_test = np.load(test_x_path)
            y_test = np.load(test_y_path)
            
            y_pred = model.predict(X_test)
            
            actual_vs_predicted_points = [
                {
                    "index": i,
                    "actual": float(y_test[i]),
                    "predicted": float(y_pred[i]),
                    "residual": float(y_test[i] - y_pred[i])
                }
                for i in range(len(y_test))
            ]
            
            # Compute evaluation statistics
            errors = y_pred - y_test
            mse = float(np.mean(errors ** 2))
            rmse = float(np.sqrt(mse))
            mae = float(np.mean(np.abs(errors)))
            
            mean_y = np.mean(y_test)
            ss_res = np.sum(errors ** 2)
            ss_tot = np.sum((y_test - mean_y) ** 2)
            r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
            
            model_info = {
                "r2_score": r2,
                "rmse": rmse,
                "mse": mse,
                "mae": mae,
                "learning_rate": 0.05,
                "iterations": 1000
            }
            
            train_shape = [0, 0]
            if os.path.exists(train_x_path):
                X_train = np.load(train_x_path)
                train_shape = list(X_train.shape)
                
            dataset_stats = {
                "train_samples": train_shape[0],
                "test_samples": len(y_test),
                "num_features": len(feature_names),
                "features": feature_names
            }
            
        print("Model assets and analytics statistics loaded and cached successfully.")
    except Exception as e:
        print(f"Error loading model parameters: {str(e)}")
        print("API will run, but requests requiring model assets will fail until they are present.")


# 3. Preprocessing Helper (Manual One-Hot Encoding)
def manual_one_hot_encode(data: StudentPredictionInput) -> np.ndarray:
    """Manually one-hot encodes categorical fields to match the 9 feature column order:
    
    1. Study_Hours_per_Week
    2. Attendance_Rate
    3. Past_Exam_Scores
    4. Gender_Male (1 if Male, 0 if Female)
    5. Parental_Education_Level_High School (1 if High School, 0 otherwise)
    6. Parental_Education_Level_Masters (1 if Masters, 0 otherwise)
    7. Parental_Education_Level_PhD (1 if PhD, 0 otherwise)
       (Reference baseline is Bachelors)
    8. Internet_Access_at_Home_Yes (1 if Yes, 0 if No)
    9. Extracurricular_Activities_Yes (1 if Yes, 0 if No)
    """
    # Numerical features
    study_hours = data.Study_Hours_per_Week
    attendance = data.Attendance_Rate
    past_scores = data.Past_Exam_Scores
    
    # Encode Gender (Gender_Male)
    gender_male = 1.0 if data.Gender == "Male" else 0.0
    
    # Encode Parental Education (reference: Bachelors)
    edu = data.Parental_Education_Level
    edu_high_school = 1.0 if edu == "High School" else 0.0
    edu_masters = 1.0 if edu == "Masters" else 0.0
    edu_phd = 1.0 if edu == "PhD" else 0.0
    
    # Encode Internet Access (Internet_Access_at_Home_Yes)
    internet_yes = 1.0 if data.Internet_Access_at_Home == "Yes" else 0.0
    
    # Encode Extracurricular Activities (Extracurricular_Activities_Yes)
    extra_yes = 1.0 if data.Extracurricular_Activities == "Yes" else 0.0
    
    # Combine in correct training order
    feature_vector = np.array([
        study_hours,
        attendance,
        past_scores,
        gender_male,
        edu_high_school,
        edu_masters,
        edu_phd,
        internet_yes,
        extra_yes
    ])
    
    return feature_vector


# 4. API Routes
@app.get("/")
def get_root():
    """Landing route returning basic metadata details."""
    model_loaded = (model is not None and scaler is not None)
    return {
        "project": "EduPredict AI - Student Exam Score Prediction System",
        "description": "Educational Linear Regression model predicting exam performance built completely from scratch.",
        "version": "1.0.0",
        "model_status": "Ready" if model_loaded else "Awaiting training parameters"
    }

@app.get("/health")
def get_health():
    """Health check route."""
    model_loaded = (model is not None and scaler is not None)
    if not model_loaded:
        # API is healthy, but model components are not loaded
        return {"status": "degraded", "detail": "API running, but weights.npy and scaler_means.npy are missing."}
    return {"status": "healthy"}

@app.post("/predict", response_model=StudentPredictionResponse, status_code=status.HTTP_200_OK)
def predict_score(payload: StudentPredictionInput):
    """Predicts a student's final exam score using manual preprocessing and custom linear regression prediction."""
    global model, scaler
    if model is None or scaler is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not trained or loaded yet. Weights and scaling parameters must be present in results/ directory."
        )
        
    try:
        # 1. Manual One-Hot Encoding
        X_raw = manual_one_hot_encode(payload)
        
        # 2. Manual Standard Scaling
        # Shape must be 2D (1, D) for the scaler transform
        X_scaled = scaler.transform(X_raw.reshape(1, -1))
        
        # 3. Model predict using numpy dot products
        predicted_score = model.predict(X_scaled[0])
        
        # Clip score between realistic student exam boundaries [0.0, 100.0]
        predicted_score = float(np.clip(predicted_score, 0.0, 100.0))
        
        # Determine pass fail status (passing score threshold: 60%)
        pass_fail = "Pass" if predicted_score >= 60.0 else "Fail"
        
        return StudentPredictionResponse(
            predicted_final_score=round(predicted_score, 1),
            pass_fail_status=pass_fail
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )

@app.get("/analytics")
def get_analytics():
    """Returns model performance statistics, feature coefficients, and convergence history."""
    global model, cost_history, actual_vs_predicted_points, feature_importance_list, dataset_stats, model_info
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not trained or loaded yet."
        )
        
    return {
        "cost_history": cost_history,
        "predictions": actual_vs_predicted_points,
        "feature_importance": feature_importance_list,
        "dataset_stats": dataset_stats,
        "model_info": model_info
    }
