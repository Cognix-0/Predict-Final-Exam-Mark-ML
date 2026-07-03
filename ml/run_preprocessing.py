import os
import sys
import pandas as pd
import numpy as np

# Ensure project root is in path so we can import from ml
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

from ml.data_loader import StudentDataLoader
from ml.preprocessing import (
    train_test_split_scratch,
    ManualImputer,
    ManualOneHotEncoder,
    ManualStandardScaler
)

def main():
    # 1. Path Setup
    data_path = os.path.join(project_root, "data", "student_performance_prediction.csv")
    
    print("=" * 70)
    print(" PREPROCESSING PIPELINE EXECUTION (NO SCIKIT-LEARN) ")
    print("=" * 70)
    
    # 2. Load Data
    loader = StudentDataLoader(data_path)
    df = loader.load_data()
    print(f"Loaded raw dataset from: {data_path}")
    print(f"Initial shape: {df.shape} (rows, columns)\n")
    
    # 3. Handle Missing Values (Imputation)
    print("1. IMPUTING MISSING VALUES...")
    imputer = ManualImputer()
    df_imputed = imputer.fit_transform(df)
    print("   - Imputed numerical nulls using column means.")
    print("   - Imputed categorical nulls using column modes.")
    print(f"   - Stored imputation parameters for: {list(imputer.impute_values_.keys())}\n")
    
    # 4. Manual One-Hot Encoding
    print("2. ENCODING CATEGORICAL VARIABLES...")
    # The columns we want to encode as features (excluding target Pass_Fail and Student_ID)
    categorical_cols = ["Gender", "Parental_Education_Level", "Internet_Access_at_Home", "Extracurricular_Activities"]
    encoder = ManualOneHotEncoder(drop_first=True)
    df_encoded = encoder.fit_transform(df_imputed, categorical_cols=categorical_cols)
    print(f"   - Manually one-hot encoded features: {categorical_cols}")
    print("   - Dropped the first category per feature to avoid the dummy variable trap.")
    print(f"   - Shape after encoding: {df_encoded.shape} (rows, columns)\n")
    
    # 5. Separate X and y
    print("3. SEPARATING FEATURES AND TARGET...")
    # Drop identifier and target columns from X
    cols_to_drop_from_X = ["Student_ID", "Final_Exam_Score", "Pass_Fail"]
    feature_cols = [col for col in df_encoded.columns if col not in cols_to_drop_from_X]
    
    X = df_encoded[feature_cols]
    y = df_encoded["Final_Exam_Score"]
    
    print(f"   - Features isolated (X): {list(X.columns)}")
    print(f"   - Target isolated (y): Final_Exam_Score")
    print(f"   - Feature matrix shape: {X.shape}")
    print(f"   - Target vector shape: {y.shape}\n")
    
    # 6. Train/Test Split
    print("4. SPLITTING DATA INTO TRAINING AND TEST SETS...")
    test_size = 0.2
    X_train, X_test, y_train, y_test = train_test_split_scratch(
        X, y, test_size=test_size, random_state=42
    )
    print(f"   - Split ratio: {int((1-test_size)*100)}% Train, {int(test_size*100)}% Test")
    print(f"   - X_train shape: {X_train.shape} | X_test shape: {X_test.shape}")
    print(f"   - y_train shape: {y_train.shape} | y_test shape: {y_test.shape}\n")
    
    # 7. Feature Scaling (Z-Score Standardization)
    print("5. STANDARDIZING NUMERICAL FEATURES...")
    # Identify which columns in X are numeric features (e.g. Study_Hours_per_Week, Attendance_Rate, Past_Exam_Scores)
    # The dummy columns are already binary, but we standard scale all features or only continuous ones.
    # Note: For Multiple Linear Regression with Gradient Descent, standardizing all features (including dummy variables)
    # helps optimization converge faster and keeps gradients stable.
    scaler = ManualStandardScaler()
    scaler.fit(X_train)
    
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("   - Scaled feature matrices using Z-score standardization: z = (x - mean) / std")
    print("   - Fitted mean and standard deviation on training set only to prevent leakage.")
    print("   - Scaling parameters:")
    for i, col in enumerate(X.columns):
        print(f"     * {col:<32} -> Mean: {scaler.means_[i]:.3f} | Std: {scaler.stds_[i]:.3f}")
    
    print("\n   - Verifying scaled training set properties:")
    scaled_means = np.mean(X_train_scaled, axis=0)
    scaled_stds = np.std(X_train_scaled, axis=0)
    print(f"     * Mean of scaled training features (should be near 0.0): {np.allclose(scaled_means, 0.0)}")
    print(f"     * Std of scaled training features (should be near 1.0): {np.allclose(scaled_stds, 1.0)}")
    
    print("\n" + "=" * 70)
    print(" PREPROCESSING PIPELINE SUCCESSFULLY VERIFIED ")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    main()
