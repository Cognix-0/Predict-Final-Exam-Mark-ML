import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
from ml.linear_regression import MultipleLinearRegression

def plot_convergence(cost_history, output_path):
    """Generates a premium-quality line plot showing the convergence of Gradient Descent cost."""
    # Matplotlib styling
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["axes.edgecolor"] = "#cccccc"
    plt.rcParams["axes.linewidth"] = 0.8
    
    plt.figure(figsize=(10, 6))
    
    # Plot cost curve
    plt.plot(
        range(1, len(cost_history) + 1), 
        cost_history, 
        color="#3b82f6", 
        linewidth=2, 
        label=r"Training Cost $J(\mathbf{w}, b)$"
    )
    
    # Adding annotations for start and end costs
    plt.scatter([1], [cost_history[0]], color="#ef4444", s=50, zorder=5, label=f"Initial Cost: {cost_history[0]:.2f}")
    plt.scatter([len(cost_history)], [cost_history[-1]], color="#10b981", s=50, zorder=5, label=f"Final Cost: {cost_history[-1]:.2f}")
    
    plt.title("Multiple Linear Regression: Gradient Descent Convergence", fontsize=14, fontweight="bold", pad=15, color="#1f2937")
    plt.xlabel("Iteration Step", fontsize=11, fontweight="semibold", color="#1f2937")
    plt.ylabel(r"Mean Squared Error Cost $J(\mathbf{w},b)$", fontsize=11, fontweight="semibold", color="#1f2937")
    
    # Display legends and clean grid
    plt.legend(frameon=True, facecolor="white", edgecolor="none")
    plt.tight_layout()
    
    # Save the figure
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Saved convergence plot to: {output_path}")

def compute_metrics(y_true, y_pred):
    """Calculates regression metrics from scratch: MSE, RMSE, and R2 (Coefficient of Determination)."""
    m = len(y_true)
    errors = y_pred - y_true
    
    # 1. Mean Squared Error (MSE)
    mse = np.sum(errors ** 2) / m
    
    # 2. Root Mean Squared Error (RMSE)
    rmse = np.sqrt(mse)
    
    # 3. R2 Score (1 - SS_res / SS_tot)
    y_mean = np.mean(y_true)
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((y_true - y_mean) ** 2)
    r2 = 1.0 - (ss_res / ss_tot)
    
    return mse, rmse, r2

def main():
    # 1. Paths
    data_path = os.path.join(project_root, "data", "student_performance_prediction.csv")
    results_dir = os.path.join(project_root, "results")
    
    print("=" * 70)
    print(" MULTIPLE LINEAR REGRESSION TRAINING PIPELINE ")
    print("=" * 70)
    
    # 2. Data loading and preprocessing pipeline
    loader = StudentDataLoader(data_path)
    df = loader.load_data()
    
    # Impute missing values
    imputer = ManualImputer()
    df_imputed = imputer.fit_transform(df)
    
    # Encode categorical variables
    categorical_cols = ["Gender", "Parental_Education_Level", "Internet_Access_at_Home", "Extracurricular_Activities"]
    encoder = ManualOneHotEncoder(drop_first=True)
    df_encoded = encoder.fit_transform(df_imputed, categorical_cols=categorical_cols)
    
    # Isolate features X and targets y
    cols_to_drop = ["Student_ID", "Final_Exam_Score", "Pass_Fail"]
    feature_cols = [c for c in df_encoded.columns if c not in cols_to_drop]
    X = df_encoded[feature_cols]
    y = df_encoded["Final_Exam_Score"]
    
    # Train/Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split_scratch(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale Features
    scaler = ManualStandardScaler()
    scaler.fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 3. Model Training via Batch Gradient Descent
    print("Training model using Batch Gradient Descent from scratch...")
    model = MultipleLinearRegression()
    
    # Hyperparameters
    learning_rate = 0.05
    num_iters = 1200
    
    w_opt, b_opt, cost_history = model.gradient_descent(
        X_train_scaled, 
        y_train, 
        learning_rate=learning_rate, 
        num_iters=num_iters, 
        verbose=True
    )
    
    print("\nModel trained successfully!")
    print(f"Optimal Bias (Intercept): {b_opt:.4f}")
    print("Optimal Weights (Coefficients):")
    for i, col in enumerate(X.columns):
        print(f"  * {col:<32} -> {w_opt[i]:+.4f}")
    
    # 4. Generate Convergence Plot
    plot_path = os.path.join(results_dir, "gradient_descent_convergence.png")
    plot_convergence(cost_history, plot_path)
    
    # 5. Model Evaluation
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)
    
    train_mse, train_rmse, train_r2 = compute_metrics(y_train, y_train_pred)
    test_mse, test_rmse, test_r2 = compute_metrics(y_test, y_test_pred)
    
    print("\n" + "-" * 40)
    print(" MODEL PERFORMANCE METRICS (FROM SCRATCH) ")
    print("-" * 40)
    print(f"Training Set:")
    print(f"  - Mean Squared Error (MSE):       {train_mse:.4f}")
    print(f"  - Root Mean Squared Error (RMSE):  {train_rmse:.4f}")
    print(f"  - R² Score (R-squared):           {train_r2:.4f}")
    print(f"Testing Set:")
    print(f"  - Mean Squared Error (MSE):       {test_mse:.4f}")
    print(f"  - Root Mean Squared Error (RMSE):  {test_rmse:.4f}")
    print(f"  - R² Score (R-squared):           {test_r2:.4f}")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    main()
