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
from ml.persistence import save_model

def preprocess_and_save_data():
    """Runs the preprocessing pipeline and saves processed arrays to data/ folder."""
    data_dir = os.path.join(project_root, "data")
    raw_csv = os.path.join(data_dir, "student_performance_prediction.csv")
    
    # 1. Load raw data
    loader = StudentDataLoader(raw_csv)
    df = loader.load_data()
    
    # 2. Impute NaNs
    imputer = ManualImputer()
    df_imputed = imputer.fit_transform(df)
    
    # 3. Encode categorical columns
    categorical_cols = ["Gender", "Parental_Education_Level", "Internet_Access_at_Home", "Extracurricular_Activities"]
    encoder = ManualOneHotEncoder(drop_first=True)
    df_encoded = encoder.fit_transform(df_imputed, categorical_cols=categorical_cols)
    
    # 4. Isolate features and target
    cols_to_drop = ["Student_ID", "Final_Exam_Score", "Pass_Fail"]
    feature_cols = [c for c in df_encoded.columns if c not in cols_to_drop]
    
    X = df_encoded[feature_cols]
    y = df_encoded["Final_Exam_Score"]
    
    # 5. Split train/test
    X_train, X_test, y_train, y_test = train_test_split_scratch(X, y, test_size=0.2, random_state=42)
    
    # 6. Normalize features
    scaler = ManualStandardScaler()
    scaler.fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 7. Save outputs
    np.save(os.path.join(data_dir, "X_train_scaled.npy"), X_train_scaled)
    np.save(os.path.join(data_dir, "X_test_scaled.npy"), X_test_scaled)
    np.save(os.path.join(data_dir, "y_train.npy"), y_train)
    np.save(os.path.join(data_dir, "y_test.npy"), y_test)
    
    # Save scaler parameters to data/ for recovery in train step
    np.save(os.path.join(data_dir, "scaler_means.npy"), scaler.means_)
    np.save(os.path.join(data_dir, "scaler_stds.npy"), scaler.stds_)
    
    # Save column features names
    with open(os.path.join(data_dir, "feature_names.txt"), "w") as f:
        f.write("\n".join(feature_cols))
        
    print("Preprocessed files successfully generated and saved to data/ directory.\n")

def main():
    data_dir = os.path.join(project_root, "data")
    results_dir = os.path.join(project_root, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    # Required processed files
    train_x_path = os.path.join(data_dir, "X_train_scaled.npy")
    train_y_path = os.path.join(data_dir, "y_train.npy")
    feature_names_path = os.path.join(data_dir, "feature_names.txt")
    
    # If processed files do not exist, run preprocessing automatically
    if not (os.path.exists(train_x_path) and os.path.exists(train_y_path) and os.path.exists(os.path.join(data_dir, "scaler_means.npy"))):
        print("Processed dataset files missing. Running preprocessing pipeline first...")
        preprocess_and_save_data()
        
    # Load processed training dataset
    X_train = np.load(train_x_path)
    y_train = np.load(train_y_path)
    
    # Reconstruct scaler from saved parameters
    scaler_means = np.load(os.path.join(data_dir, "scaler_means.npy"))
    scaler_stds = np.load(os.path.join(data_dir, "scaler_stds.npy"))
    scaler = ManualStandardScaler()
    scaler.means_ = scaler_means
    scaler.stds_ = scaler_stds
    
    # Load feature labels
    with open(feature_names_path, "r") as f:
        feature_names = f.read().splitlines()
        
    n_samples, n_features = X_train.shape
    print("=" * 70)
    print(" MULTIPLE LINEAR REGRESSION TRAINING EXECUTION ")
    print("=" * 70)
    print(f"Loaded training features matrix (X_train): Shape {X_train.shape}")
    print(f"Loaded training target vector (y_train): Shape {y_train.shape}\n")
    
    # Initialize Model weights and bias parameters
    # Standard zero initialization
    weights = np.zeros(n_features)
    bias = 0.0
    
    model = MultipleLinearRegression(weights=weights, bias=bias)
    
    # Hyperparameters
    learning_rate = 0.05
    num_iters = 1000
    cost_history = []
    
    print(f"Hyperparameters: Learning Rate = {learning_rate} | Iterations = {num_iters}\n")
    print("Starting Batch Gradient Descent updates:")
    
    # Step-wise manual execution loop to print training details
    for i in range(num_iters):
        # Assign current weights and bias
        model.w = weights
        model.b = bias
        
        # Calculate cost and gradients
        cost = model.compute_cost(X_train, y_train)
        cost_history.append(cost)
        
        dj_dw, dj_db = model.compute_gradient(X_train, y_train)
        
        # Log training progress at intervals
        if i % 100 == 0 or i == num_iters - 1:
            print(f"\n--- Iteration {i:5d} ---")
            print(f"  Current Cost J(w,b): {cost:.6f}")
            print("  Current Weights (Coefficients):")
            for idx, fname in enumerate(feature_names):
                print(f"    * {fname:<30} : {weights[idx]:.4f}")
            print(f"  Current Bias (Intercept): {bias:.4f}")
            
        # Update weights and bias parameters
        weights = weights - learning_rate * dj_dw
        bias = bias - learning_rate * dj_db

    # Final parameter assignment
    model.w = weights
    model.b = bias
    final_cost = model.compute_cost(X_train, y_train)
    
    print("\n" + "=" * 50)
    print(" TRAINING COMPLETE ")
    print("=" * 50)
    print(f"Final Cost: {final_cost:.6f}")
    print("Final Optimized Weights (Coefficients):")
    for idx, fname in enumerate(feature_names):
         print(f"  * {fname:<32} : {model.w[idx]:+.4f}")
    print(f"Final Optimized Bias (Intercept): {model.b:+.4f}\n")
    
    # Save optimized parameters and scaler parameters together via persistence
    save_model(model, scaler, results_dir)
    np.save(os.path.join(results_dir, "cost_history.npy"), np.array(cost_history))
    print("")
    
    # Generate Cost vs Iteration convergence plot
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, num_iters + 1), cost_history, color="#3b82f6", linewidth=2, label=r"Cost $J(\mathbf{w},b)$")
    plt.scatter([1], [cost_history[0]], color="#ef4444", s=50, zorder=5, label=f"Start Cost: {cost_history[0]:.2f}")
    plt.scatter([num_iters], [final_cost], color="#10b981", s=50, zorder=5, label=f"End Cost: {final_cost:.2f}")
    
    plt.title("Training Curve: Cost vs Iteration Step", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Iteration Step", fontsize=11, fontweight="semibold")
    plt.ylabel(r"MSE Cost $J(\mathbf{w},b)$", fontsize=11, fontweight="semibold")
    plt.legend(frameon=True, facecolor="white", edgecolor="none")
    plt.tight_layout()
    
    plot_save_path = os.path.join(results_dir, "cost_vs_iteration.png")
    plt.savefig(plot_save_path, dpi=300)
    plt.close()
    print(f"Saved Cost vs Iteration plot to: {plot_save_path}")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    main()
