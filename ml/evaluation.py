import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure project root is in path so we can import from ml
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

from ml.linear_regression import MultipleLinearRegression

def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    r"""Computes the Mean Squared Error (MSE) from scratch.
    
    Mathematical explanation:
    - Measures the average squared difference between predictions and targets:
      $$MSE = \frac{1}{m} \sum_{i=1}^m (\hat{y}_i - y_i)^2$$
    - In vectorized terms:
      $$MSE = \frac{1}{m} \|\mathbf{\hat{y}} - \mathbf{y}\|_2^2$$
    """
    errors = np.array(y_pred) - np.array(y_true)
    return float(np.sum(errors ** 2) / len(y_true))

def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    r"""Computes the Root Mean Squared Error (RMSE) from scratch.
    
    Mathematical explanation:
    - Represents the standard deviation of residuals (prediction errors):
      $$RMSE = \sqrt{MSE} = \sqrt{\frac{1}{m} \sum_{i=1}^m (\hat{y}_i - y_i)^2}$$
    - Measured in the same units as the target variable (Final_Exam_Score).
    """
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    r"""Computes the Mean Absolute Error (MAE) from scratch.
    
    Mathematical explanation:
    - Computes the average magnitude of absolute errors:
      $$MAE = \frac{1}{m} \sum_{i=1}^m |\hat{y}_i - y_i|$$
    - Unlike MSE/RMSE, MAE is not quadratically sensitive to outliers.
    """
    errors = np.abs(np.array(y_pred) - np.array(y_true))
    return float(np.sum(errors) / len(y_true))

def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    r"""Computes the Coefficient of Determination (R2 Score) from scratch.
    
    Mathematical explanation:
    - Measures the proportion of target variance explained by model features:
      $$R^2 = 1 - \frac{SS_{res}}{SS_{tot}}$$
    - Where $SS_{res}$ is the residual sum of squares:
      $$SS_{res} = \sum_{i=1}^m (\hat{y}_i - y_i)^2$$
    - Where $SS_{tot}$ is the total sum of squares (variance of the baseline mean prediction):
      $$SS_{tot} = \sum_{i=1}^m (y_i - \bar{y})^2 \quad \text{where} \quad \bar{y} = \frac{1}{m} \sum_{j=1}^m y_j$$
    - An $R^2$ of 1.0 means perfect predictions, whereas an $R^2$ of 0.0 means predictions are equal to the mean.
    """
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    
    mean_y = np.mean(y_true_arr)
    ss_res = np.sum((y_pred_arr - y_true_arr) ** 2)
    ss_tot = np.sum((y_true_arr - mean_y) ** 2)
    
    # Handle zero division edge case (variance is zero)
    if ss_tot < 1e-12:
        return 0.0
    return float(1.0 - (ss_res / ss_tot))


class ModelEvaluator:
    """Handles generating predictions, computing metrics, and writing validation plots."""
    
    def __init__(self, weights_path: str, bias_path: str):
        self.w = np.load(weights_path)
        self.b = float(np.load(bias_path)[0])
        self.model = MultipleLinearRegression(weights=self.w, bias=self.b)
        
        # Plotting parameters for premium design aesthetics
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]
        plt.rcParams["figure.dpi"] = 150
        plt.rcParams["grid.alpha"] = 0.3
        
        self.blue_color = "#3b82f6"
        self.violet_color = "#8b5cf6"
        self.neutral_dark = "#1f2937"

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def print_prediction_table(self, y_true: np.ndarray, y_pred: np.ndarray, num_samples: int = 15):
        """Outputs a clean console table showing actual vs predicted test scores."""
        print("-" * 65)
        print(f" {'INDEX':<6} | {'ACTUAL SCORE':<15} | {'PREDICTED SCORE':<17} | {'ABS ERROR':<12}")
        print("-" * 65)
        
        for idx in range(min(num_samples, len(y_true))):
            act = y_true[idx]
            pred = y_pred[idx]
            err = abs(pred - act)
            print(f" {idx:<6d} | {act:<15.2f} | {pred:<17.2f} | {err:<12.2f}")
        print("-" * 65 + "\n")

    def plot_actual_vs_predicted(self, y_true: np.ndarray, y_pred: np.ndarray, output_path: str):
        """Generates a scatter plot comparing ground truth test scores with predictions."""
        plt.figure(figsize=(8, 8))
        
        # Scatter actual vs predicted
        plt.scatter(
            y_true, 
            y_pred, 
            color=self.blue_color, 
            alpha=0.6, 
            edgecolors="white", 
            linewidth=0.5, 
            s=45,
            label="Student Predictions"
        )
        
        # Reference diagonal line y = x (representing perfect prediction)
        min_val = min(y_true.min(), y_pred.min()) - 2
        max_val = max(y_true.max(), y_pred.max()) + 2
        plt.plot(
            [min_val, max_val], 
            [min_val, max_val], 
            color="#ef4444", 
            linestyle="--", 
            linewidth=1.8, 
            label="Ideal Prediction ($y = x$)"
        )
        
        plt.xlim(min_val, max_val)
        plt.ylim(min_val, max_val)
        
        plt.title("Actual vs. Predicted Final Exam Scores", fontsize=13, fontweight="bold", pad=15)
        plt.xlabel("Actual Score", fontsize=11, fontweight="semibold")
        plt.ylabel("Predicted Score", fontsize=11, fontweight="semibold")
        plt.legend(frameon=True, facecolor="white", edgecolor="none")
        plt.tight_layout()
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"Saved Actual vs Predicted plot to: {output_path}")

    def plot_residuals(self, y_true: np.ndarray, y_pred: np.ndarray, output_path: str):
        """Generates a residual plot to check for homoscedasticity and random noise."""
        residuals = np.array(y_true) - np.array(y_pred)
        
        plt.figure(figsize=(10, 6))
        
        # Residuals scatter
        plt.scatter(
            y_pred, 
            residuals, 
            color=self.violet_color, 
            alpha=0.6, 
            edgecolors="white", 
            linewidth=0.5, 
            s=45
        )
        
        # Horizontal reference line at residual = 0 (representing zero error)
        plt.axhline(0, color="#ef4444", linestyle="--", linewidth=1.5)
        
        plt.title("Residual Plot (Errors vs. Predicted Values)", fontsize=13, fontweight="bold", pad=15)
        plt.xlabel("Predicted Final Exam Score", fontsize=11, fontweight="semibold")
        plt.ylabel("Residual Error ($y_{actual} - y_{predicted}$)", fontsize=11, fontweight="semibold")
        plt.tight_layout()
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"Saved Residuals plot to: {output_path}")

def main():
    # Set Paths
    data_dir = os.path.join(project_root, "data")
    results_dir = os.path.join(project_root, "results")
    
    test_x_path = os.path.join(data_dir, "X_test_scaled.npy")
    test_y_path = os.path.join(data_dir, "y_test.npy")
    weights_path = os.path.join(results_dir, "weights.npy")
    bias_path = os.path.join(results_dir, "bias.npy")
    
    # Assert trained assets are present
    if not (os.path.exists(test_x_path) and os.path.exists(weights_path)):
        print("Trained model files or test splits are missing. Please run train.py first.")
        return

    # Initialize Evaluator
    evaluator = ModelEvaluator(weights_path, bias_path)
    
    # Load test sets
    X_test = np.load(test_x_path)
    y_test = np.load(test_y_path)
    
    # Predict
    y_pred = evaluator.predict(X_test)
    
    # Compute metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\n" + "=" * 70)
    print(" MODEL PERFORMANCE EVALUATION (TEST SET) ")
    print("=" * 70)
    print(f"Mean Squared Error (MSE)       : {mse:.4f}")
    print(f"Root Mean Squared Error (RMSE)  : {rmse:.4f}")
    print(f"Mean Absolute Error (MAE)       : {mae:.4f}")
    print(f"Coefficient of Determination (R²): {r2:.4f}")
    print("=" * 70 + "\n")
    
    # Output Prediction Table
    print("Prediction Table Sample (First 15 Test Observations):")
    evaluator.print_prediction_table(y_test, y_pred, num_samples=15)
    
    # Generate Visual plots
    scatter_save_path = os.path.join(results_dir, "actual_vs_predicted.png")
    residual_save_path = os.path.join(results_dir, "residuals_plot.png")
    
    evaluator.plot_actual_vs_predicted(y_test, y_pred, scatter_save_path)
    evaluator.plot_residuals(y_test, y_pred, residual_save_path)
    print("\nEvaluation successfully completed.\n")

if __name__ == "__main__":
    main()
