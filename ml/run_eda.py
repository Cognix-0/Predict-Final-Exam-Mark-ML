import os
import sys

# Ensure project root is in path so we can import from ml
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

from ml.generate_synthetic_data import main as run_generator
from ml.data_loader import StudentDataLoader
from ml.eda_visualizer import EDAVisualizer

def main():
    # 1. Paths
    data_path = os.path.join(project_root, "data", "student_performance_prediction.csv")
    results_dir = os.path.join(project_root, "results")
    os.makedirs(results_dir, exist_ok=True)

    # 2. Check and generate synthetic dataset if not present
    run_generator()

    # 3. Load Data & Display Diagnostics
    print("\n--- LOADING DATA ---")
    loader = StudentDataLoader(data_path)
    df = loader.load_data()
    loader.print_diagnostics_report()

    # 4. Generate Visualizations
    print("--- GENERATING VISUALIZATIONS ---")
    visualizer = EDAVisualizer(df)
    visualizer.generate_all_plots(results_dir)
    print("\nAll visualizations successfully generated and saved to results/ directory.")
    
    # 5. Explanations of Visualizations
    print("\n" + "="*80)
    print(" EXPLORATORY DATA ANALYSIS (EDA) VISUALIZATION EXPLANATIONS ")
    print("="*80)
    print(
        "1. NUMERICAL DISTRIBUTIONS (numerical_distributions.png)\n"
        "   - Shows histograms and density estimates (KDE) for continuous variables:\n"
        "     - Study Hours per Week, Attendance Rate, Past Exam Scores.\n"
        "   - Dotted red and violet lines mark the sample Mean and Median respectively.\n"
        "   - Useful for detecting skewness, anomalies, and the overall spread of numeric features.\n"
    )
    print(
        "2. CORRELATION HEATMAP (correlation_heatmap.png)\n"
        "   - Illustrates Pearson correlation coefficients between numerical inputs and the target variable.\n"
        "   - Since the matrix is symmetric, the upper half is masked for clean reading.\n"
        "   - Stronger red indicates positive correlation, whereas blue indicates negative correlation.\n"
        "   - Highlights which variables (e.g. Study Hours, Past Exam Scores) share strong linear dependencies\n"
        "     with Final Exam Score, validating their inclusion in the Multiple Linear Regression model.\n"
    )
    print(
        "3. TARGET DISTRIBUTION ANALYSIS (target_distribution.png)\n"
        "   - Integrates a Box Plot (top) and Probability Density Plot (bottom) for the target Final_Exam_Score.\n"
        "   - The boxplot maps the median, first (Q1) and third (Q3) quartiles, and identifies potential outliers.\n"
        "   - The probability density plot shows the overall distribution shape.\n"
        "   - Helps confirm that the target variable has a relatively normal distribution shape (vital for OLS regression\n"
        "     hypothesis testing, residual variance assumptions, and model performance stability).\n"
    )
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
