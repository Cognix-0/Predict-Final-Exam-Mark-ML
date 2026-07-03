import os
import pandas as pd
import numpy as np

class StudentDataLoader:
    """Handles dataset loading, initial structural analysis, and statistical summary."""
    
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.df = None

    def load_data(self) -> pd.DataFrame:
        """Loads the dataset from the CSV file.
        
        Returns:
            pd.DataFrame: The loaded dataset.
        """
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(
                f"Dataset not found at '{self.file_path}'. "
                f"Please run the synthetic generator script first."
            )
        
        self.df = pd.read_csv(self.file_path)
        return self.df

    def get_summary_diagnostics(self) -> dict:
        """Computes and returns structural metadata of the dataset."""
        if self.df is None:
            raise ValueError("Data has not been loaded. Call load_data() first.")
        
        numerical_cols, categorical_cols = self.get_features_by_type()
        
        diagnostics = {
            "shape": self.df.shape,
            "columns": list(self.df.columns),
            "dtypes": self.df.dtypes.to_dict(),
            "missing_values": self.df.isnull().sum().to_dict(),
            "duplicate_count": int(self.df.duplicated().sum()),
            "numerical_features": numerical_cols,
            "categorical_features": categorical_cols
        }
        return diagnostics

    def get_features_by_type(self) -> tuple:
        """Identifies numerical and categorical columns.
        
        Returns:
            tuple: (list of numerical columns, list of categorical columns)
        """
        if self.df is None:
            raise ValueError("Data has not been loaded. Call load_data() first.")
        
        # Categorize every column except Student_ID (which is a unique identifier)
        data_cols = [col for col in self.df.columns if col != "Student_ID"]
        
        numerical_cols = self.df[data_cols].select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.df[data_cols].select_dtypes(exclude=[np.number]).columns.tolist()
        
        return numerical_cols, categorical_cols

    def print_diagnostics_report(self):
        """Prints a well-formatted summary of the dataset diagnostics to standard output."""
        if self.df is None:
            raise ValueError("Data has not been loaded. Call load_data() first.")
            
        diag = self.get_summary_diagnostics()
        
        print("=" * 60)
        print(" STUDENT PERFORMANCE DATASET - DIAGNOSTICS REPORT ")
        print("=" * 60)
        print(f"Dataset Shape: {diag['shape'][0]} rows, {diag['shape'][1]} columns\n")
        
        print("-" * 40)
        print(f"{'Column Name':<30} | {'Data Type':<12} | {'Missing Values':<14}")
        print("-" * 40)
        for col in diag['columns']:
            dtype_str = str(diag['dtypes'][col])
            missing_val = diag['missing_values'][col]
            print(f"{col:<30} | {dtype_str:<12} | {missing_val:<14}")
        print("-" * 40)
        print(f"Duplicate Rows Count: {diag['duplicate_count']}\n")
        
        print("-" * 40)
        print("Feature Classification (Excluding Student_ID):")
        print(f"  Numerical Features ({len(diag['numerical_features'])}): {diag['numerical_features']}")
        print(f"  Categorical Features ({len(diag['categorical_features'])}): {diag['categorical_features']}")
        print("-" * 40 + "\n")
        
        print("Summary Statistics for Numerical Fields:")
        print(self.df.describe().to_string())
        print("\n" + "-" * 40)
        
        print("Summary Statistics for Categorical Fields:")
        print(self.df.describe(exclude=[np.number]).to_string())
        print("\n" + "=" * 60)
        
        print("First 5 Rows:")
        print(self.df.head(5).to_string())
        print("=" * 60 + "\n")
