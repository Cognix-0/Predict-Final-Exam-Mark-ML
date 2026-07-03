import unittest
import numpy as np
import pandas as pd
import sys
import os

# Adjust sys.path to run tests from project directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.preprocessing import (
    train_test_split_scratch,
    ManualImputer,
    ManualOneHotEncoder,
    ManualStandardScaler
)

class TestPreprocessingPipeline(unittest.TestCase):
    
    def setUp(self):
        # Sample structured dataset for testing imputation and encoding
        self.raw_data = pd.DataFrame({
            "Id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "Score": [10.0, np.nan, 20.0, 15.0, np.nan, 30.0, 25.0, 20.0, 18.0, 22.0],
            "Class": ["A", "B", "A", np.nan, "C", "B", "A", "C", "B", "B"],
            "Binary": ["Yes", "No", "Yes", "Yes", "No", np.nan, "Yes", "No", "No", "Yes"]
        })

    def test_train_test_split_scratch(self):
        X = np.random.randn(100, 5)
        y = np.random.randn(100)
        
        # Test split sizes
        X_train, X_test, y_train, y_test = train_test_split_scratch(X, y, test_size=0.2, random_state=42)
        self.assertEqual(len(X_train), 80)
        self.assertEqual(len(X_test), 20)
        self.assertEqual(len(y_train), 80)
        self.assertEqual(len(y_test), 20)
        self.assertEqual(X_train.shape[1], 5)
        self.assertEqual(X_test.shape[1], 5)
        
        # Test split integrity (X and y indices align)
        # Using a deterministic X range to track indices
        X_seq = np.arange(10).reshape(-1, 1)
        y_seq = np.arange(10)
        X_tr, X_te, y_tr, y_te = train_test_split_scratch(X_seq, y_seq, test_size=0.3, random_state=12)
        for i in range(len(X_tr)):
            self.assertEqual(X_tr[i, 0], y_tr[i])
        for i in range(len(X_te)):
            self.assertEqual(X_te[i, 0], y_te[i])
            
        # Test reproducibility with random_state
        X_tr2, X_te2, y_tr2, y_te2 = train_test_split_scratch(X_seq, y_seq, test_size=0.3, random_state=12)
        np.testing.assert_array_equal(X_tr, X_tr2)
        np.testing.assert_array_equal(X_te, X_te2)

    def test_manual_imputer(self):
        imputer = ManualImputer()
        
        # Fit on raw testing data
        imputer.fit(self.raw_data)
        
        # Verify fitted stats
        # Numerical: mean of Score is (10+20+15+30+25+20+18+22)/8 = 160/8 = 20.0
        self.assertAlmostEqual(imputer.impute_values_["Score"], 20.0)
        
        # Categorical: Class has 3 'A's, 4 'B's, 2 'C's. Mode is 'B'
        self.assertEqual(imputer.impute_values_["Class"], "B")
        
        # Apply transformation
        imputed_df = imputer.transform(self.raw_data)
        
        # Check that no NaNs remain
        self.assertEqual(imputed_df.isnull().sum().sum(), 0)
        self.assertAlmostEqual(imputed_df.loc[1, "Score"], 20.0)  # index 1 was NaN Score
        self.assertEqual(imputed_df.loc[3, "Class"], "B")       # index 3 was NaN Class
        self.assertEqual(imputed_df.loc[5, "Binary"], "Yes")    # index 5 was NaN Binary (Mode is Yes)

    def test_manual_one_hot_encoder(self):
        # Ensure we have no NaNs for encoding
        df_clean = pd.DataFrame({
            "Numeric": [1.0, 2.0, 3.0],
            "Type": ["A", "B", "C"],
            "Binary": ["No", "Yes", "No"]
        })
        
        encoder = ManualOneHotEncoder(drop_first=True)
        encoder.fit(df_clean, categorical_cols=["Type", "Binary"])
        
        # Verify learned unique categories (sorted lexicographically)
        self.assertEqual(encoder.categories_["Type"], ["A", "B", "C"])
        self.assertEqual(encoder.categories_["Binary"], ["No", "Yes"])
        
        # Transform
        encoded_df = encoder.transform(df_clean)
        
        # Expected column additions: 
        # Type drops "A" -> generates "Type_B" and "Type_C"
        # Binary drops "No" -> generates "Binary_Yes"
        # Original categorical columns are dropped
        expected_cols = ["Numeric", "Type_B", "Type_C", "Binary_Yes"]
        self.assertListEqual(list(encoded_df.columns), expected_cols)
        
        # Verify specific dummy values:
        # Row 0: Type = A, Binary = No -> Type_B = 0, Type_C = 0, Binary_Yes = 0
        self.assertEqual(encoded_df.loc[0, "Type_B"], 0.0)
        self.assertEqual(encoded_df.loc[0, "Type_C"], 0.0)
        self.assertEqual(encoded_df.loc[0, "Binary_Yes"], 0.0)
        
        # Row 1: Type = B, Binary = Yes -> Type_B = 1, Type_C = 0, Binary_Yes = 1
        self.assertEqual(encoded_df.loc[1, "Type_B"], 1.0)
        self.assertEqual(encoded_df.loc[1, "Type_C"], 0.0)
        self.assertEqual(encoded_df.loc[1, "Binary_Yes"], 1.0)
        
        # Test unseen categorical value in test set (should evaluate to all zeros)
        test_df = pd.DataFrame({
            "Numeric": [5.0],
            "Type": ["Z"],
            "Binary": ["No"]
        })
        encoded_test = encoder.transform(test_df)
        self.assertEqual(encoded_test.loc[0, "Type_B"], 0.0)
        self.assertEqual(encoded_test.loc[0, "Type_C"], 0.0)

    def test_manual_standard_scaler(self):
        scaler = ManualStandardScaler()
        
        X_train = np.array([
            [1.0, 10.0],
            [2.0, 20.0],
            [3.0, 30.0],
            [4.0, 40.0],
            [5.0, 50.0]
        ])
        
        scaler.fit(X_train)
        
        # Verify means
        # Column 0 mean: 3.0
        # Column 1 mean: 30.0
        np.testing.assert_array_almost_equal(scaler.means_, np.array([3.0, 30.0]))
        
        # Verify standard deviation
        # Column 0 std: sqrt(((1-3)^2 + (2-3)^2 + ...)/5) = sqrt((4 + 1 + 0 + 1 + 4)/5) = sqrt(2) = 1.41421356
        # Column 1 std: sqrt(((10-30)^2 + ...)/5) = sqrt((400 + 100 + 0 + 100 + 400)/5) = sqrt(200) = 14.1421356
        np.testing.assert_array_almost_equal(scaler.stds_, np.array([np.sqrt(2), np.sqrt(200)]))
        
        # Verify transformed shape has mean=0 and std=1
        X_scaled = scaler.transform(X_train)
        
        np.testing.assert_array_almost_equal(np.mean(X_scaled, axis=0), np.zeros(2))
        np.testing.assert_array_almost_equal(np.std(X_scaled, axis=0), np.ones(2))
        
        # Verify zero-variance feature column handling
        X_const = np.array([
            [5.0, 1.0],
            [5.0, 2.0],
            [5.0, 3.0]
        ])
        scaler_const = ManualStandardScaler()
        scaler_const.fit(X_const)
        # Check that constant column (col 0) std is coerced to 1.0 (not < 1e-12)
        self.assertAlmostEqual(scaler_const.stds_[0], 1.0)
        X_const_scaled = scaler_const.transform(X_const)
        # Check that col 0 has scaled values of 0.0 (and not NaN division by zero errors)
        np.testing.assert_array_almost_equal(X_const_scaled[:, 0], np.zeros(3))

if __name__ == "__main__":
    unittest.main()
