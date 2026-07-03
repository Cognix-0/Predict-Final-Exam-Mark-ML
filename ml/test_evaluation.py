import unittest
import numpy as np
import sys
import os

# Adjust sys.path to run tests from project directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.evaluation import (
    mean_squared_error,
    root_mean_squared_error,
    mean_absolute_error,
    r2_score
)

class TestEvaluationMetrics(unittest.TestCase):
    
    def setUp(self):
        # Setup small sample values for manual testing
        # y_true = [10.0, 15.0, 20.0, 25.0]
        # y_pred = [12.0, 14.0, 22.0, 24.0]
        # errors: [2.0, -1.0, 2.0, -1.0]
        self.y_true = np.array([10.0, 15.0, 20.0, 25.0])
        self.y_pred = np.array([12.0, 14.0, 22.0, 24.0])
        
    def test_mean_squared_error(self):
        # Errors squared: [4.0, 1.0, 4.0, 1.0]. Sum = 10.0. Mean = 10.0 / 4 = 2.5
        mse = mean_squared_error(self.y_true, self.y_pred)
        self.assertIsInstance(mse, float)
        self.assertAlmostEqual(mse, 2.5)
        
    def test_root_mean_squared_error(self):
        # RMSE = sqrt(2.5) = 1.58113883
        rmse = root_mean_squared_error(self.y_true, self.y_pred)
        self.assertIsInstance(rmse, float)
        self.assertAlmostEqual(rmse, np.sqrt(2.5))
        
    def test_mean_absolute_error(self):
        # Absolute errors: [2.0, 1.0, 2.0, 1.0]. Sum = 6.0. Mean = 6.0 / 4 = 1.5
        mae = mean_absolute_error(self.y_true, self.y_pred)
        self.assertIsInstance(mae, float)
        self.assertAlmostEqual(mae, 1.5)
        
    def test_r2_score(self):
        # mean_y = 17.5
        # SS_res = sum(errors^2) = 4.0 + 1.0 + 4.0 + 1.0 = 10.0
        # SS_tot = (10 - 17.5)^2 + (15 - 17.5)^2 + (20 - 17.5)^2 + (25 - 17.5)^2
        #        = (-7.5)^2 + (-2.5)^2 + (2.5)^2 + (7.5)^2
        #        = 56.25 + 6.25 + 6.25 + 56.25 = 125.0
        # R2 = 1.0 - (SS_res / SS_tot) = 1.0 - (10.0 / 125.0) = 1.0 - 0.08 = 0.92
        r2 = r2_score(self.y_true, self.y_pred)
        self.assertIsInstance(r2, float)
        self.assertAlmostEqual(r2, 0.92)
        
        # Test zero baseline variance edge case (should evaluate to 0.0)
        y_const = np.array([10.0, 10.0, 10.0])
        y_pred_const = np.array([11.0, 10.0, 9.0])
        r2_const = r2_score(y_const, y_pred_const)
        self.assertEqual(r2_const, 0.0)

if __name__ == "__main__":
    unittest.main()
