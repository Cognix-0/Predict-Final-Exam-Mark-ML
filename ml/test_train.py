import unittest
import numpy as np
import os
import sys

# Adjust sys.path to run tests from project directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.train import preprocess_and_save_data
from ml.linear_regression import MultipleLinearRegression

class TestTrainScriptLogic(unittest.TestCase):
    
    def setUp(self):
        self.data_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
            "data"
        )
        self.results_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
            "results"
        )

    def test_preprocess_and_save_data(self):
        # Trigger preprocessing creation
        preprocess_and_save_data()
        
        # Verify files exist in data/ folder
        train_x_file = os.path.join(self.data_dir, "X_train_scaled.npy")
        train_y_file = os.path.join(self.data_dir, "y_train.npy")
        test_x_file = os.path.join(self.data_dir, "X_test_scaled.npy")
        test_y_file = os.path.join(self.data_dir, "y_test.npy")
        feature_names_file = os.path.join(self.data_dir, "feature_names.txt")
        
        self.assertTrue(os.path.exists(train_x_file))
        self.assertTrue(os.path.exists(train_y_file))
        self.assertTrue(os.path.exists(test_x_file))
        self.assertTrue(os.path.exists(test_y_file))
        self.assertTrue(os.path.exists(feature_names_file))
        
        # Load and verify dimensions match
        X_train = np.load(train_x_file)
        y_train = np.load(train_y_file)
        self.assertEqual(len(X_train), len(y_train))
        self.assertEqual(X_train.shape[1], 9)  # 9 features post-one-hot
        
    def test_saved_parameters(self):
        # Verify weights.npy and bias.npy exist and hold floats
        weights_file = os.path.join(self.results_dir, "weights.npy")
        bias_file = os.path.join(self.results_dir, "bias.npy")
        cost_plot_file = os.path.join(self.results_dir, "cost_vs_iteration.png")
        
        self.assertTrue(os.path.exists(weights_file))
        self.assertTrue(os.path.exists(bias_file))
        self.assertTrue(os.path.exists(cost_plot_file))
        
        # Load parameters
        weights = np.load(weights_file)
        bias = np.load(bias_file)
        
        self.assertEqual(weights.shape, (9,))
        self.assertEqual(bias.shape, (1,))
        self.assertIsInstance(float(bias[0]), float)

if __name__ == "__main__":
    unittest.main()
