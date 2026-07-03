import unittest
import numpy as np
import os
import sys
import shutil

# Adjust sys.path to run tests from project directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.linear_regression import MultipleLinearRegression
from ml.preprocessing import ManualStandardScaler
from ml.persistence import save_model, load_model

class TestModelPersistence(unittest.TestCase):
    
    def setUp(self):
        # Create a temporary output directory for test outputs
        self.test_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "scratch",
            "test_model_persistence_dir"
        )
        os.makedirs(self.test_dir, exist_ok=True)
        
        # Instantiate sample model and scaler
        self.model = MultipleLinearRegression(weights=[0.5, -1.2, 3.4], bias=10.0)
        self.scaler = ManualStandardScaler()
        self.scaler.means_ = np.array([10.0, 20.0, 30.0])
        self.scaler.stds_ = np.array([1.5, 2.5, 3.5])

    def tearDown(self):
        # Clean up temporary test files
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_save_and_load_flow(self):
        # Save model
        save_model(self.model, self.scaler, self.test_dir)
        
        # Verify files are written
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "weights.npy")))
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "bias.npy")))
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "scaler_means.npy")))
        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "scaler_stds.npy")))
        
        # Load model back
        loaded_model, loaded_scaler = load_model(self.test_dir)
        
        # Check model values
        np.testing.assert_array_equal(loaded_model.w, self.model.w)
        self.assertEqual(loaded_model.b, self.model.b)
        
        # Check scaler values
        np.testing.assert_array_equal(loaded_scaler.means_, self.scaler.means_)
        np.testing.assert_array_equal(loaded_scaler.stds_, self.scaler.stds_)

    def test_uninitialized_model_save(self):
        bad_model = MultipleLinearRegression() # w is None
        with self.assertRaises(ValueError):
            save_model(bad_model, self.scaler, self.test_dir)

    def test_uninitialized_scaler_save(self):
        bad_scaler = ManualStandardScaler() # means_ is None
        with self.assertRaises(ValueError):
            save_model(self.model, bad_scaler, self.test_dir)

    def test_missing_files_load(self):
        empty_dir = os.path.join(self.test_dir, "empty")
        os.makedirs(empty_dir, exist_ok=True)
        
        with self.assertRaises(FileNotFoundError):
            load_model(empty_dir)

if __name__ == "__main__":
    unittest.main()
