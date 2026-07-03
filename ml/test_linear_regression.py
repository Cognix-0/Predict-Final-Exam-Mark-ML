import unittest
import numpy as np
import sys
import os

# Adjust sys.path to run tests from project directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.linear_regression import MultipleLinearRegression

class TestMultipleLinearRegression(unittest.TestCase):
    
    def test_initialization(self):
        # Test model parameters are stored correctly
        weights = [1.5, -2.0, 0.5]
        bias = 4.2
        model = MultipleLinearRegression(weights=weights, bias=bias)
        
        np.testing.assert_array_equal(model.w, np.array([1.5, -2.0, 0.5]))
        self.assertEqual(model.b, 4.2)
        
    def test_single_sample_prediction(self):
        # Weights: w1 = 2.0, w2 = -1.5, w3 = 3.0. Bias: b = 5.0
        # Formula: y_hat = x1*w1 + x2*w2 + x3*w3 + b
        model = MultipleLinearRegression(weights=[2.0, -1.5, 3.0], bias=5.0)
        
        # Test 1D array representing a single sample: X = [1.0, 2.0, 0.0]
        # Expected prediction: 1.0*2.0 + 2.0*(-1.5) + 0.0*3.0 + 5.0 = 2.0 - 3.0 + 0 + 5.0 = 4.0
        X_single = np.array([1.0, 2.0, 0.0])
        prediction = model.predict(X_single)
        
        self.assertIsInstance(prediction, float)
        self.assertAlmostEqual(prediction, 4.0)
        
    def test_batch_prediction(self):
        model = MultipleLinearRegression(weights=[0.5, 10.0], bias=-2.5)
        
        # 2D array of shape (3, 2)
        X_batch = np.array([
            [10.0, 1.0],  # 10*0.5 + 1*10.0 - 2.5 = 5.0 + 10.0 - 2.5 = 12.5
            [20.0, 0.0],  # 20*0.5 + 0*10.0 - 2.5 = 10.0 + 0.0 - 2.5 = 7.5
            [0.0, 3.0]    # 0*0.5 + 3*10.0 - 2.5 = 0.0 + 30.0 - 2.5 = 27.5
        ])
        
        predictions = model.predict(X_batch)
        
        self.assertEqual(predictions.shape, (3,))
        np.testing.assert_array_almost_equal(predictions, np.array([12.5, 7.5, 27.5]))
        
    def test_dimension_mismatch(self):
        # Weights have length 3 (3 features)
        model = MultipleLinearRegression(weights=[1.0, 2.0, 3.0], bias=0.0)
        
        # Input has 2 features
        X_bad_batch = np.array([
            [1.0, 2.0],
            [3.0, 4.0]
        ])
        X_bad_single = np.array([1.0, 2.0])
        
        with self.assertRaises(ValueError):
            model.predict(X_bad_batch)
            
        with self.assertRaises(ValueError):
            model.predict(X_bad_single)
            
    def test_uninitialized_model(self):
        model = MultipleLinearRegression()
        X = np.array([[1.0, 2.0]])
        
        with self.assertRaises(ValueError):
            model.predict(X)

    def test_compute_cost(self):
        # Weights: [1.0, -1.0], Bias: 0.0
        model = MultipleLinearRegression(weights=[1.0, -1.0], bias=0.0)
        
        # Batch: 2 samples, 2 features
        X_batch = np.array([
            [1.0, 2.0],  # Pred: 1*1 + 2*(-1) = -1.0. Target: 0.0. SqError: (-1.0 - 0.0)^2 = 1.0
            [3.0, 1.0]   # Pred: 3*1 + 1*(-1) = 2.0. Target: 5.0. SqError: (2.0 - 5.0)^2 = 9.0
        ])
        y_batch = np.array([0.0, 5.0])
        # Total SqError = 1.0 + 9.0 = 10.0
        # Cost J = 10.0 / (2 * m) = 10.0 / (2 * 2) = 2.5
        
        cost_batch = model.compute_cost(X_batch, y_batch)
        self.assertIsInstance(cost_batch, float)
        self.assertAlmostEqual(cost_batch, 2.5)
        
        # Single sample: X = [1.0, 2.0], target y = 0.0
        # Pred: -1.0. SqError: (-1.0 - 0.0)^2 = 1.0
        # Cost J = 1.0 / (2 * 1) = 0.5
        X_single = np.array([1.0, 2.0])
        y_single = 0.0
        
        cost_single = model.compute_cost(X_single, y_single)
        self.assertIsInstance(cost_single, float)
        self.assertAlmostEqual(cost_single, 0.5)
        
        # Shape mismatch validation: targets length 3, batch size 2
        y_bad = np.array([0.0, 5.0, 10.0])
        with self.assertRaises(ValueError):
            model.compute_cost(X_batch, y_bad)

    def test_compute_gradient(self):
        # Weights: [1.0, -1.0], Bias: 0.0
        model = MultipleLinearRegression(weights=[1.0, -1.0], bias=0.0)
        
        # Batch: 2 samples, 2 features
        X_batch = np.array([
            [1.0, 2.0],  # Pred: -1.0. Target: 0.0. Error: -1.0
            [3.0, 1.0]   # Pred:  2.0. Target: 5.0. Error: -3.0
        ])
        y_batch = np.array([0.0, 5.0])
        
        # Hand-calculated gradients:
        # dj_dw[0] = ((-1.0 * 1.0) + (-3.0 * 3.0)) / 2 = -10.0 / 2 = -5.0
        # dj_dw[1] = ((-1.0 * 2.0) + (-3.0 * 1.0)) / 2 = -5.0 / 2 = -2.5
        # dj_db = (-1.0 + -3.0) / 2 = -2.0
        
        dj_dw, dj_db = model.compute_gradient(X_batch, y_batch)
        
        self.assertIsInstance(dj_dw, np.ndarray)
        self.assertEqual(dj_dw.shape, (2,))
        np.testing.assert_array_almost_equal(dj_dw, np.array([-5.0, -2.5]))
        
        self.assertIsInstance(dj_db, float)
        self.assertAlmostEqual(dj_db, -2.0)
        
        # Single sample: X = [1.0, 2.0], target y = 0.0
        # Pred: -1.0. Target: 0.0. Error: -1.0. m = 1
        # dj_dw = -1.0 * [1.0, 2.0] = [-1.0, -2.0]
        # dj_db = -1.0
        X_single = np.array([1.0, 2.0])
        y_single = 0.0
        
        dj_dw_s, dj_db_s = model.compute_gradient(X_single, y_single)
        np.testing.assert_array_almost_equal(dj_dw_s, np.array([-1.0, -2.0]))
        self.assertAlmostEqual(dj_db_s, -1.0)

    def test_gradient_descent(self):
        # Generate a small linear dataset: y = 2 * x1 - 3 * x2 + 10
        np.random.seed(42)
        X = np.random.randn(100, 2)
        true_w = np.array([2.0, -3.0])
        true_b = 10.0
        y = np.dot(X, true_w) + true_b + np.random.normal(0, 0.05, size=100) # minor noise
        
        model = MultipleLinearRegression()
        w, b, cost_history = model.gradient_descent(X, y, learning_rate=0.1, num_iters=500, verbose=False)
        
        # Verify returned parameters have correct types/shapes
        self.assertIsInstance(w, np.ndarray)
        self.assertEqual(w.shape, (2,))
        self.assertIsInstance(b, float)
        self.assertEqual(len(cost_history), 500)
        
        # Verify convergence: Cost should decrease over time
        self.assertTrue(cost_history[-1] < cost_history[0])
        self.assertTrue(cost_history[-1] < 0.1) # should fit very well
        
        # Verify model coefficients are close to true coefficients
        np.testing.assert_array_almost_equal(model.w, true_w, decimal=1)
        self.assertAlmostEqual(model.b, true_b, places=1)

if __name__ == "__main__":
    unittest.main()



