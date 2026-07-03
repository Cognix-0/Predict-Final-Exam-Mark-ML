import numpy as np

class MultipleLinearRegression:
    r"""Multiple Linear Regression model implemented from scratch using vectorized NumPy operations.
    
    Mathematical details of the prediction model:
    - Let $X$ be the input feature matrix.
      - If $X$ is a 2D batch of samples, its shape is $(N, D)$, where $N$ is the number of samples and $D$ is the number of features.
      - If $X$ is a single sample, it can be represented as a 1D vector of shape $(D,)$ or a 2D matrix of shape $(1, D)$.
    - Let $w$ be the weights vector of shape $(D,)$, where each element $w_j$ represents the coefficient for feature $j$.
    - Let $b$ be the bias term (intercept), which is a scalar.
    
    The regression equation for a single prediction $\hat{y}_i$ is:
      $$\hat{y}_i = \sum_{j=1}^D x_{i,j} w_j + b$$
    
    Using vectorized linear algebra, we can compute predictions for all $N$ samples simultaneously:
      $$\mathbf{\hat{y}} = X \mathbf{w} + b$$
      
      Where:
      - $X \mathbf{w}$ is the matrix-vector dot product resulting in a 1D array of shape $(N,)$.
      - Adding the scalar $b$ utilizes NumPy broadcasting, adding $b$ to every element of the resulting vector.
    """
    
    def __init__(self, weights: np.ndarray = None, bias: float = 0.0):
        """Initializes the Multiple Linear Regression model.
        
        Args:
            weights (np.ndarray, optional): Array of coefficients of shape (D,). Defaults to None.
            bias (float, optional): Intercept term. Defaults to 0.0.
        """
        self.w = np.array(weights, dtype=float) if weights is not None else None
        self.b = float(bias)

    def predict(self, X: np.ndarray) -> np.ndarray:
        r"""Predicts the target values for the given features matrix X.
        
        Mathematical derivation of vectorized operations:
        - X_arr is coerced to a float NumPy array.
        - If X_arr is 1D (representing a single sample of shape (D,)), we treat it as shape (1, D) for consistency,
          yielding a single prediction scalar.
        - Check that the number of features in X matches the dimension of the weights vector w:
          $$\text{columns}(X) == \text{length}(w)$$
        - Vectorized dot product calculation:
          $$\mathbf{\hat{y}} = X \cdot \mathbf{w} + b$$
          This translates in Python using the `@` operator: `X_arr @ self.w + self.b` or `np.dot(X_arr, self.w) + self.b`.
          
        Args:
            X (np.ndarray): Input feature matrix of shape (N, D) or single sample vector of shape (D,).
            
        Returns:
            np.ndarray: Predicted values of shape (N,) or a single prediction scalar if input was 1D.
        """
        if self.w is None:
            raise ValueError(
                "Model weights are not initialized. Initialize them in the constructor "
                "or fit the model first."
            )
            
        X_arr = np.array(X, dtype=float)
        original_ndim = X_arr.ndim
        
        # If input is a single sample 1D array of shape (D,), expand to 2D (1, D)
        if original_ndim == 1:
            X_arr = X_arr.reshape(1, -1)
            
        # Verify feature dimensions match weight dimensions
        n_samples, n_features = X_arr.shape
        n_weights = len(self.w)
        
        if n_features != n_weights:
            raise ValueError(
                f"Feature dimension mismatch. Model weights expect {n_weights} features, "
                f"but input has {n_features} features."
            )
            
        # Vectorized implementation: y_hat = X * w + b
        # Under the hood, this uses highly optimized CPU BLAS instructions for matrix multiplication
        y_hat = np.dot(X_arr, self.w) + self.b
        
        # If the input was 1D, return a scalar prediction
        if original_ndim == 1:
            return float(y_hat[0])
            
        return y_hat

    def compute_cost(self, X: np.ndarray, y: np.ndarray) -> float:
        r"""Computes the Mean Squared Error (MSE) cost function J(w,b) for linear regression.
        
        Mathematical explanation:
        - Let $m$ be the number of samples in the dataset.
        - Let $y_i$ be the actual target value for sample $i$.
        - Let $\hat{y}_i$ be the predicted value for sample $i$, computed as:
          $$\hat{y}_i = X_{i, \cdot} \cdot \mathbf{w} + b$$
        - The Mean Squared Error cost function $J(w,b)$ is formulated as:
          $$J(\mathbf{w}, b) = \frac{1}{2m} \sum_{i=1}^m (\hat{y}_i - y_i)^2$$
        - The division by 2 is a mathematical convenience that cancels out the exponent during derivative computations:
          $$\frac{\partial}{\partial \theta} \left( \frac{1}{2} e^2 \right) = e \frac{\partial e}{\partial \theta}$$
        - In vectorized terms:
          $$J(\mathbf{w}, b) = \frac{1}{2m} \|\mathbf{\hat{y}} - \mathbf{y}\|_2^2$$
          where $\|\cdot\|_2^2$ is the squared L2 norm (sum of squared errors).
        - In NumPy, we compute this as:
          `errors = y_hat - y`
          `cost = np.sum(errors**2) / (2 * m)`
          or using the dot product:
          `cost = np.dot(errors, errors) / (2 * m)`
        
        Args:
            X (np.ndarray): Feature matrix of shape (m, D) or single sample vector of shape (D,).
            y (np.ndarray): True target values of shape (m,) or scalar target if single sample.
            
        Returns:
            float: The computed Mean Squared Error cost J(w, b).
        """
        # Ensure target array is matching float dimension
        y_arr = np.array(y, dtype=float)
        
        # Get predictions using the vectorized predict method
        y_hat = self.predict(X)
        
        # If predictions y_hat is a single float scalar (from 1D input X)
        if isinstance(y_hat, float):
            m = 1
            error = y_hat - float(y_arr)
            cost = (error ** 2) / 2.0
        else:
            m = len(y_arr)
            if y_hat.shape != y_arr.shape:
                raise ValueError(
                    f"Dimension mismatch between predictions shape {y_hat.shape} and "
                    f"targets shape {y_arr.shape}."
                )
            errors = y_hat - y_arr
            # Vectorized sum of squares: sum(e_i^2) / (2 * m)
            cost = np.sum(errors ** 2) / (2.0 * m)
            
        return float(cost)

    def compute_gradient(self, X: np.ndarray, y: np.ndarray) -> tuple:
        r"""Computes the gradients of the cost function J(w,b) with respect to weights w and bias b.
        
        Mathematical explanation:
        - Let $m$ be the number of samples in the dataset.
        - Let $D$ be the number of features.
        - The predicted value for sample $i$ is $\hat{y}_i$.
        - The error for sample $i$ is $e_i = \hat{y}_i - y_i$.
        
        - The partial derivative of the cost J(w,b) with respect to weight $w_j$ is:
          $$\frac{\partial J}{\partial w_j} = \frac{1}{m} \sum_{i=1}^m (\hat{y}_i - y_i) x_{i,j}$$
        
        - The partial derivative of the cost J(w,b) with respect to the bias $b$ is:
          $$\frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^m (\hat{y}_i - y_i)$$
          
        - In vectorized terms:
          - Let $\mathbf{e} = \mathbf{\hat{y}} - \mathbf{y}$ be the error vector of shape $(m,)$.
          - The gradient vector $\frac{\partial J}{\partial \mathbf{w}}$ of shape $(D,)$ is:
            $$\frac{\partial J}{\partial \mathbf{w}} = \frac{1}{m} X^T \mathbf{e}$$
            where $X^T$ is the transpose of the feature matrix $X$ (shape $(D, m)$).
            Multiplying $X^T$ by $\mathbf{e}$ sums the errors weighted by feature values across all $m$ samples.
          - The gradient scalar $\frac{\partial J}{\partial b}$ is:
            $$\frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^m e_i$$
            
        Args:
            X (np.ndarray): Feature matrix of shape (m, D) or single sample vector of shape (D,).
            y (np.ndarray): True target values of shape (m,) or scalar target if single sample.
            
        Returns:
            tuple: (dj_dw, dj_db)
                - dj_dw (np.ndarray): Gradient of the cost with respect to weights w, shape (D,).
                - dj_db (float): Gradient of the cost with respect to bias b.
        """
        # Ensure targets are float arrays
        y_arr = np.array(y, dtype=float)
        
        # Convert input features to float numpy arrays
        X_arr = np.array(X, dtype=float)
        original_ndim = X_arr.ndim
        
        # Reshape single-sample 1D vector of shape (D,) to 2D matrix of shape (1, D)
        if original_ndim == 1:
            X_arr = X_arr.reshape(1, -1)
            y_arr = y_arr.reshape(-1)
            
        # Get vectorized predictions
        y_hat = self.predict(X_arr)
        
        if y_hat.shape != y_arr.shape:
            raise ValueError(
                f"Dimension mismatch between predictions shape {y_hat.shape} and "
                f"targets shape {y_arr.shape}."
            )
            
        errors = y_hat - y_arr
        m = len(y_arr)
        
        # Vectorized gradient implementation: (X^T * errors) / m
        dj_dw = np.dot(X_arr.T, errors) / m
        dj_db = np.sum(errors) / m
        
        return dj_dw, float(dj_db)

    def gradient_descent(self, X: np.ndarray, y: np.ndarray, learning_rate: float = 0.01, num_iters: int = 1000, verbose: bool = False) -> tuple:
        r"""Trains the Multiple Linear Regression model using Batch Gradient Descent.
        
        Mathematical explanation of the update equations:
        - Let $\mathbf{w}$ be the weights vector of shape $(D,)$ and $b$ be the bias scalar.
        - Let $\alpha$ be the learning rate (step size).
        - At each iteration:
          1. Compute the cost gradients:
             - $\frac{\partial J}{\partial \mathbf{w}} = \text{dj\_dw}$
             - $\frac{\partial J}{\partial b} = \text{dj\_db}$
          2. Simultaneously update parameters in the opposite direction of the gradient:
             $$\mathbf{w} \leftarrow \mathbf{w} - \alpha \frac{\partial J}{\partial \mathbf{w}}$$
             $$b \leftarrow b - \alpha \frac{\partial J}{\partial b}$$
          3. Evaluate model cost $J(\mathbf{w}, b)$ and record it in history to monitor convergence.
          
        Args:
            X (np.ndarray): Training features matrix of shape (m, D).
            y (np.ndarray): Training target vector of shape (m,).
            learning_rate (float): Step size for optimization updates. Defaults to 0.01.
            num_iters (int): Total gradient descent steps to perform. Defaults to 1000.
            verbose (bool): If True, prints cost status updates during iteration loops.
            
        Returns:
            tuple: (weights, bias, cost_history)
                - weights (np.ndarray): Optimized model coefficients, shape (D,).
                - bias (float): Optimized intercept.
                - cost_history (list): Values of J(w,b) tracked across iterations.
        """
        X_arr = np.array(X, dtype=float)
        y_arr = np.array(y, dtype=float)
        
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
            y_arr = y_arr.reshape(-1)
            
        m, n_features = X_arr.shape
        
        # 1. Initialize parameters
        # Initializing weights to zeros is standard for Linear Regression (as the cost surface is convex)
        self.w = np.zeros(n_features)
        self.b = 0.0
        
        cost_history = []
        
        # 2. Optimization loop
        for i in range(num_iters):
            # Compute current gradients
            dj_dw, dj_db = self.compute_gradient(X_arr, y_arr)
            
            # Update parameters simultaneously
            self.w = self.w - learning_rate * dj_dw
            self.b = self.b - learning_rate * dj_db
            
            # Compute and store cost J(w, b)
            cost = self.compute_cost(X_arr, y_arr)
            cost_history.append(cost)
            
            # Verbose cost monitoring
            if verbose and (i % max(1, num_iters // 10) == 0 or i == num_iters - 1):
                print(f"Iteration {i:5d}: Cost = {cost:.6f}")
                
        return self.w, self.b, cost_history



