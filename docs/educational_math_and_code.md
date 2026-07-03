# Educational Math & Code Guide: Machine Learning from First Principles

Welcome! This guide is written for undergraduate Computer Engineering students learning Machine Learning for the first time. We will walk through the mathematical foundations and code implementations of our **Multiple Linear Regression** system, explaining the logic step-by-step.

---

## 1. The Preprocessing Pipeline (`ml/preprocessing.py`)

Before a machine learning model can learn, raw data must be cleaned, encoded, and scaled. We do this manually to understand the underlying engineering requirements.

### A. Train-Test Split
To evaluate our model fairly, we split our dataset into a **Training Set** (80%) to learn the parameters, and a **Testing Set** (20%) to validate performance.

#### The Code:
```python
def train_test_split_scratch(X, y, test_size=0.2, random_state=None):
    # Set seed for reproducibility (so we get the same split every run)
    if random_state is not None:
        np.random.seed(random_state)
    
    # 1. Generate an array of indices from 0 to m-1
    m = len(X)
    shuffled_indices = np.random.permutation(m)
    
    # 2. Determine index cutoff based on split percentage
    test_set_size = int(m * test_size)
    test_indices = shuffled_indices[:test_set_size]
    train_indices = shuffled_indices[test_set_size:]
    
    # 3. Slice inputs and targets using index arrays
    # Supports both Pandas DataFrames/Series and NumPy arrays
    if isinstance(X, (pd.DataFrame, pd.Series)):
        return X.iloc[train_indices], X.iloc[test_indices], y.iloc[train_indices], y.iloc[test_indices]
    else:
        return X[train_indices], X[test_indices], y[train_indices], y[test_indices]
```

---

### B. Missing Values Imputation
Real-world datasets often have missing entries (`NaN`). We replace them using statistical summary indicators:
*   **Numerical Features:** Replaced with the **Mean** (average value) of that column.
*   **Categorical Features:** Replaced with the **Mode** (most frequent value) of that column.

---

### C. Manual One-Hot Encoding
Computers cannot do math on strings like `"Male"` or `"PhD"`. We map them to binary values ($1$ or $0$).
To prevent the **Dummy Variable Trap** (perfect collinearity, which makes the OLS matrices singular and mathematically un-invertible), we drop the first sorted category category.

#### Mathematical Example:
If Parental Education Level has values: `['Bachelors', 'High School', 'Masters', 'PhD']`.
Lexicographical sorting gives this order. We drop the first category (`Bachelors`). This leaves 3 binary features:
*   `Parental_Education_Level_High School` = 1 if High School, 0 otherwise.
*   `Parental_Education_Level_Masters` = 1 if Masters, 0 otherwise.
*   `Parental_Education_Level_PhD` = 1 if PhD, 0 otherwise.
*   If the student's parent has a `Bachelors` degree, **all three dummy columns evaluate to 0**. The baseline case is implicitly captured when all dummies are zero.

---

### D. Manual Z-Score Standardization (Standard Scaler)
Features have vastly different scales. `Past_Exam_Scores` ranges from 0 to 100, while `Study_Hours_per_Week` is typically 0 to 40. Features with larger numeric ranges would dominate gradient updates.
We normalize features using the **Z-score** formula:

$$z = \frac{x - \mu}{\sigma}$$

*   $\mu$ is the mean (average value) of the column features.
*   $\sigma$ is the standard deviation (measure of column variance).
*   $z$ is the standardized feature, centered at 0 with a standard deviation of 1.

#### Data Leakage Prevention Rule:
We calculate ($\mu$, $\sigma$) **only on the training split**. During testing or backend scoring, we normalize incoming parameters using those exact training set statistics, preventing the model from gaining "peek ahead" knowledge of test distributions.

---

## 2. Multiple Linear Regression Engine (`ml/linear_regression.py`)

### A. Vectorized Hypothesis
Linear Regression assumes the target $y$ is a linear combination of features $X$:

$$\hat{y}_i = x_{i,1}w_1 + x_{i,2}w_2 + \dots + x_{i,D}w_D + b$$

For $m$ samples, we vectorize this calculation using matrix multiplications:

$$\mathbf{\hat{y}} = X \mathbf{w} + b$$

*   $X \in \mathbb{R}^{m \times D}$ (Matrix of features)
*   $\mathbf{w} \in \mathbb{R}^{D}$ (Vector of weight coefficients)
*   $b \in \mathbb{R}$ (Scalar intercept bias, broadcasted to all elements)

#### The Code:
```python
def predict(self, X: np.ndarray) -> np.ndarray:
    # If a single observation is passed (1D vector), reshape to 2D matrix (1, D)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    
    # NumPy dot product computes sum(x_j * w_j) vectorized on CPU
    return np.dot(X, self.w) + self.b
```

---

### B. Mean Squared Error (MSE) Cost Function
To evaluate parameter performance, we compute the cost function $J(\mathbf{w}, b)$, which calculates the average squared error between predictions $\hat{y}$ and actual scores $y$:

$$J(\mathbf{w}, b) = \frac{1}{2m} \sum_{i=1}^m (\hat{y}_i - y_i)^2$$

In vectorized code terms:

$$J(\mathbf{w}, b) = \frac{1}{2m} \|\mathbf{\hat{y}} - \mathbf{y}\|_2^2$$

#### The Code:
```python
def compute_cost(self, X: np.ndarray, y: np.ndarray) -> float:
    m = X.shape[0]
    predictions = self.predict(X)
    errors = predictions - y
    
    # Calculate sum of squared errors divided by 2 * m
    cost = np.sum(errors ** 2) / (2 * m)
    return float(cost)
```

---

### C. Vectorized Gradient Derivation
To find the directions to adjust weights and bias to reduce the cost, we take the partial derivatives of $J(\mathbf{w}, b)$ with respect to $\mathbf{w}$ and $b$.

#### 1. Derivative with respect to bias $b$:
By the chain rule, the derivative of $( \hat{y}_i - y_i )^2$ is $2( \hat{y}_i - y_i ) \cdot \frac{\partial \hat{y}_i}{\partial b}$. Since $\hat{y}_i = X_i w + b$, the derivative $\frac{\partial \hat{y}_i}{\partial b} = 1$:

$$\frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^m (\hat{y}_i - y_i)$$

#### 2. Derivative with respect to weight vector $\mathbf{w}$:
Similarly, the derivative $\frac{\partial \hat{y}_i}{\partial w_j} = x_{i,j}$. Therefore:

$$\frac{\partial J}{\partial w_j} = \frac{1}{m} \sum_{i=1}^m (\hat{y}_i - y_i) x_{i,j}$$

Vectorizing this across all features gives:

$$\frac{\partial J}{\partial \mathbf{w}} = \frac{1}{m} X^T (\mathbf{\hat{y}} - \mathbf{y})$$

#### The Code:
```python
def compute_gradient(self, X: np.ndarray, y: np.ndarray) -> tuple:
    m = X.shape[0]
    predictions = self.predict(X)
    errors = predictions - y # Vector of difference values: Shape (m,)
    
    # Vectorized gradient weights calculation (X transpose dot errors)
    # Shape: (D, m) dot (m,) -> (D,)
    dj_dw = np.dot(X.T, errors) / m
    
    # Sum of error values divided by m
    dj_db = np.sum(errors) / m
    
    return dj_dw, dj_db
```

---

### D. Parameter Updates (Gradient Descent)
We update our weights and bias parameters iteratively by stepping in the opposite direction of the gradients at learning rate step size $\alpha$:

$$\mathbf{w} \leftarrow \mathbf{w} - \alpha \frac{\partial J}{\partial \mathbf{w}}$$

$$b \leftarrow b - \alpha \frac{\partial J}{\partial b}$$

Over $1,000$ optimization loops, weights slide down the cost curve until the global minimum is reached!
