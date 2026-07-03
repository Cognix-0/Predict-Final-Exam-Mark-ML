import numpy as np
import pandas as pd

def train_test_split_scratch(X, y, test_size=0.2, random_state=42):
    """Splits features X and labels y into random train and test subsets.
    
    Mathematical details:
    - Given a dataset of N samples:
      1. Generates a shuffled sequence of indices from 0 to N-1 using a pseudorandom number generator.
      2. Computes the boundary index: split_idx = floor(N * (1 - test_size)).
      3. Partitions the shuffled indices:
         - Training indices: shuffled_indices[0 : split_idx]
         - Testing indices: shuffled_indices[split_idx : N]
      4. Slices X and y into X_train, X_test, y_train, y_test.
      
    Args:
        X (pd.DataFrame or np.ndarray): Features matrix.
        y (pd.Series or np.ndarray): Target vector.
        test_size (float): Proportion of dataset to include in the test split (0 to 1).
        random_state (int): Seed for deterministic random behavior.
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    # Convert inputs to numpy arrays for reliable indexing
    X_arr = np.array(X)
    y_arr = np.array(y)
    
    assert len(X_arr) == len(y_arr), f"Features and targets must have matching length. Got {len(X_arr)} and {len(y_arr)}"
    
    n_samples = len(X_arr)
    split_idx = int(np.floor(n_samples * (1.0 - test_size)))
    
    # Establish seed for reproducibility
    rng = np.random.RandomState(random_state)
    shuffled_indices = rng.permutation(n_samples)
    
    train_indices = shuffled_indices[:split_idx]
    test_indices = shuffled_indices[split_idx:]
    
    X_train, X_test = X_arr[train_indices], X_arr[test_indices]
    y_train, y_test = y_arr[train_indices], y_arr[test_indices]
    
    return X_train, X_test, y_train, y_test


class ManualImputer:
    r"""Fills missing values using training-set-derived statistics (Mean & Mode).
    
    Mathematical details:
    - Let $x_{i,j}$ be the value of sample $i$ for feature $j$.
    - For numerical features:
      - Fits the column mean on the observed values of training set:
        $$\mu_j = \frac{1}{|I_j|} \sum_{i \in I_j} x_{i,j}$$
        where $I_j$ is the set of indices where the feature value is present (non-null).
      - Replaces missing values (NaN) with $\mu_j$.
    - For categorical features:
      - Fits the column mode on the observed values:
        $$M_j = \text{mode}(\{x_{i,j} \mid i \in I_j\})$$
        where mode is the most frequently occurring value.
      - Replaces missing values (NaN) with $M_j$.
    """
    
    def __init__(self):
        self.impute_values_ = {}
        self.numerical_cols = []
        self.categorical_cols = []

    def fit(self, df: pd.DataFrame):
        """Calculates mean/mode of columns in training DataFrame."""
        self.impute_values_ = {}
        
        # Classify columns based on data type
        self.numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        
        # Calculate numerical mean imputation values
        for col in self.numerical_cols:
            non_nulls = df[col].dropna()
            if len(non_nulls) > 0:
                self.impute_values_[col] = non_nulls.mean()
            else:
                self.impute_values_[col] = 0.0  # Fallback if column is entirely null
                
        # Calculate categorical mode imputation values
        for col in self.categorical_cols:
            non_nulls = df[col].dropna()
            if len(non_nulls) > 0:
                self.impute_values_[col] = non_nulls.mode().iloc[0]
            else:
                self.impute_values_[col] = "missing"  # Fallback if column is entirely null
                
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies training set imputation values to replace null entries in any DataFrame."""
        df_imputed = df.copy()
        for col, val in self.impute_values_.items():
            if col in df_imputed.columns:
                df_imputed[col] = df_imputed[col].fillna(val)
        return df_imputed

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


class ManualOneHotEncoder:
    r"""Manually encodes categorical variables using one-hot representation, avoiding the dummy variable trap.
    
    Mathematical details:
    - Let a categorical feature $C_j$ have $K_j$ unique categories $\{c_{j,1}, c_{j,2}, \dots, c_{j,K_j}\}$.
    - To prevent linear dependency among the generated features (the dummy variable trap, causing multicollinearity),
      we generate exactly $K_j - 1$ binary dummy columns.
    - If a sample has category value $c_{j,k}$ (for $k < K_j$), the corresponding dummy column is set to 1, and others to 0.
    - If the sample has the reference category $c_{j,K_j}$, all $K_j - 1$ dummy columns are set to 0.
    - If a sample contains an unseen category (e.g. in test set), it defaults to all 0s.
    """
    
    def __init__(self, drop_first: bool = True):
        self.drop_first = drop_first
        self.categories_ = {}
        self.categorical_cols = []

    def fit(self, df: pd.DataFrame, categorical_cols: list = None):
        """Learns the unique categories from training set.
        
        Args:
            df (pd.DataFrame): Training DataFrame.
            categorical_cols (list): List of columns to encode. If None, detects object/category columns.
        """
        self.categories_ = {}
        if categorical_cols is None:
            self.categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        else:
            self.categorical_cols = list(categorical_cols)
            
        for col in self.categorical_cols:
            # Sort categories lexicographically for deterministic dummy ordering
            unique_cats = sorted(df[col].astype(str).unique().tolist())
            self.categories_[col] = unique_cats
            
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transforms DataFrame by replacing categorical columns with manual dummy representations."""
        df_encoded = df.copy()
        
        for col in self.categorical_cols:
            if col not in df_encoded.columns:
                continue
                
            cats = self.categories_[col]
            # If drop_first is True, skip the first category to avoid dummy variable trap
            cats_to_encode = cats[1:] if (self.drop_first and len(cats) > 1) else cats
            
            # Generate dummy columns
            for cat in cats_to_encode:
                dummy_col_name = f"{col}_{cat}"
                # 1 if column matches category, 0 otherwise
                df_encoded[dummy_col_name] = (df_encoded[col].astype(str) == cat).astype(float)
                
            # Drop the original categorical column
            df_encoded = df_encoded.drop(columns=[col])
            
        return df_encoded

    def fit_transform(self, df: pd.DataFrame, categorical_cols: list = None) -> pd.DataFrame:
        return self.fit(df, categorical_cols).transform(df)


class ManualStandardScaler:
    r"""Standardizes numerical features by removing the mean and scaling to unit variance.
    
    Mathematical details:
    - Let $x_{i,j}$ be the value of sample $i$ for numeric feature $j$.
    - The sample mean for feature $j$ is:
      $$\mu_j = \frac{1}{N} \sum_{i=1}^N x_{i,j}$$
    - The sample standard deviation (using population formula for matching StandardScaler) is:
      $$\sigma_j = \sqrt{\frac{1}{N} \sum_{i=1}^N (x_{i,j} - \mu_j)^2}$$
    - For each sample value, the Z-score normalized value is computed as:
      $$z_{i,j} = \frac{x_{i,j} - \mu_j}{\sigma_j}$$
    - To prevent division by zero in case of constant features ($\sigma_j = 0$),
      we define $\sigma_j' = 1.0$ if $\sigma_j < 10^{-12}$, otherwise $\sigma_j' = \sigma_j$.
    """
    
    def __init__(self):
        self.means_ = None
        self.stds_ = None
        self.feature_names = []

    def fit(self, X: np.ndarray, feature_names: list = None):
        """Calculates means and standard deviations along the column axes of the training array X."""
        X_arr = np.array(X, dtype=float)
        
        self.means_ = np.mean(X_arr, axis=0)
        self.stds_ = np.std(X_arr, axis=0)
        
        # Handle zero variance columns gracefully to prevent NaN errors
        self.stds_ = np.where(self.stds_ < 1e-12, 1.0, self.stds_)
        
        if feature_names is not None:
            self.feature_names = list(feature_names)
            
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Applies standardization (Z-score scaling) on array X using fitted parameters."""
        X_arr = np.array(X, dtype=float)
        
        if self.means_ is None or self.stds_ is None:
            raise ValueError("Scaler has not been fitted. Call fit() first.")
            
        return (X_arr - self.means_) / self.stds_

    def fit_transform(self, X: np.ndarray, feature_names: list = None) -> np.ndarray:
        return self.fit(X, feature_names).transform(X)
