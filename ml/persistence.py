import os
import numpy as np
from ml.linear_regression import MultipleLinearRegression
from ml.preprocessing import ManualStandardScaler

def save_model(model: MultipleLinearRegression, scaler: ManualStandardScaler, save_dir: str):
    """Saves the trained model parameters and feature scaling parameters to the target directory.
    
    Explanation of implementation:
    - Creates the target save directory if it doesn't already exist.
    - Serializes model weights w as weights.npy.
    - Serializes model bias b (scalar intercept) as a single-element array in bias.npy.
    - Serializes scaler column means (scaler.means_) as scaler_means.npy.
    - Serializes scaler column standard deviations (scaler.stds_) as scaler_stds.npy.
    
    This preserves the complete inference pipeline:
    - Incoming raw data must be normalized using the exact training distribution mean and standard deviation
      before being multiplied by the coefficient weights. Saving these parameters ensures identical feature
      normalizations without retraining or exposing the model to testing/production data leakage.
      
    Args:
        model (MultipleLinearRegression): Trained model.
        scaler (ManualStandardScaler): Fitted scaler.
        save_dir (str): Absolute or relative directory path to save model files.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Save weights
    if model.w is None:
        raise ValueError("Model weights are not initialized. Model must be trained before saving.")
    np.save(os.path.join(save_dir, "weights.npy"), model.w)
    
    # 2. Save bias
    np.save(os.path.join(save_dir, "bias.npy"), np.array([model.b]))
    
    # 3. Save scaler parameters
    if scaler.means_ is None or scaler.stds_ is None:
        raise ValueError("Scaler parameters are not initialized. Scaler must be fitted before saving.")
    np.save(os.path.join(save_dir, "scaler_means.npy"), scaler.means_)
    np.save(os.path.join(save_dir, "scaler_stds.npy"), scaler.stds_)
    
    print(f"Model and scaler parameters successfully persisted to directory: {save_dir}")


def load_model(load_dir: str) -> tuple:
    """Loads the model and feature scaler parameters from the target directory.
    
    Explanation of implementation:
    - Checks that all required numpy parameters files exist in the target directory.
    - Loads weights.npy and bias.npy to instantiate and populate a MultipleLinearRegression model.
    - Loads scaler_means.npy and scaler_stds.npy to instantiate and populate a ManualStandardScaler.
    - Bypasses the need to re-fit the scaler on raw data, making the pipeline immediately available for inference.
    
    Args:
        load_dir (str): Directory path where the model parameters are stored.
        
    Returns:
        tuple: (loaded_model, loaded_scaler)
            - loaded_model (MultipleLinearRegression): Model with pre-loaded weights and bias.
            - loaded_scaler (ManualStandardScaler): Scaler with pre-loaded means and stds.
    """
    weights_path = os.path.join(load_dir, "weights.npy")
    bias_path = os.path.join(load_dir, "bias.npy")
    means_path = os.path.join(load_dir, "scaler_means.npy")
    stds_path = os.path.join(load_dir, "scaler_stds.npy")
    
    # Verify file assets
    for file_path in [weights_path, bias_path, means_path, stds_path]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Persisted model component file not found: {file_path}")
            
    # Load model params
    weights = np.load(weights_path)
    bias = float(np.load(bias_path)[0])
    model = MultipleLinearRegression(weights=weights, bias=bias)
    
    # Load scaler params
    means = np.load(means_path)
    stds = np.load(stds_path)
    scaler = ManualStandardScaler()
    scaler.means_ = means
    scaler.stds_ = stds
    
    print(f"Model and scaler parameters successfully loaded from directory: {load_dir}")
    return model, scaler
