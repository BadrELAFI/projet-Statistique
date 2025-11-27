import numpy as np
import joblib
import os
from sklearn.mixture import GaussianMixture
from datetime import datetime

def train_gmm(X, n_components, covariance_type='full', n_init=10, random_state=42, verbose=0):
    """
    Trains the GMM model with added safety checks.
    """
    # SAFETY CHECK: Ensure data is clean (Critique Point 2)
    if not np.isfinite(X).all():
        raise ValueError("❌ Error: Input data contains NaNs or Infinite values. Please check preprocessing.")

    print(f"Training GMM: k={n_components}, cov='{covariance_type}'...")
    
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        n_init=n_init,
        random_state=random_state,
        max_iter=300,
        verbose=verbose # Added verbose control (Critique Point 3)
    )
    
    gmm.fit(X)
    
    # CONVERGENCE CHECK (Critique Point 6)
    if gmm.converged_:
        print(f"✓ Model converged in {gmm.n_iter_} iterations.")
        print(f"  Log-Likelihood: {gmm.lower_bound_:.4f}")
    else:
        print("⚠ WARNING: Model did not converge. Consider increasing max_iter or scaling data.")
        
    return gmm

def save_gmm_model(gmm, metadata, model_dir='models'):
    """
    Saves model and metadata using robust path handling.
    """
    os.makedirs(model_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename_base = f"gmm_k{gmm.n_components}_{gmm.covariance_type}_{timestamp}"
    
    # 1. Save Model
    model_path = os.path.join(model_dir, f"{filename_base}.pkl")
    joblib.dump(gmm, model_path)
    
    # 2. Save Metadata
    # Robust filename handling (Critique Point 5)
    meta_path = os.path.join(model_dir, f"{filename_base}_metadata.pkl")
    
    # Validate metadata content before saving (Critique Point 4)
    required_keys = ['scaler', 'pca']
    for key in required_keys:
        if key not in metadata:
            print(f"⚠ Warning: Metadata is missing '{key}'. Visualization might fail later.")
            
    joblib.dump(metadata, meta_path)
    
    print(f"✓ Saved Model: {model_path}")
    print(f"✓ Saved Metadata: {meta_path}")
    
    # Return both paths (Critique Point 1)
    return model_path, meta_path

def load_gmm_model(model_path):
    """
    Loads model and intelligently finds metadata.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
        
    gmm = joblib.load(model_path)
    
    # Robust path reconstruction (Critique Point 5)
    base_path, _ = os.path.splitext(model_path)
    meta_path = base_path + "_metadata.pkl"
    
    metadata = None
    if os.path.exists(meta_path):
        metadata = joblib.load(meta_path)
        print("✓ Loaded Model and Metadata.")
    else:
        print("⚠ Loaded Model, but NO metadata found. Visualization functions will fail.")
        
    return gmm, metadata

