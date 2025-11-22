"""
Preprocessing utilities for real-time inference.
Saves/loads scaler using joblib. For demo, uses simple normalization.
"""
import os
import numpy as np
import joblib

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")

def fit_and_save_scaler(X, path=SCALER_PATH):
    # X: np.array (n_samples, n_features)
    from sklearn.preprocessing import StandardScaler
    os.makedirs(os.path.dirname(path), exist_ok=True)
    scaler = StandardScaler()
    scaler.fit(X)
    joblib.dump(scaler, path)
    return scaler

def load_scaler(path=SCALER_PATH):
    if os.path.exists(path):
        return joblib.load(path)
    return None

def preprocess_realtime(df, feature_cols):
    """
    df: pandas.DataFrame, must contain feature_cols
    returns numpy array (channels, seq_len) normalized using scaler if available
    """
    import numpy as np
    X = df[feature_cols].to_numpy().astype(float)
    # transpose to (channels, seq_len)
    X = X.T
    scaler = load_scaler()
    if scaler is not None:
        # scaler expects shape (n_samples, n_features) -> we transpose back
        X_t = X.T
        X_t = scaler.transform(X_t)
        X = X_t.T
    return X
