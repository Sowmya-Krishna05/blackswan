"""
Feature engineering helpers.
For demo purposes, we assume raw processed data already contains selected channels:
e.g., ['methane','aerosol_index','temp_850','temp_500','cloud_optical_depth','humidity']
"""
def make_feature_vector(df, feature_cols, seq_len=None):
    """
    df: time-ordered DataFrame
    returns: numpy array shaped (channels, seq_len)
    """
    import numpy as np
    if seq_len is not None:
        df = df.tail(seq_len)
    X = df[feature_cols].to_numpy().astype(float)
    return X.T
