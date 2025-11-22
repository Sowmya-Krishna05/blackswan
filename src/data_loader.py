"""
Minimal data loader for local demo datasets.
Assumes CSV/Parquet files exist in data/processed with time, lat, lon, and channels.
Provides fetch_latest() for "real-time" demo that reads the latest rows.
"""
import os
import pandas as pd

DATA_PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed"))

def list_processed_files():
    if not os.path.exists(DATA_PROCESSED_DIR):
        return []
    return sorted([os.path.join(DATA_PROCESSED_DIR, f) for f in os.listdir(DATA_PROCESSED_DIR) if f.endswith(('.csv','.parquet'))])

def fetch_latest(nrows=256):
    """Read the latest processed file and return last nrows as DataFrame"""
    files = list_processed_files()
    if not files:
        raise FileNotFoundError("No processed data files found in data/processed. Place sample CSV or Parquet files there.")
    latest = files[-1]
    if latest.endswith('.parquet'):
        df = pd.read_parquet(latest)
    else:
        # Read only the header first to check for a 'time' column, then read the full CSV
        try:
            header = pd.read_csv(latest, nrows=0)
        except Exception:
            # Fallback: read normally if header-only read fails
            df = pd.read_csv(latest)
        else:
            if 'time' in header.columns:
                df = pd.read_csv(latest, parse_dates=['time'])
            else:
                df = pd.read_csv(latest)
    # sort by time if present
    if 'time' in df.columns:
        df = df.sort_values('time')
    return df.tail(nrows).reset_index(drop=True)

