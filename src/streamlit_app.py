# src/streamlit_app.py
import sys
import os
from pathlib import Path
import time as _time

# Ensure project root is on PYTHONPATH so "src" package imports work on Windows
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd
import numpy as np

# lightweight backend loader/predictor (sklearn baseline fallback)
from src.predict import load_models_prefer_sklearn, predict_realtime

st.set_page_config(page_title="Black Swan — Real-time Demo", layout="wide")
st.title("Predicting Atmospheric Black Swan Events")

# --------------------------
# Paths & defaults
# --------------------------
PROJECT_ROOT_PATH = Path(PROJECT_ROOT)
DATA_PROCESSED_DIR = PROJECT_ROOT_PATH.joinpath("data", "processed")
# Demo file candidates (prefer project `data/processed/` first, then typical session locations)
DEMO_CANDIDATES = [
    DATA_PROCESSED_DIR.joinpath("multi_location_storm.csv"),
    DATA_PROCESSED_DIR.joinpath("realistic_atmospheric_data.csv"),
    Path("/mnt/data/multi_location_storm.csv"),
    Path("/mnt/data/realistic_atmospheric_data.csv"),
]
# Choose the first candidate that exists, otherwise default to the first candidate (repo path)
DEMO_LOCAL_PATH = next((p for p in DEMO_CANDIDATES if p.exists()), DEMO_CANDIDATES[0])

FEATURE_COLS_DEFAULT = "methane,aerosol_index,temp_850,temp_500,cloud_optical_depth,humidity"
SEQ_LEN = 128
PRED_LEN = 14

# --------------------------
# Sidebar controls
# --------------------------
st.sidebar.header("Configuration")
feature_text = st.sidebar.text_input("Feature columns (comma-separated)", value=FEATURE_COLS_DEFAULT)
FEATURE_COLS = [c.strip() for c in feature_text.split(",") if c.strip()]

SEQ_LEN = st.sidebar.number_input("Window length (rows)", value=SEQ_LEN, min_value=32, max_value=1024, step=16)
PRED_LEN = st.sidebar.number_input("Prediction length (steps)", value=PRED_LEN, min_value=1, max_value=30)

st.sidebar.markdown("**Data controls**")
st.sidebar.info("Place your CSV/Parquet files in `data/processed/` (project root).")

if st.sidebar.button("Detect files in data/processed"):
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    found = sorted([p for p in DATA_PROCESSED_DIR.iterdir() if p.suffix.lower() in (".csv", ".parquet")])
    if found:
        st.sidebar.success(f"Found {len(found)} file(s). Latest: {found[-1].name}")
    else:
        st.sidebar.warning("No files found in data/processed")

if st.sidebar.button("Load demo CSV into data/processed (copy)"):
    # copy demo into data/processed if present
    try:
        if DEMO_LOCAL_PATH.exists():
            DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
            target = DATA_PROCESSED_DIR.joinpath(DEMO_LOCAL_PATH.name)
            if not target.exists():
                import shutil
                shutil.copy(DEMO_LOCAL_PATH, target)
            st.sidebar.success(f"Copied demo to {target.name}")
        else:
            st.sidebar.error(f"Demo file not found at {DEMO_LOCAL_PATH}")
    except Exception as e:
        st.sidebar.error(str(e))

# model loading (prefers sklearn baseline if torch not available)
load_msg = st.sidebar.empty()
try:
    backend, model_a, model_b = load_models_prefer_sklearn(feature_cols=FEATURE_COLS, device='cpu', seq_len=SEQ_LEN, pred_len=PRED_LEN)
    load_msg.success(f"Backend: {backend}")
except Exception as e:
    backend, model_a, model_b = 'sklearn', None, None
    load_msg.error(f"Model load failed - using fallback: {e}")

# --------------------------
# File selection (no absolute path shown)
# --------------------------
st.sidebar.markdown("### Choose data file")
DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
available = sorted([p for p in DATA_PROCESSED_DIR.iterdir() if p.suffix.lower() in (".csv", ".parquet")])
file_names = [p.name for p in available]

# Add demo option if demo exists and isn't already in the folder list
if DEMO_LOCAL_PATH.exists() and DEMO_LOCAL_PATH.name not in file_names:
    file_names.insert(0, DEMO_LOCAL_PATH.name)  # show demo as top option

selected_name = None
if file_names:
    selected_name = st.sidebar.selectbox("Processed files", options=file_names, index=0)
else:
    st.sidebar.write("No processed files found. Use 'Load demo CSV' or copy files into data/processed.")

# load dataframe
df = None
selected_file_path = None
if selected_name:
    # prefer file in data/processed if exists, else fallback to demo local path
    candidate1 = DATA_PROCESSED_DIR.joinpath(selected_name)
    if candidate1.exists():
        selected_file_path = candidate1
    elif DEMO_LOCAL_PATH.exists() and DEMO_LOCAL_PATH.name == selected_name:
        selected_file_path = DEMO_LOCAL_PATH
    try:
        if selected_file_path and selected_file_path.suffix.lower() == ".parquet":
            df = pd.read_parquet(selected_file_path)
        elif selected_file_path:
            df = pd.read_csv(selected_file_path, parse_dates=["time"])
    except Exception as e:
        st.error(f"Failed to load {selected_name}: {e}")
        df = None

# Download original CSV (serve bytes) — uses local path from this environment
if selected_file_path and selected_file_path.exists():
    try:
        with open(selected_file_path, "rb") as fh:
            data_bytes = fh.read()
        st.sidebar.download_button("Download selected file", data=data_bytes, file_name=selected_file_path.name, mime="text/csv")
    except Exception:
        pass

# --------------------------
# Main interactive UI
# --------------------------
st.subheader("Interactive controls & visualization")
if df is None:
    st.info("No data loaded. Please detect files or load demo CSV.")
    st.stop()

# ensure time is datetime and sorted
if "time" in df.columns:
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.sort_values("time").reset_index(drop=True)
else:
    # create synthetic time index if missing
    df = df.reset_index().rename(columns={"index": "time"})
    df["time"] = pd.to_datetime(df["time"])

# Build location options from unique lat/lon (robust rounding)
if not {"lat", "lon"}.issubset(df.columns):
    st.error("Dataset must contain 'lat' and 'lon' columns.")
    st.stop()

df["lat_lon"] = df["lat"].round(6).astype(str) + "," + df["lon"].round(6).astype(str)
locations = df[["lat", "lon", "lat_lon"]].drop_duplicates().reset_index(drop=True)
if locations.empty:
    st.error("No location coordinates (lat/lon) found in the dataset.")
    st.stop()

loc_opts = [(f"{r.lat:.4f},{r.lon:.4f}", r.lat_lon) for _, r in locations.iterrows()]

loc_display = [l[0] for l in loc_opts]
selected_loc_label = st.selectbox("Select location (lat,lon)", options=loc_display, index=0)
# find lat_lon key
selected_latlon_key = loc_opts[loc_display.index(selected_loc_label)][1]
df_loc = df[df["lat_lon"] == selected_latlon_key].copy().reset_index(drop=True)

st.markdown(f"**Location:** {selected_loc_label} — records: {len(df_loc)}")

# map for the selected location (shows last 200 points)
try:
    if len(df_loc) > 0:
        st.map(df_loc.tail(200)[["lat", "lon"]])
    else:
        st.write("No lat/lon points to map for this location.")
except Exception:
    st.write("Map preview not available for this dataset.")

# Time slider (select the window end index) — safe handling for small datasets
max_idx = len(df_loc) - 1

if max_idx <= 0:
    # Not enough data for slider — render static view of available record(s)
    st.warning("Not enough data points for this location to use the slider (need at least 2). Showing available record(s).")
    slider_idx = 0
    sel_time = df_loc.loc[slider_idx, "time"] if len(df_loc) > 0 else None
    if sel_time is not None:
        st.write("Selected time:", sel_time)
else:
    default_idx = max_idx
    slider_idx = st.slider("Choose window end (index/time)", min_value=0, max_value=int(max_idx), value=int(default_idx), step=1)
    # display selected time
    sel_time = df_loc.loc[slider_idx, "time"]
    st.write("Selected time:", sel_time)

# Autoplay controls (kept simple)
autoplay = st.checkbox("Autoplay (advance by 1 index when clicking Step)", value=False)
if autoplay and max_idx > 0:
    if st.button("Step forward by 1"):
        slider_idx = min(max_idx, slider_idx + 1)
        sel_time = df_loc.loc[slider_idx, "time"]
        st.experimental_rerun()

# Extract sliding window ending at slider_idx (works even if slider_idx == 0)
start_idx = max(0, int(slider_idx) - SEQ_LEN + 1)
window_df = df_loc.iloc[start_idx:int(slider_idx) + 1].reset_index(drop=True)

# show preview of window
st.markdown("Window preview (last rows of selected window):")
st.dataframe(window_df.tail(6))

# Show multi-feature time-series for the location (entire recent history) — robust plotting
with st.expander("Time-series (location)"):
    # Defensive data cleaning for plotting
    df_plot = df_loc.copy()

    # Ensure time is datetime; coerce invalid -> NaT, then drop invalid
    df_plot["time"] = pd.to_datetime(df_plot["time"], errors="coerce")
    df_plot = df_plot.dropna(subset=["time"])
    if df_plot.empty:
        st.write("No valid time data available for this location.")
    else:
        # Only plot columns that actually exist
        plot_feats = [c for c in FEATURE_COLS if c in df_plot.columns]
        if not plot_feats:
            st.write("Selected feature columns are not present in the dataset.")
        else:
            # Convert features to numeric, coerce invalid -> NaN
            for c in plot_feats:
                df_plot[c] = pd.to_numeric(df_plot[c], errors="coerce")

            # Keep rows where at least one feature is finite
            finite_mask = df_plot[plot_feats].applymap(lambda x: np.isfinite(x)).any(axis=1)
            df_plot = df_plot.loc[finite_mask].copy()

            if df_plot.empty:
                st.write("After cleaning, no finite feature values remain to plot.")
                invalid_counts = {c: int(df_loc[c].isna().sum() if c in df_loc.columns else 0) for c in plot_feats}
                st.write("Invalid counts (per feature):", invalid_counts)
            else:
                # Interpolate small gaps for visual continuity (time-based)
                df_plot = df_plot.set_index("time").sort_index()
                try:
                    df_plot[plot_feats] = df_plot[plot_feats].interpolate(method="time", limit=6, limit_direction="both")
                except Exception:
                    # fallback: simple linear interpolation
                    df_plot[plot_feats] = df_plot[plot_feats].interpolate(limit=6, limit_direction="both")

                # Limit to last N points for performance
                N = 500
                to_plot = df_plot[plot_feats].tail(N)

                # Final safety: replace infinities and drop rows where all features are NaN
                to_plot = to_plot.replace([np.inf, -np.inf], np.nan).dropna(how="all")

                if to_plot.empty:
                    st.write("Plot data empty after removing non-finite values.")
                else:
                    st.line_chart(to_plot)

# Run prediction on the chosen window
if st.button("Run prediction for selected window"):
    try:
        res = predict_realtime(window_df, FEATURE_COLS, model_a, model_b, backend=backend, device="cpu", seq_len=SEQ_LEN, pred_len=PRED_LEN)
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        res = None

    if res:
        prob = float(res.get("prob", 0.0))
        recon_err = res.get("recon_err", None)
        methane_future = res.get("methane_future", [])

        # Metric + progress bar
        st.metric("Anomaly probability", f"{prob:.3f}")
        pct = int(np.clip(prob * 100, 0, 100))
        st.progress(pct)

        # Show reconstruction/error and methane forecast
        st.write("Reconstruction / anomaly score:", recon_err)
        if methane_future:
            mf = pd.DataFrame({"predicted_methane": methane_future})
            st.line_chart(mf)

        # Quick export of prediction result
        out_row = window_df.tail(1).copy()
        out_row["anomaly_prob"] = prob
        out_row["recon_err"] = recon_err
        st.download_button("Download single-prediction CSV", out_row.to_csv(index=False).encode("utf-8"), file_name="prediction_single.csv", mime="text/csv")

# Quick diagnostics and tips
st.markdown("---")
st.caption("Tips: use the slider to test different windows. Use 'Load demo CSV' in sidebar to copy the provided demo file into the repo's data/processed directory.")

# show small file info (filename only)
st.sidebar.markdown("### File info")
if selected_file_path:
    st.sidebar.write(selected_file_path.name)
else:
    st.sidebar.write("No file loaded")
