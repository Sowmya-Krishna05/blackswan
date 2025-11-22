
# BlackSwan — Atmospheric Prediction

A small research / demo repository for preprocessing, modeling, and running inference for atmospheric data with a focus on rare/extreme ("black swan") events. The codebase contains data loaders, feature engineering, model components, and a Streamlit demo to explore predictions.

**Quick Start**

- **Install dependencies:**

	```powershell
	pip install -r requirements.txt
	```

- **Run the demo UI:**

	```powershell
	streamlit run src/streamlit_app.py
	```

- **Run prediction (example):**

	```powershell
	python src/predict.py --config configs/infer.yaml
	```

	Note: the exact CLI options for `predict.py` depend on the script's implementation. Check the script's docstring or `--help`.

**Repository layout**

- `configs/` : YAML configuration files (e.g., `configs/infer.yaml`) used by inference or experiments.
- `data/processed/` : Processed CSV datasets used by the project (`multi_location_storm.csv`, `realistic_atmospheric_data.csv`).
- `models/` : Saved artifacts and model code. `models/scaler.joblib` is a pre-fit scaler used at inference time.
- `src/` : Main Python modules and entry points:
	- `src/preprocessing.py` — data cleaning and preprocessing utilities.
	- `src/data_loader.py` — functions to load datasets from `data/`.
	- `src/feature_engineering.py` — feature transforms and generation logic.
	- `src/predict.py` — inference / prediction script; reads model artifacts and config.
	- `src/streamlit_app.py` — Streamlit-based demo UI for interactive prediction and visualization.
	- `src/models/` — modeling code (autoencoder, sequence models, scikit-learn baselines).

**Data**

- Example processed datasets are in `data/processed/`. If you need raw data, keep it out of the repository and add instructions here for how to regenerate processed files.
- `models/scaler.joblib` contains a saved scaler used to transform features at inference.

**Usage notes**

- Configs: The project uses YAML configs found in `configs/`. Adjust paths and runtime options there before running inference.
- If a script provides a `--help` flag you can run:

	```powershell
	python src/predict.py --help
	```

- To run the Streamlit UI locally, use the `streamlit run` command above; the app will open a local browser window.

**Development**

- Code style: follow existing project conventions in `src/`.
- Virtual environments: it is recommended to use `venv` or `conda` to install dependencies from `requirements.txt`.

**Contributing**

- If you'd like to contribute, open an issue first describing the change. For code changes, submit a pull request with tests or a short demo showing the change.

**Troubleshooting & Tips**

- If imports fail, ensure your Python path includes the project root or run scripts from the project root so `src/` modules resolve correctly.
- If inference complains about missing artifacts, verify `models/scaler.joblib` and other model files are present and update `configs/infer.yaml` paths accordingly.
 
**User Flow (Streamlit Demo)**

- **Load processed dataset via sidebar:** pick a dataset from `data/processed/`.
- **Choose a location:** select a geographic location from the dataset.
- **Scroll through time using the slider:** move the time window to inspect different periods.
- **View live map preview:** see the selected location and nearby points on an interactive map.
- **Analyze time-series charts for signals:** visualize temperature, pressure, wind, and engineered features.
- **Run anomaly prediction for the selected window:** trigger the model to score the time window for anomalies.
- **Download the prediction CSV:** export predictions and scores for offline analysis.

**Why This Project Fits SkyHack Perfectly**

- **Space-tech & Earth observation alignment:** uses atmospheric datasets and geospatial views relevant to EO challenges.
- **AI for atmospheric anomaly detection:** demonstrates modeling approaches for rare events.
- **Real-time visualization:** Streamlit dashboard shows interactive, near-real-time exploration of signals and predictions.
- **Polished, interactive UI:** the demo emphasizes clarity and reproducibility for judges and stakeholders.
- **Clean architecture & documented datasets:** modular code (`src/`) and processed CSVs in `data/processed/` make inspection and replication straightforward.
- **Local-first reproducibility:** runs entirely locally without external services by default.

**Future Enhancements**

- Live integration with NASA GES-DISC or Copernicus APIs for automated ingestion.
- LSTM / LiteSeq models for longer-window forecasting and improved temporal context.
- Anomaly classification tags (e.g., Dust storm / Cyclone / Fire event) for interpretable outputs.
- Spatial heatmaps of anomaly clusters and cluster-tracking over time.


**Uses of This Project**

The Black Swan Atmospheric Anomaly Prediction System provides fast, ML-based detection of abnormal atmospheric behavior using satellite-like environmental signals. Key uses include:

1. Early Anomaly Detection
Identifies unusual methane spikes, aerosol surges, humidity bursts, temperature drops, and storm-like patterns.

2. Earth Observation Data Interpretation
Acts as a lightweight dashboard for interpreting atmospheric data from satellites, sensors, or reanalysis feeds.

3. Disaster Preparedness
Supports early alerts for storms, pollution events, heavy rainfall conditions, and potential climate-related risks.

4. Environmental Monitoring
Useful for industries and agencies tracking emissions, methane leaks, or rapid atmospheric changes.

5. Research & Academic Use
A clean, modular tool for students and researchers working on climate analytics, time-series forecasting, or anomaly detection.

6. Space-Tech & Hackathon Prototyping
Demonstrates real-time atmospheric intelligence suitable for space missions, innovation challenges, and Earth-observation prototypes.

