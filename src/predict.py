"""
Real-time prediction utilities. Prefers a lightweight sklearn/numpy baseline if PyTorch is unavailable or fails to load.
Exposes load_models_prefer_sklearn and predict_realtime.
"""
import os, numpy as np
from pathlib import Path
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models")

def try_import_torch():
    try:
        import torch
        return torch
    except Exception:
        return None

try:
    from src.models.sk_baseline import SKBaseline
except Exception:
    SKBaseline = None

def load_models_prefer_sklearn(feature_cols, device='cpu', seq_len=128, pred_len=14):
    torch_mod = try_import_torch()
    feature_cols = list(feature_cols)
    if torch_mod is None:
        if SKBaseline is None:
            raise RuntimeError("Neither torch nor sklearn baseline available.")
        baseline = SKBaseline(feature_cols)
        demo_csv = Path("/mnt/data/realistic_atmospheric_data.csv")
        processed_dir = Path(MODELS_DIR).parents[0].joinpath("data", "processed")
        if demo_csv.exists():
            try:
                import pandas as pd
                df = pd.read_csv(demo_csv, parse_dates=['time'])
                arr = df[feature_cols].to_numpy().astype(float)
                baseline.fit(arr)
            except Exception:
                pass
        else:
            try:
                import pandas as pd
                files = list(processed_dir.glob("*.csv")) + list(processed_dir.glob("*.parquet"))
                if files:
                    f = files[-1]
                    if f.suffix == ".parquet":
                        df = pd.read_parquet(f)
                    else:
                        df = pd.read_csv(f, parse_dates=['time'])
                    arr = df[feature_cols].to_numpy().astype(float)
                    baseline.fit(arr)
            except Exception:
                pass
        return 'sklearn', baseline, None

    try:
        from src.models.autoencoder import ConvAutoencoder
        from src.models.sequence import SeqPredictor
    except Exception:
        if SKBaseline is None:
            raise RuntimeError("Torch available but model modules failed to import, and sklearn baseline unavailable.")
        baseline = SKBaseline(feature_cols)
        return 'sklearn', baseline, None

    ae = ConvAutoencoder(channels=len(feature_cols), latent_dim=64)
    seq = SeqPredictor(input_dim=len(feature_cols), hidden=128, nlayers=2, out_len=pred_len)
    ae_path = os.path.join(MODELS_DIR, "autoencoder.pt")
    seq_path = os.path.join(MODELS_DIR, "sequence.pt")
    try:
        import torch
        if os.path.exists(ae_path): ae.load_state_dict(torch.load(ae_path, map_location=device))
        if os.path.exists(seq_path): seq.load_state_dict(torch.load(seq_path, map_location=device))
        ae.eval(); seq.eval()
        return 'torch', ae, seq
    except Exception:
        if SKBaseline is None: raise
        baseline = SKBaseline(feature_cols)
        return 'sklearn', baseline, None

def compute_prob_from_scores(recon_score, methane_future):
    r = float(recon_score)
    r_norm = 1.0 - np.exp(-r)
    methane_score = 0.0
    if methane_future:
        baseline = np.mean(methane_future[: max(1, len(methane_future)//3) ])
        peak = np.max(methane_future)
        methane_score = min(1.0, max(0.0, (peak - baseline)/(abs(baseline)+1e-9)))
    prob = 0.6*r_norm + 0.4*methane_score
    return float(min(1.0, prob))

def predict_realtime(window_df, feature_cols, model_a, model_b=None,
                     backend='auto', device='cpu', seq_len=128, pred_len=14):

    cols = list(feature_cols)
    X = window_df[cols].to_numpy().astype(float)

    # Force sklearn if torch unavailable
    if backend == 'auto':
        try:
            import torch
            backend = 'torch'
        except Exception:
            backend = 'sklearn'

    if backend == 'torch' and model_a is not None and model_b is not None:
        try:
            import torch
            x = X.T
            if x.shape[1] < seq_len:
                pad = seq_len - x.shape[1]
                last = x[:, -1:]
                x = np.concatenate([np.repeat(last, pad, axis=1), x], axis=1)
            x_ae = torch.tensor(x).unsqueeze(0).float().to(device)
            with torch.no_grad():
                recon = model_a(x_ae)
                recon_err = float(((x_ae - recon)**2).mean().cpu().numpy())
            x_seq = torch.tensor(x.T).unsqueeze(0).float().to(device)
            with torch.no_grad():
                fut = model_b(x_seq)
            try:
                midx = cols.index("methane")
            except:
                midx = 0
            methane_future = fut[0,:,midx].cpu().numpy().tolist()
            prob = compute_prob_from_scores(recon_err, methane_future)
            return {"recon_err": recon_err, "methane_future": methane_future, "prob": prob}
        except Exception:
            backend = 'sklearn'

    # sklearn fallback
    baseline = model_a
    try:
        if hasattr(baseline, "is_fitted") and not baseline.is_fitted:
            baseline.fit(X)
    except:
        pass
    try:
        score = baseline.anomaly_score(X)
    except:
        score = float(np.mean(np.var(X, axis=0)))

    try:
        methane_future = baseline.predict_methane_trend(X, pred_len)
    except:
        last_m = X[-1, cols.index("methane")] if "methane" in cols else X[-1,0]
        methane_future = [float(last_m)] * pred_len

    prob = compute_prob_from_scores(score, methane_future)
    return {"recon_err": score, "methane_future": methane_future, "prob": prob}
