"""Optimize ensemble weights, mean-scale to v17m, build submission CSVs."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

# v17m means (target leaderboard scaling)
V17M_MEAN_R = 4_516_336.0
V17M_MEAN_C = 3_858_794.0

V17M_PATH = 'diag_submissions/submission_v17m_top60_a05.csv'
SAMPLE_SUB = 'sample_submission.csv'

def opt_weights(val_stack, y_val, n_starts=30, seed=42):
    """Find non-negative weights summing to 1 minimizing MAE on validation."""
    n = val_stack.shape[0]
    rng = np.random.RandomState(seed)
    best_w = None; best_mae = np.inf
    def loss(w):
        w = np.maximum(w, 0); w = w / (w.sum() + 1e-12)
        pred = w @ val_stack
        return np.mean(np.abs(pred - y_val))
    starts = [np.ones(n)/n]
    for _ in range(n_starts - 1):
        starts.append(rng.dirichlet(np.ones(n)))
    for w0 in starts:
        r = minimize(loss, w0, method='Nelder-Mead',
                     options={'xatol':1e-6, 'fatol':1e-6, 'maxiter':5000})
        if r.fun < best_mae:
            best_mae = r.fun
            w = np.maximum(r.x, 0); w = w / (w.sum() + 1e-12)
            best_w = w
    return best_w, best_mae

for variant in ['safe', 'pattern']:
    print(f"\n=== Building submission for v33_{variant} ===")
    d = np.load(f'ml_v33_{variant}_preds.npz', allow_pickle=True)
    R_keys = d['Revenue_keys']; C_keys = d['COGS_keys']
    R_val = d['Revenue_val'];   R_test = d['Revenue_test']; y_val_R = d['Revenue_y_val']
    C_val = d['COGS_val'];      C_test = d['COGS_test'];    y_val_C = d['COGS_y_val']
    test_dates = d['test_dates']
    print(f"  R_keys={list(R_keys)}  shapes val={R_val.shape} test={R_test.shape}")

    # Optimize weights
    w_R, mae_R = opt_weights(R_val, y_val_R)
    w_C, mae_C = opt_weights(C_val, y_val_C)
    pooled_val_mae = (mae_R + mae_C) / 2
    print(f"  val MAE Rev={mae_R:,.0f}  COGS={mae_C:,.0f}  pooled={pooled_val_mae:,.0f}")
    print(f"  w_R: " + ", ".join([f"{k}={w:.3f}" for k,w in zip(R_keys, w_R) if w > 0.01]))
    print(f"  w_C: " + ", ".join([f"{k}={w:.3f}" for k,w in zip(C_keys, w_C) if w > 0.01]))

    # Combine test
    pred_R = w_R @ R_test
    pred_C = w_C @ C_test

    # Pre-scale stats
    print(f"  Pre-scale: pred_R mean={pred_R.mean():,.0f}  pred_C mean={pred_C.mean():,.0f}")

    # Mean-scale to v17m
    scale_R = V17M_MEAN_R / pred_R.mean()
    scale_C = V17M_MEAN_C / pred_C.mean()
    pred_R_scaled = np.clip(pred_R * scale_R, 0, None)
    pred_C_scaled = np.clip(pred_C * scale_C, 0, None)
    print(f"  Scale factors: R={scale_R:.3f} C={scale_C:.3f}")
    print(f"  Post-scale: pred_R mean={pred_R_scaled.mean():,.0f}  pred_C mean={pred_C_scaled.mean():,.0f}")

    # Build submission DataFrame
    template = pd.read_csv(SAMPLE_SUB)
    print(f"  Template shape: {template.shape}, cols: {list(template.columns)}")
    out = template.copy()
    # Map test_dates to template Date column
    date_map_R = dict(zip(test_dates, pred_R_scaled))
    date_map_C = dict(zip(test_dates, pred_C_scaled))
    out['Revenue'] = out['Date'].astype(str).map(date_map_R)
    out['COGS']    = out['Date'].astype(str).map(date_map_C)
    miss_R = out['Revenue'].isna().sum(); miss_C = out['COGS'].isna().sum()
    print(f"  Missing in output: R={miss_R}, C={miss_C}")
    if miss_R or miss_C:
        # Fall back to mean for missing
        out['Revenue'] = out['Revenue'].fillna(V17M_MEAN_R)
        out['COGS'] = out['COGS'].fillna(V17M_MEAN_C)

    out_path = f'diag_submissions/submission_v33_{variant}.csv'
    out.to_csv(out_path, index=False)
    print(f"  ✓ Saved {out_path}")
    print(f"  Final means: R={out['Revenue'].mean():,.0f}  C={out['COGS'].mean():,.0f}")

print("\nDone.")
