"""Level-1 meta: RidgeCV on 2022-H2 val, level-0 = weighted ensemble preds from v37, v40, v42.
No retrain; reads ml_v*_pattern_preds.npz. Export submission_v44_meta_ridge.csv."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import RidgeCV

V17M_MEAN_R = 4_516_336.0
V17M_MEAN_C = 3_858_794.0
SAMPLE_SUB = 'sample_submission.csv'
NPZ_PATHS = [
    ('v37', 'ml_v37_pattern_preds.npz'),
    ('v40', 'ml_v40_pattern_preds.npz'),
    ('v42', 'ml_v42_pattern_preds.npz'),
]

def opt_weights(val_stack, y_val, n_starts=30, seed=42):
    n = val_stack.shape[0]
    rng = np.random.RandomState(seed)
    best_w = None
    best_mae = np.inf
    def loss(w):
        w = np.maximum(w, 0)
        w = w / (w.sum() + 1e-12)
        return np.mean(np.abs(w @ val_stack - y_val))
    starts = [np.ones(n) / n] + [rng.dirichlet(np.ones(n)) for _ in range(n_starts - 1)]
    for w0 in starts:
        r = minimize(loss, w0, method='Nelder-Mead',
                     options={'xatol': 1e-6, 'fatol': 1e-6, 'maxiter': 5000})
        if r.fun < best_mae:
            best_mae = r.fun
            w = np.maximum(r.x, 0)
            w = w / (w.sum() + 1e-12)
            best_w = w
    return best_w, best_mae


def ensemble_pred(npz_path, prefix):
    """prefix 'Revenue' or 'COGS' -> (w, mae, val_vec, test_vec, y_val, keys, test_dates)"""
    d = np.load(npz_path, allow_pickle=True)
    keys = d[f'{prefix}_keys']
    val = d[f'{prefix}_val']
    test = d[f'{prefix}_test']
    y_val = d[f'{prefix}_y_val']
    test_dates = d['test_dates']
    w, mae = opt_weights(val, y_val)
    return w, mae, w @ val, w @ test, y_val, keys, test_dates


print("=== v44 Meta Ridge: level-0 from v37, v40, v42 ===\n")

# Revenue
rows_R = []
vals_R = []
tests_R = []
maes_R = []
td = None
for name, path in NPZ_PATHS:
    w, mae, pv, pt, yv, keys, test_dates = ensemble_pred(path, 'Revenue')
    print(f"Revenue {name}: val MAE={mae:,.0f}  w>0.01: " + ", ".join(
        f"{k}={x:.3f}" for k, x in zip(keys, w) if x > 0.01))
    rows_R.append(name)
    vals_R.append(pv)
    tests_R.append(pt)
    maes_R.append(mae)
    if td is None:
        td = test_dates
        y_R = yv
    else:
        assert np.array_equal(td, test_dates)
        assert np.allclose(y_R, yv)

Xv_R = np.column_stack(vals_R)
Xt_R = np.column_stack(tests_R)
alphas = np.logspace(0, 6, 25)
meta_R = RidgeCV(alphas=alphas, cv=5)
meta_R.fit(Xv_R, y_R)
pred_val_R = meta_R.predict(Xv_R)
pred_test_R = meta_R.predict(Xt_R)
mae_val_R_meta = np.mean(np.abs(pred_val_R - y_R))
mae_val_R_best_single = min(maes_R)
print(f"\nRevenue: RidgeCV alpha={meta_R.alpha_:.2f}  coef={meta_R.coef_}  intercept={meta_R.intercept_:.2f}")
print(f"  val MAE meta={mae_val_R_meta:,.0f}  best single line={mae_val_R_best_single:,.0f}")

# COGS
vals_C = []
tests_C = []
maes_C = []
y_C = None
for name, path in NPZ_PATHS:
    w, mae, pv, pt, yv, keys, test_dates = ensemble_pred(path, 'COGS')
    print(f"\nCOGS {name}: val MAE={mae:,.0f}")
    vals_C.append(pv)
    tests_C.append(pt)
    maes_C.append(mae)
    if y_C is None:
        y_C = yv
    else:
        assert np.allclose(y_C, yv)

Xv_C = np.column_stack(vals_C)
Xt_C = np.column_stack(tests_C)
meta_C = RidgeCV(alphas=alphas, cv=5)
meta_C.fit(Xv_C, y_C)
pred_val_C = meta_C.predict(Xv_C)
pred_test_C = meta_C.predict(Xt_C)
mae_val_C_meta = np.mean(np.abs(pred_val_C - y_C))
mae_val_C_best_single = min(maes_C)
print(f"\nCOGS: RidgeCV alpha={meta_C.alpha_:.2f}  coef={meta_C.coef_}  intercept={meta_C.intercept_:.2f}")
print(f"  val MAE meta={mae_val_C_meta:,.0f}  best single line={mae_val_C_best_single:,.0f}")

pooled_meta = (mae_val_R_meta + mae_val_C_meta) / 2
# naive average of three lines (equal weight) on val — reference
eq_R = np.mean(np.abs(Xv_R.mean(axis=1) - y_R))
eq_C = np.mean(np.abs(Xv_C.mean(axis=1) - y_C))
print(f"\n=== Val pooled MAE: meta={pooled_meta:,.0f}  equal-mean blend={((eq_R+eq_C)/2):,.0f} ===")
print(f"Reference v41 components: v37 pooled ~368.5k (see logs); compare meta vs best single.")

scale_R = V17M_MEAN_R / pred_test_R.mean()
scale_C = V17M_MEAN_C / pred_test_C.mean()
pred_R_s = np.clip(pred_test_R * scale_R, 0, None)
pred_C_s = np.clip(pred_test_C * scale_C, 0, None)

template = pd.read_csv(SAMPLE_SUB)
out = template.copy()
out['Revenue'] = out['Date'].astype(str).map(dict(zip(td, pred_R_s)))
out['COGS'] = out['Date'].astype(str).map(dict(zip(td, pred_C_s)))
out['Revenue'] = out['Revenue'].fillna(V17M_MEAN_R)
out['COGS'] = out['COGS'].fillna(V17M_MEAN_C)

path_out = 'diag_submissions/submission_v44_meta_ridge.csv'
out.to_csv(path_out, index=False)
print(f"\n✓ Saved {path_out}  means R={out['Revenue'].mean():,.0f} C={out['COGS'].mean():,.0f}")
