"""Grid blend: w * v41_B + (1-w) * v42 (same w for Revenue and COGS).
Re-mean-scale to v17m after blend. w in {0.75, 0.8, 0.85, 0.9} — favor v41_B (best LB)."""
import numpy as np
import pandas as pd

V17M_R = 4_516_336.0
V17M_C = 3_858_794.0

v41 = pd.read_csv('diag_submissions/submission_v41_B_7030.csv')
v42 = pd.read_csv('diag_submissions/submission_v42_geo_returns.csv')
assert len(v41) == len(v42)
v41['Date'] = v41['Date'].astype(str)
v42['Date'] = v42['Date'].astype(str)
merged = v41.merge(v42, on='Date', suffixes=('_41', '_42'))
r41 = merged['Revenue_41'].values.astype(np.float64)
c41 = merged['COGS_41'].values.astype(np.float64)
r42 = merged['Revenue_42'].values.astype(np.float64)
c42 = merged['COGS_42'].values.astype(np.float64)
dates = merged['Date'].values

print('MAD v42 vs v41 (test rows):')
print(f'  MAD R: {np.mean(np.abs(r42-r41)):,.0f}')
print(f'  MAD C: {np.mean(np.abs(c42-c41)):,.0f}')

for w in [0.75, 0.8, 0.85, 0.9]:
    pred_R = w * r41 + (1 - w) * r42
    pred_C = w * c41 + (1 - w) * c42
    sR = V17M_R / pred_R.mean()
    sC = V17M_C / pred_C.mean()
    pred_R = np.clip(pred_R * sR, 0, None)
    pred_C = np.clip(pred_C * sC, 0, None)
    label = f'w{int(w*100):02d}'
    out = pd.DataFrame({'Date': dates, 'Revenue': pred_R, 'COGS': pred_C})
    path = f'diag_submissions/submission_v43_v41b_blend_{label}.csv'
    out.to_csv(path, index=False)
    print(f'  {path}: w_v41={w}  mean R={pred_R.mean():,.0f}  mean C={pred_C.mean():,.0f}')

print('Done.')
