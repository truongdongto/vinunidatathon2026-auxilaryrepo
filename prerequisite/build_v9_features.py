"""Build enriched_features_v9_pattern.pkl: v8 + 4 features (refund_sum, pct_orders_west × lag365/roll90).
Projection for Date > 2022-12-31: DOY climatology from 2020-2022 (same as build_v5_features)."""
import os
os.environ['OMP_NUM_THREADS'] = '3'
import pandas as pd
import numpy as np

RAW_END = pd.Timestamp('2022-12-31')

print("Loading returns, orders, geography...")
returns = pd.read_csv('returns.csv', parse_dates=['return_date'],
                      usecols=['return_date', 'refund_amount'])
refund_daily = returns.groupby('return_date')['refund_amount'].sum().rename('refund_sum').reset_index()
refund_daily = refund_daily.rename(columns={'return_date': 'Date'})

orders = pd.read_csv('orders.csv', usecols=['order_date', 'zip'], parse_dates=['order_date'])
geo = pd.read_csv('geography.csv', usecols=['zip', 'region'])
og = orders.merge(geo, on='zip', how='left')
og['is_west'] = (og['region'] == 'West').astype(float)
west_daily = og.groupby('order_date')['is_west'].mean().rename('pct_orders_west').reset_index()
west_daily = west_daily.rename(columns={'order_date': 'Date'})

v8 = pd.read_pickle('enriched_features_v8_pattern.pkl').sort_values('Date').reset_index(drop=True)
all_dates = pd.DatetimeIndex(v8['Date'].unique())
template = pd.DataFrame({'Date': all_dates})

df = template.merge(refund_daily, on='Date', how='left').merge(west_daily, on='Date', how='left')
df['refund_sum'] = df['refund_sum'].fillna(0.0)
df['pct_orders_west'] = df['pct_orders_west'].fillna(0.0)

agg_cols = ['refund_sum', 'pct_orders_west']
df = df.sort_values('Date').reset_index(drop=True)
df['doy'] = df['Date'].dt.dayofyear
clim_src = df[(df['Date'] >= '2020-01-01') & (df['Date'] <= RAW_END)]
doy_means = clim_src.groupby('doy')[agg_cols].mean()
mask_future = df['Date'] > RAW_END
for c in agg_cols:
    df.loc[mask_future, c] = df.loc[mask_future, 'doy'].map(doy_means[c]).values
df = df.drop(columns=['doy'])

out = df[['Date']].copy()
for c in agg_cols:
    s = df[c]
    out[f'{c}_lag365'] = s.shift(365)
    out[f'{c}_roll90'] = s.shift(1).rolling(90, min_periods=1).mean()

for c in out.columns:
    if c != 'Date' and out[c].isna().any():
        out[c] = out[c].bfill().fillna(0)

new_cols = [c for c in out.columns if c != 'Date']
print(f"New v9 columns ({len(new_cols)}): {new_cols}")
for c in new_cols:
    print(f"  {c}: mean={out[c].mean():.4f}  std={out[c].std():.4f}")

v9 = v8.merge(out, on='Date', how='left')
added = [c for c in v9.columns if c not in v8.columns]
print(f"\nv8 cols: {len(v8.columns)} → v9 cols: {len(v9.columns)} (added {len(added)})")
v9.to_pickle('enriched_features_v9_pattern.pkl')
print("✓ Saved enriched_features_v9_pattern.pkl")
