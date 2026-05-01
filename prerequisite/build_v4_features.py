"""Build enriched_features_v4_pattern.pkl with 22 promo features (v3's 13 + 9 new)."""
import pandas as pd
import numpy as np
import time

prom = pd.read_csv('promotions.csv', parse_dates=['start_date','end_date'])

def classify_promo(name):
    n = name.lower()
    if 'spring sale' in n: return 'spring'
    if 'mid-year' in n or 'midyear' in n: return 'midyear'
    if 'fall launch' in n: return 'fall'
    if 'year-end' in n or 'yearend' in n: return 'yearend'
    if 'rural special' in n: return 'rural'
    if 'urban blowout' in n: return 'urban'
    return 'other'
prom['ptype'] = prom['promo_name'].apply(classify_promo)

def effective_discount(row):
    if row['promo_type']=='percentage':
        return row['discount_value']
    else:
        return 5.0  # treat fixed urban (50 VND) as nominal 5% effective
prom['eff_disc_pct'] = prom.apply(effective_discount, axis=1)

# Project 2023-2024 with PATTERN strategy (verified best)
patterns = {
    'spring':  ('03-18', '04-17', 12.0, 'percentage', 0),
    'midyear': ('06-23', '07-22', 18.0, 'percentage', 0),
    'fall':    ('08-30', '10-01', 10.0, 'percentage', 0),
    'yearend': ('11-18', '01-02', 20.0, 'percentage', 50000),
    'rural':   ('01-30', '03-01', 15.0, 'percentage', 0),
    'urban':   ('07-30', '09-02', 50.0, 'fixed',      150000),
}
def make_synthetic_promo(year, ptype, pid):
    s_md, e_md, dval, dtype, mov = patterns[ptype]
    s = pd.Timestamp(f'{year}-{s_md}')
    e = pd.Timestamp(f'{year+1}-{e_md}') if ptype=='yearend' else pd.Timestamp(f'{year}-{e_md}')
    eff = dval if dtype=='percentage' else 5.0
    return {
        'promo_id': f'PROMO-PROJ-{pid}', 'promo_name': f'{ptype.title()} Sale {year}',
        'promo_type': dtype, 'discount_value': dval,
        'start_date': s, 'end_date': e,
        'applicable_category': np.nan, 'promo_channel': 'all_channels',
        'stackable_flag': 0, 'min_order_value': mov,
        'ptype': ptype, 'eff_disc_pct': eff,
    }
core_types = ['spring','midyear','fall','yearend']
extra_types = ['rural','urban']
projected = []
counter = 1
for pt in core_types:
    projected.append(make_synthetic_promo(2023, pt, counter)); counter += 1
for pt in extra_types:  # 2023 is odd → has extras
    projected.append(make_synthetic_promo(2023, pt, counter)); counter += 1
for pt in core_types:
    projected.append(make_synthetic_promo(2024, pt, counter)); counter += 1
prom_full = pd.concat([prom, pd.DataFrame(projected)], ignore_index=True)

# ============ Build v4 features ============
def build_promo_features_v4(promo_df, date_index):
    feats = pd.DataFrame(index=date_index)
    feats.index.name = 'Date'
    # v3 (13 features)
    cols = ['is_in_any_promo','n_active_promos','max_discount_pct',
            'days_into_promo','days_until_promo_ends']
    for c in cols: feats[c] = 0.0
    for ptype in ['spring','midyear','fall','yearend','rural','urban']:
        feats[f'is_{ptype}_sale'] = 0
    feats['is_promo_start'] = 0
    feats['days_since_last_promo'] = 999.0
    # v4 NEW (9 features)
    feats['promo_phase_early'] = 0   # days 1-5
    feats['promo_phase_mid']   = 0   # days 6 to 5-from-end
    feats['promo_phase_late']  = 0   # last 5 days
    feats['promo_progress_pct'] = 0.0  # 0-1 position within promo
    feats['is_promo_weekend']  = 0   # in promo AND weekend
    feats['is_promo_payday']   = 0   # in promo AND payday (25-28)
    feats['n_promo_days_last_30'] = 0
    feats['n_promo_days_last_7']  = 0
    feats['cum_disc_intensity_30d'] = 0.0  # sum of eff_disc_pct over last 30 days

    dates_arr = pd.DatetimeIndex(date_index)
    is_weekend_arr = (dates_arr.dayofweek >= 5).astype(int)
    is_payday_arr  = ((dates_arr.day >= 25) & (dates_arr.day <= 28)).astype(int)

    daily_in_promo = []  # (idx → 1 if in promo)
    daily_disc_intensity = []  # (idx → sum eff_disc_pct of all active)

    for di, d in enumerate(dates_arr):
        active = promo_df[(promo_df['start_date'] <= d) & (promo_df['end_date'] >= d)]
        if len(active) > 0:
            n = len(active)
            feats.iloc[di, feats.columns.get_loc('is_in_any_promo')] = 1
            feats.iloc[di, feats.columns.get_loc('n_active_promos')] = n
            pct_promos = active[active['promo_type']=='percentage']
            if len(pct_promos) > 0:
                feats.iloc[di, feats.columns.get_loc('max_discount_pct')] = pct_promos['discount_value'].max()
            into = (d - active['start_date']).dt.days + 1
            until = (active['end_date'] - d).dt.days
            duration = (active['end_date'] - active['start_date']).dt.days + 1
            into_max = into.max()
            until_max = until.max()
            feats.iloc[di, feats.columns.get_loc('days_into_promo')] = into_max
            feats.iloc[di, feats.columns.get_loc('days_until_promo_ends')] = until_max
            if (into <= 3).any():
                feats.iloc[di, feats.columns.get_loc('is_promo_start')] = 1
            for ptype in active['ptype'].unique():
                if ptype != 'other':
                    feats.iloc[di, feats.columns.get_loc(f'is_{ptype}_sale')] = 1
            # Phase features (use longest promo as reference)
            longest_idx = duration.idxmax()
            promo_dur = duration.loc[longest_idx]
            promo_into = into.loc[longest_idx]
            promo_until = until.loc[longest_idx]
            if promo_into <= 5:
                feats.iloc[di, feats.columns.get_loc('promo_phase_early')] = 1
            elif promo_until <= 5:
                feats.iloc[di, feats.columns.get_loc('promo_phase_late')] = 1
            else:
                feats.iloc[di, feats.columns.get_loc('promo_phase_mid')] = 1
            feats.iloc[di, feats.columns.get_loc('promo_progress_pct')] = promo_into / max(promo_dur, 1)
            # Interaction
            if is_weekend_arr[di]:
                feats.iloc[di, feats.columns.get_loc('is_promo_weekend')] = 1
            if is_payday_arr[di]:
                feats.iloc[di, feats.columns.get_loc('is_promo_payday')] = 1
            daily_in_promo.append(1)
            daily_disc_intensity.append(active['eff_disc_pct'].sum())
        else:
            daily_in_promo.append(0)
            daily_disc_intensity.append(0.0)
        past = promo_df[promo_df['end_date'] < d]
        if len(past) > 0:
            last_end = past['end_date'].max()
            feats.iloc[di, feats.columns.get_loc('days_since_last_promo')] = (d - last_end).days

    # Rolling counts (30-day, 7-day windows)
    daily_in_promo_arr = np.array(daily_in_promo)
    daily_disc_arr = np.array(daily_disc_intensity)
    n30 = np.zeros(len(dates_arr), dtype=int)
    n7  = np.zeros(len(dates_arr), dtype=int)
    cum30 = np.zeros(len(dates_arr), dtype=float)
    for i in range(len(dates_arr)):
        lo30 = max(0, i-29)
        lo7  = max(0, i-6)
        n30[i] = daily_in_promo_arr[lo30:i+1].sum()
        n7[i]  = daily_in_promo_arr[lo7:i+1].sum()
        cum30[i] = daily_disc_arr[lo30:i+1].sum()
    feats['n_promo_days_last_30'] = n30
    feats['n_promo_days_last_7']  = n7
    feats['cum_disc_intensity_30d'] = cum30
    return feats.reset_index()

v3 = pd.read_pickle('enriched_features_v3_pattern.pkl').sort_values('Date').reset_index(drop=True)
v2 = v3[[c for c in v3.columns if c not in ('is_in_any_promo','n_active_promos','max_discount_pct',
        'days_into_promo','days_until_promo_ends','is_spring_sale','is_midyear_sale','is_fall_sale',
        'is_yearend_sale','is_rural_sale','is_urban_sale','is_promo_start','days_since_last_promo')]]
print(f"v2 base cols: {len(v2.columns)}")

date_idx = pd.DatetimeIndex(v2['Date'])
print(f"Building v4 features for {len(date_idx)} days...")
t = time.time()
feats_v4 = build_promo_features_v4(prom_full, date_idx)
print(f"Done in {time.time()-t:.1f}s, shape={feats_v4.shape}")

v4_pat = v2.merge(feats_v4, on='Date', how='left')
new_cols = [c for c in v4_pat.columns if c not in v2.columns]
print(f"\nNew cols ({len(new_cols)}): {new_cols}")
print(f"Total cols: {len(v4_pat.columns)}")
v4_pat.to_pickle('enriched_features_v4_pattern.pkl')
print("✓ Saved enriched_features_v4_pattern.pkl")

# Quick sanity check on new features
test_period = v4_pat[(v4_pat['Date']>='2023-08-01')&(v4_pat['Date']<='2023-09-05')]
print("\nTest period sanity (2023-08-01 to 2023-09-05) — Urban Blowout overlap with Fall Launch:")
print(test_period[['Date','is_in_any_promo','n_active_promos','is_urban_sale','is_fall_sale',
                   'promo_phase_early','promo_phase_mid','promo_phase_late','promo_progress_pct',
                   'n_promo_days_last_30','cum_disc_intensity_30d']].to_string(index=False))
PY