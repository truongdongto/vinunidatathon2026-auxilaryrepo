"""Build enriched_features_v7_pattern.pkl: v6 (v3+top5) but aggressively pruned.
Drop 37 features with combined LGBM importance < 0.5% of max (mostly zero-imp holidays
and weak promo binary flags). Reduces from 138 to 101 features."""
import pandas as pd
import numpy as np

DROP = ['is_yearend','is_yearstart','is_labor','is_liberation','is_nye','is_hungking',
        'is_nyd','is_national','is_tet_day','is_blackfri','is_halloween','is_teachers',
        'is_womensday','is_valentine','is_xmas_week','is_xmas','is_yearend_sale',
        'is_month_first3','quarter','is_quarterend','n_active_promos','is_midyear_sale',
        'is_tet_window','is_spring_sale','is_fall_sale','is_rural_sale','is_monthstart',
        'is_in_any_promo','is_month_last3','is_weekend','is_promo_start','is_monthend',
        'mo_cos','is_payday_zone','month','max_discount_pct','mo_sin']

v6 = pd.read_pickle('enriched_features_v6_pattern.pkl')
print(f"v6 cols: {len(v6.columns)}")

# Verify all DROP cols exist
missing = [c for c in DROP if c not in v6.columns]
if missing:
    print(f"WARNING: not in v6: {missing}")
present_drops = [c for c in DROP if c in v6.columns]
print(f"Dropping {len(present_drops)} cols")

v7 = v6.drop(columns=present_drops)
print(f"v7 cols: {len(v7.columns)} (Date, Revenue, COGS + {len(v7.columns)-3} features)")
v7.to_pickle('enriched_features_v7_pattern.pkl')
print("✓ Saved enriched_features_v7_pattern.pkl")
