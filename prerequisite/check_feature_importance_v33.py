"""Print feature importance ranking from LGBM v33, focus on promo features."""
import numpy as np

PROMO_FEATS = {'is_in_any_promo', 'n_active_promos', 'max_discount_pct',
               'days_into_promo', 'days_until_promo_ends',
               'is_spring_sale', 'is_midyear_sale', 'is_fall_sale',
               'is_yearend_sale', 'is_rural_sale', 'is_urban_sale',
               'is_promo_start', 'days_since_last_promo'}

for variant in ['safe', 'pattern']:
    print(f"\n=== Feature importance v33_{variant} ===")
    d = np.load(f'ml_v33_{variant}_preds.npz', allow_pickle=True)
    fcols = list(d['feature_cols'])
    for tgt in ['Revenue', 'COGS']:
        imp = d[f'{tgt}_lgb_imp']
        order = np.argsort(imp)[::-1]
        # Top 30
        print(f"\n--- {tgt} (top 30) ---")
        for rank, idx in enumerate(order[:30], 1):
            mark = "  ★" if fcols[idx] in PROMO_FEATS else "   "
            print(f"  {rank:2d}. {fcols[idx]:35s} {imp[idx]:>15,.1f}{mark}")
        # Promo specifically
        print(f"\n--- {tgt} promo features rank ---")
        for fi, fname in enumerate(fcols):
            if fname in PROMO_FEATS:
                rank = (order == fi).argmax() + 1
                print(f"  rank {rank:3d}/{len(fcols)}: {fname:35s} imp={imp[fi]:,.1f}")
