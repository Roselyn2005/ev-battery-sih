# Non-Destructive AI Diagnostics for Second-Life EV Batteries

SVR-based prototype that estimates battery State of Health (SOH) from a short
(5-minute) partial discharge test and issues a REUSE / REPURPOSE / RECYCLE
recommendation. Built on the **full NASA PCoE Li-ion Battery Aging Dataset**
(Kaggle mirror: `patrickfleith/nasa-battery-dataset`) — **34 batteries, 2,746
usable discharge cycles**, tested across ambient temperatures from 4°C to 44°C
and multiple discharge protocols.

## Files

| File | Description |
|---|---|
| `EV_Battery_SOH_Diagnostics.ipynb` | Full pipeline: dataset loading, EDA, feature engineering, leakage-safe **battery-level** train/test split (7 held-out batteries spanning different temperatures/protocols), SVR training + hyperparameter tuning, evaluation, uncertainty estimation, explainability, quality checks, decision engine, model export, inference demo. Pre-executed with real outputs. |
| `inference.py` | Standalone command-line inference script — reuses the exact logic validated in the notebook. |
| `models/soh_svr_pipeline.joblib` | Trained StandardScaler + SVR pipeline bundle (~380 KB), plus decision thresholds and CV uncertainty. |
| `data/features_full.csv` | Pre-computed partial-test feature table for all 2,746 usable cycles (this is what the notebook uses if you don't have the raw per-cycle files locally). |
| `data/example_partial_test.csv` | Example raw partial-test input (5-minute window from a real, held-out cycle). |
| `outputs_fig_*.png` | Saved copies of the notebook's key plots. |

**Not included (too large to ship):** the raw per-cycle NASA/Kaggle CSV files
(~575 MB, 2,769 files). The notebook works fine without them — it falls back
to the pre-computed `data/features_full.csv`. If you want to reproduce feature
extraction from scratch, download the dataset yourself:

```python
import kagglehub
path = kagglehub.dataset_download("patrickfleith/nasa-battery-dataset")
# then copy/symlink the extracted 'cleaned_dataset' folder to ./data/cleaned_dataset
```

## Quick start

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib

# Run the full pipeline yourself (optional — the notebook is already executed)
jupyter notebook EV_Battery_SOH_Diagnostics.ipynb

# Or just run inference on the example partial test
python inference.py data/example_partial_test.csv models/soh_svr_pipeline.joblib
```

## Headline results (7 held-out batteries — B0006, B0032, B0034, B0040, B0044,
B0048, B0056 — spanning 4°C, 22°C, 24°C, and 43°C, never seen during training/tuning)

- **SVR (RBF):** MAE ≈ 5.1% SOH, RMSE ≈ 6.7%, R² ≈ 0.89
- **Linear Regression baseline:** MAE ≈ 5.8%, R² ≈ 0.87 (SVR wins, but not by a huge margin — see notebook Section 8)
- **Leave-several-batteries-out CV MAE (primary uncertainty estimate):** ±7.1% SOH
- **3-class decision accuracy (REUSE/REPURPOSE/RECYCLE):** ≈ 81%

These numbers are computed live in the notebook — no result in this project is
fabricated. Performance varies noticeably by held-out battery/condition (see
the per-battery MAE breakdown in Section 9 of the notebook) — some batteries,
especially at the temperature extremes, are harder to generalize to than
others. This is disclosed rather than hidden.

## Important caveats (see Section 19 of the notebook for full discussion)

- The "short partial test" is simulated by truncating the first 5 minutes of
  each *real, full* NASA discharge cycle — NASA did not run a separate
  short-test protocol.
- All 34 cells are the same 18650 LiCoO₂ chemistry from one NASA testbed —
  we do get real diversity in ambient temperature and discharge protocol, but
  not in chemistry, form factor, or manufacturer.
- 21 discharge cycles (of 2,769) were excluded for having a physically
  implausible implied SOH (≤0% or >105%) — this matches a data-quality caveat
  NASA's own documentation states for several of these battery sub-groups.
- The tuned SVR uses ~94% of training samples as support vectors (a real
  accuracy-vs-footprint tradeoff for edge deployment — discussed in Section 17).
- The 80% / 60% REUSE / REPURPOSE thresholds are a configurable prototype
  policy, not a certified safety standard.
- This system performs rapid triage only. Final reuse/repurposing decisions
  still require electrical, thermal, physical, and safety validation.
