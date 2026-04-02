# Physics-Informed Transformer for Financial Forecasting

Capstone research project. Predicts next-day stock log returns using transformer models conditioned on physics-derived features extracted from financial time series.

---

## Changelog

### Fix 1 — Date-based Train / Val / Test Split
**Problem:** A naive 80/20 index split was used. No held-out test set existed; the "validation" set was also used as the final reported set.

**Change:** Replaced with a hard date-based split:
- Train: 2010–2019
- Val: 2020–2021
- Test: 2022–2024 (held-out, never seen during training or hyperparameter selection)

`window_dates` and `window_prices` are now collected during window construction. Masks are computed with `np.where` and applied to all tensors uniformly. A `test_loader` is created alongside `train_loader` and `val_loader`.

---

### Fix 2 — StandardScaler Data Leakage
**Problem:** `scaler.fit_transform` was called on the full `df` before `df_clean` was created. As a result: (a) the scaler had no effect on the actual training data (which came from `df_clean`), and (b) test-set statistics leaked into the scaler fit.

**Change:** Scaler is now fit exclusively on `df_clean` rows where `Date < 2020-01-01` (the training period), then `transform` is applied to all rows of `df_clean`. The old `scaler.fit_transform(df[...])` call is removed.

---

### Fix 3 — Physics+Tail Loss Was Broken
**Problem:** `tail_weighted_mse` was defined but never called. The Physics+Tail training loop used the same `MSE + mean_penalty` loss as the standard PhysicsTransformer, making the two models identical.

**Change:** The Physics+Tail training and validation loops now call `tail_weighted_mse(preds, y_b, q=0.9, lam=2.0)`. `lam=2.0` gives 2× weight to extreme return events (top 10% by absolute magnitude).

---

### Fix 4 — Vol-Normalised Training Target
**Problem:** Models trained on raw log returns (heteroskedastic). Calm-period noise and crisis-period signal had the same scale, making learning difficult. The `×100` scaling was a workaround with no principled justification.

**Change:** Training target switched to `target_adj = log_return_raw / rolling_vol` (60-day rolling std). `rolling_vol` and `target_adj` are now computed on `df_clean` (not `df`) so they align with the window construction. The `y × 100` rescaling is removed. Price reconstruction in the visualisation now multiplies predicted normalised returns back by `rolling_vol` to recover actual return scale.

---

### Fix 5 — Positional Encoding Added to All Transformers
**Problem:** All transformer models processed sequences with no positional information — attention was position-invariant, losing temporal ordering signal across the 128-step window.

**Change:** A `PositionalEncoding` class (sinusoidal, standard Vaswani et al. formulation) is added before the model definitions. All four models (`TechnicalTransformer`, `PhysicsTransformer`, `HybridTransformer`) now apply `self.pos_enc` after `input_proj` and before the encoder.

---

### Fix 6 — Shared Evaluation Function
**Problem:** The only metric computed was Pearson correlation, and only for the Hybrid model. No MAE, RMSE, MAPE, or directional accuracy existed. Each model had no post-training evaluation.

**Change:** `evaluate(y_true, y_pred, model_name)` computes MAE, RMSE, MAPE, and Directional Accuracy consistently. `collect_test_preds(model, loader, model_type)` collects predictions from `test_loader` for any model type (`"tech"`, `"phys"`, `"hybrid"`). Both functions are defined once and reused across all models.

---

### Fix 7 — Stratified Evaluation (Calm vs Crisis Days)
**Problem:** Aggregate metrics obscure the physics transformer's key advantage, which is in high-volatility regimes where GARCH-based and technical models degrade.

**Change:** `evaluate_stratified(y_true, y_pred, vol_series, model_name)` splits the test set by median rolling volatility and reports directional accuracy separately for calm and crisis days. This is the primary metric supporting the paper's central claim.

---

### Fix 8 — ARIMA Baseline
**Problem:** No statistical baseline existed. The paper cannot claim superiority over traditional forecasting methods without one.

**Change:** `arima_rolling_forecast(series_train, series_test)` performs a rolling one-step-ahead forecast using `auto_arima` (stepwise, max order ARIMA(2,0,2)). Trained on the full 2010–2021 period, forecasts the 2022–2024 test period. Evaluated with the same `evaluate()` function as all transformer models. Uses the vol-normalised `target_adj` series for a fair comparison.

---

## Data

```
data/
├── raw/
│   ├── market/    # OHLCV partitioned by ticker + year
│   └── macro/     # CPI, Fed Funds, Unemployment, GDP, VIX
└── features/
    ├── physics/   # Hurst, Hill, MF-DFA, GARCH, Jump, MSD
    └── baseline/  # GARCH sigma, Heston sigma, Levy sigma
```

## Physics Features

| Feature | What it measures |
|---|---|
| Hurst Exponent | Long-range memory / persistence (H > 0.5 = trending) |
| Hill Tail Exponent | Power-law tail heaviness — extreme event risk |
| MF-DFA Width | Multifractal scaling complexity |
| MSD Diffusion Exponent | Anomalous diffusion (sub vs superdiffusive behaviour) |
| Jump Intensity | Frequency of discontinuous price jumps (k=4σ threshold) |

## Models

| Model | Features | Loss |
|---|---|---|
| TechnicalTransformer | SMA, EMA, RSI, Bollinger | MSE |
| PhysicsTransformer | 8 physics columns | MSE + mean penalty |
| PhysicsTransformer + Tail | 8 physics columns | tail_weighted_mse (lam=2.0) |
| HybridTransformer | Technical + Physics (additive fusion) | Huber (δ=1.0) |
| ARIMA Baseline | Vol-normalised return series | — |
