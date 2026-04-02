# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**Always read this file at the start of every session before doing anything else. Always update this file after completing any significant change.**

---

## Project Goal

This is a final-year capstone research project building a physics-informed transformer model for financial time series forecasting. The central thesis is that features derived from statistical physics — measuring memory, tail behavior, multifractality, anomalous diffusion, and jump dynamics — provide predictive signal for next-day stock log returns that complements or outperforms classical technical indicators. The project must produce research-paper-grade results, meaning rigorous train/validation/test splits, consistent evaluation across all models, and statistical significance testing.

---

## Physics Features

These five features are the theoretical core of the project. Each is computed as a rolling estimate over a sliding window of historical returns or prices.

| Feature | Column | Window | What it measures | Why it matters |
|---|---|---|---|---|
| Hurst Exponent | `hurst` | 1000 days | Long-range memory and persistence in the price series (H > 0.5 = trending, H < 0.5 = mean-reverting) | Captures whether past momentum persists — directly relevant to return predictability |
| Hill Tail Exponent | `hill_alpha` | 1000 days | Heaviness of the tail of the return distribution (lower α = heavier tails = more extreme events) | Quantifies extreme event risk; financial returns are known to follow power-law tails |
| MF-DFA Width | `mfdfa_width` | 1500 days | Multifractal scaling complexity — how heterogeneous the scaling behavior is across magnitudes | Captures market regime complexity; markets near crashes show increased multifractality |
| MSD Diffusion Exponent | `msd_beta` | 1000 days | Slope of log MSD vs log lag — measures anomalous diffusion (β < 1 = subdiffusive, β > 1 = superdiffusive) | Distinguishes random walk from persistent/antipersistent price dynamics |
| Jump Intensity | `jump_intensity` | 250 days | Fraction of returns exceeding k=4 standard deviations — frequency of discontinuous price jumps | Captures tail event clustering; jump-diffusion behavior is central to risk modeling |

The model also computes two derived volatility proxies placed in `physics_cols` for training:
- `garch_sigma` — GARCH(1,1) conditional volatility (window=500), also used as a baseline
- `heston_sigma` — EWMA mean-reverting variance proxy (λ=0.94)
- `levy_sigma` — tail-adjusted volatility: `garch_sigma^(1/hill_alpha)`

**Note:** `physics_cols` used in training currently has 8 dimensions (5 core physics + garch_sigma + heston_sigma + levy_sigma). This should be documented clearly in any paper.

---

## Model Architecture (current state in code.py)

All four models are encoder-only transformers with a linear regression head. No positional encoding is used. All use `nn.TransformerEncoderLayer(batch_first=True)`.

**Input format:** Sliding windows of length `SEQ_LEN=128` trading days. Target is the log return at position `i+SEQ_LEN`, scaled by ×100.

### TechnicalTransformer (`tech_dim=4`, `d_model=64`, `n_heads=2`, `n_layers=2`)
- Input: `[B, 128, 4]` — sma_10, ema_10, rsi_14, bb_width
- Flow: Linear(4→64) → TransformerEncoder(2 layers) → last token → Linear(64→1)
- Loss: MSE

### PhysicsTransformer (`phys_dim=8`, `d_model=64`, `n_heads=2`, `n_layers=2`)
- Input: `[B, 128, 8]` — 8 physics columns
- Flow: Linear(8→64) → TransformerEncoder(2 layers) → last token → Linear(64→1)
- Loss: MSE + 0.1 × mean_penalty

### PhysicsTransformer with Tail Penalty (same architecture as above)
- **Known bug:** `tail_weighted_mse` is defined at line 994 but is NOT used in the training loop (lines 1288–1326). The loop uses the identical MSE + mean_penalty loss as standard PhysicsTransformer. This must be fixed.

### HybridTransformer (`tech_dim=4`, `phys_dim=8`, `d_model=32`, `n_heads=1`, `n_layers=1`)
- Input: two streams `[B, 128, 4]` and `[B, 128, 8]`
- Flow: Linear(4→32) + Linear(8→32) [additive fusion] → TransformerEncoder(1 layer) → last token → Linear(32→1)
- Loss: Huber (delta=1.0)
- This is the only model for which predictions are collected and visualized

---

## Comparison Models Required (not yet implemented)

The paper requires rigorous comparison against:

**Statistical baselines:**
- ARIMA / ARIMA-GARCH (rolling, fitted on train window, forecasted on test)
- Naive persistence baseline (predict yesterday's return)

**Deep learning transformers:**
- Informer (sparse attention for long sequences)
- Autoformer (decomposition-based)
- PatchTST (patch-based tokenization)

All comparison models must use **identical** data splits, feature scaling, sequence length, and evaluation metrics as the physics transformer.

---

## Evaluation Protocol

All models must be evaluated on a **held-out test set** (currently missing). The required split is:

```
Train: 2010–2019  (chronological)
Val:   2020–2021  (hyperparameter selection / early stopping)
Test:  2022–2024  (final evaluation — never touched during training)
```

Required metrics (all computed on the test set only):
- **MAE** — Mean Absolute Error
- **RMSE** — Root Mean Squared Error
- **MAPE** — Mean Absolute Percentage Error
- **Directional Accuracy** — fraction of correct sign predictions
- **Diebold-Mariano test** — statistical significance of forecast superiority vs each baseline

All metrics must be computed in a single shared evaluation function to guarantee consistency.

---

## Data Pipeline

```
Yahoo Finance (yfinance)          FRED (pandas_datareader)
        ↓                                  ↓
  OHLCV daily (AAPL,                Macro series: CPI,
  ^GSPC, ^IXIC, sector ETFs)        Fed Funds, Unemployment,
        ↓                           GDP, VIX (not yet used)
  data/raw/market/                        ↓
  (partitioned by ticker+year)       data/raw/macro/
        ↓                            (partitioned by year)
  Preprocessing:
  - Adjusted Close for returns
  - Business-day reindex + forward-fill prices
  - Log returns
  - Winsorized returns (1% tails) → log_return_wins
  - Raw returns preserved → log_return_raw
        ↓
  Physics feature extraction (rolling windows):
  hurst, hill_alpha, mfdfa_width, garch_sigma,
  jump_intensity, msd_beta → data/features/physics/
        ↓
  Baseline features:
  garch_sigma, heston_sigma, levy_sigma → data/features/baseline/
        ↓
  Technical indicators:
  sma_10, ema_10, rsi_14, bb_width
        ↓
  StandardScaler normalization (*** BUG: currently fit on full df ***)
        ↓
  Sliding windows (SEQ_LEN=128), chronological 80/20 split
        ↓
  TimeSeriesDataset → DataLoader (BATCH_SIZE=128, shuffle=False)
        ↓
  Model training → validation loss per epoch
```

---

## Current State of the Project

### Fully implemented
- Data acquisition: AAPL OHLCV from Yahoo Finance (2010–2024), market indices (^GSPC, ^IXIC)
- Preprocessing pipeline: adj close, calendar alignment, log returns, winsorization
- All 5 physics feature computations (rolling Hurst, Hill, MF-DFA, GARCH, Jump, MSD)
- GARCH/Heston/Levy baseline volatility proxies
- Technical indicators (SMA, EMA, RSI, Bollinger)
- All 4 transformer model class definitions
- Training loops for all 4 models (10 epochs)
- Basic visualization for Hybrid model (training curve, scatter plot, price reconstruction)

### Partially implemented
- EDA (Step 2): done for ^GSPC only; not for AAPL or other tickers
- Feature store saving: physics and baseline features saved to parquet; no code to reload them for training (training reads from in-memory `df`)
- Evaluation: only Pearson correlation computed, and only for Hybrid model

### Missing / not implemented
- Held-out test set (only train/val exists)
- Any comparison models (ARIMA, Informer, Autoformer, PatchTST)
- Proper evaluation metrics (MAE, RMSE, MAPE, directional accuracy)
- Diebold-Mariano significance test
- Multi-ticker generalization (only AAPL trained)
- Macro data integration (function defined, never called)
- Model checkpointing / saving
- Hyperparameter search / early stopping

---

## Known Issues and TODOs (Prioritized)

### Critical (must fix for research validity)
1. **No test set** — The 80/20 split produces train+val only. A separate held-out 2022–2024 test set is required. All reported results must come from this set.
2. **Data leakage in StandardScaler** — `scaler.fit_transform` is applied to full `df` at line 1071 before the train/val split. The scaler must be fit on training data only, then applied to val/test.
3. **PhysicsTransformer+Tail does not use tail loss** — `tail_weighted_mse` (line 994) is defined but the training loop at lines 1296–1326 uses `mse + 0.1 * mean_penalty`, same as standard Physics. The tail-weighted loss must be wired in.
4. **No comparison models** — Paper cannot claim superiority without ARIMA and at least one competing transformer (PatchTST recommended as strongest baseline).

### High priority (needed for paper quality)
5. **Evaluation only for Hybrid model** — TechnicalTransformer, PhysicsTransformer, and Physics+Tail models have no post-training prediction collection or metric computation. All models need a shared evaluation function.
6. **Missing metrics** — MAE, RMSE, MAPE, directional accuracy, and Diebold-Mariano test are all absent.
7. **Model variables overwritten** — Each model is assigned to `model`, discarding previous models. Trained models must be saved (at minimum `torch.save`) to compare them.

### Medium priority (code quality / correctness)
8. **mfdfa_width is not true MF-DFA** — The implementation computes a single linear DFA scaling slope, not the width of the multifractal singularity spectrum f(α). True MF-DFA requires computing fluctuation functions for multiple q-order moments.
9. **Sector ETF download loop never runs** — `SECTOR_ETFS` dict is defined but only `MARKET_INDICES` is iterated in the download loop.
10. **Macro data never used** — `download_and_store_macro` function is defined but never called.
11. **No positional encoding** — Transformer encoder receives no positional information. For long sequences (128 steps), this may degrade temporal ordering signal.
12. **df_clean / scaler inconsistency** — `df_clean` is built via `dropna()` from `df`, but `scaler.fit_transform` is applied to `df` (which still has NaN rows). Features in `df_clean` come from the pre-scaled `df`. The order of operations is ambiguous.

### Low priority
13. First AAPL download at line 42 uses `start="2004-01-01"` — inconsistent with the rest of the project which uses `"2010-01-01"`.
14. Visualizations only exist for the Hybrid model. Training curves for other models should be plotted and compared.
15. Comment typo at line 907: "techinal indicators" → "technical indicators".

---

## Rules for Claude Code

1. **Always read CLAUDE.md before starting any work.**
2. **Always update CLAUDE.md after completing any significant change** — update "Current State", "Known Issues", and any affected sections.
3. **Never change more than one module or logical section at a time.** Complete and verify one change before starting the next.
4. **After every change, check the full project for new inconsistencies introduced** — e.g., if you fix the scaler leakage, confirm that df_clean, window construction, and DataLoader are all consistent with the new ordering.
5. **Never introduce data leakage between train and test sets.** The scaler, any rolling statistics used as features, and any normalization must be fit exclusively on training data.
6. **All baseline and comparison models must use the same splits, scaler, sequence length, and evaluation function as the physics transformer.**
7. **Always explain what you are about to change and why before making the change.**
8. **Ask for confirmation before editing any file.**
