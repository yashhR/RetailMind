# RetailMind — Slide Deck Outline
**Data Science Practicum 2 · Sai Teja Sunku · Regis University**

> 13 slides · ~12 min talk · designed to address every v1 feedback item explicitly.
> Each slide note tells you what to say (1–2 sentences) so this is paste-ready into Keynote / Google Slides / PowerPoint.

---

## Slide 1 — Title
**RetailMind: A Universal Pipeline for Retail Sales Analytics**
*Sai Teja Sunku · Practicum 2 · 2026*

*Speaker note:* "Walmart, Costco, and Rossmann have dedicated data-science teams. Independent retailers don't. RetailMind closes that gap."

---

## Slide 2 — The problem
- 99 % of US retailers have < 50 employees.
- They make pricing, ordering, and staffing decisions on gut feel — no forecasts, no anomaly alerts, no driver analysis.
- Existing tools are either enterprise-priced (~$5K/month) or single-purpose.

*Speaker note:* "The gap isn't algorithms — it's accessibility. Forecasting works; nobody has packaged it as plug-and-play for arbitrary retail data."

---

## Slide 3 — Goal & success criterion
**One pipeline that runs end-to-end on any retail sales dataset with zero code changes.**
Success = the same `pipeline.run()` call works on two deliberately incompatible datasets:
- Rossmann (store-day aggregates, 1.02 M rows, 1,115 stores)
- Walmart (order-line transactions, no store column, 8.4 K rows)

*Speaker note:* "If both work without touching the code, a third dataset — Costco, an indie grocer, a Shopify export — should too."

---

## Slide 4 — Architecture (one diagram)
```
raw → ingest → SchemaMapper → canonical schema → [EDA · features · forecast · anomaly · drivers · recommend]
                  ▲                                            ▼
                  auto-detect roles                  generates static HTML report
                  user can override
```
**The key idea:** downstream modules never see raw column names. They only read the canonical schema (`date`, `entity_id`, `sales`, …).

*Speaker note:* "Universality lives in the SchemaMapper. Everything downstream is dataset-agnostic by design."

---

## Slide 5 — Schema mapping (live demo or screenshot)
- Rossmann's `Store` → `entity_id`, `Sales` → `sales`, `Promo` → `promo` — all auto-detected.
- Walmart has no store column → mapper correctly leaves `entity_id` unassigned and the pipeline aggregates to a single `global` series.
- Confidence scores attached to every guess; user can override in the Streamlit UI.

*Speaker note:* "Auto-detection by column name + dtype + value semantics. Falls back gracefully when fields don't exist."

---

## Slide 6 — Feature engineering *(addresses feedback #2)*
**11 helper functions in `retailmind/features.py`**, applied to canonical data:
- **Calendar:** year, month, day, dow, woy, quarter, is_weekend, is_month_start/end + sin/cos cyclical encodings.
- **Sales lags:** 1, 7, 14, 28 days.
- **Rolling stats:** mean + std over 7, 14, 28-day windows (computed on shifted target — no leakage).
- **Aux lags:** customers_lag_1 / _lag_7 — preserves traffic signal while excluding same-day leak.
- **Leakage guard:** `LEAKY_CONTEMPORANEOUS = {quantity, unit_price, discount, profit, customers}` auto-excluded from features.

*Speaker note:* "Reviewer in v1 said 'no feature engineering' — there were 10+ features. v2 documents them explicitly. The leakage guard is the non-obvious one: it forced our Rossmann R² from a leaky 0.98 down to an honest 0.96."

---

## Slide 7 — Forecasting (model + CV)
- **LightGBM regressor** (global model across entities).
- **Walk-forward CV with 3 folds** — slides validation window forward through time. (Random k-fold is wrong on time series.)
- **Baseline reported alongside:** seasonal-naïve (last 7-day cycle tiled forward).
- **Metrics:** RMSE, MAE, MAPE, SMAPE per fold.

Sample result (Rossmann top-50 stores, 28-day horizon):
| Metric | LightGBM | Seasonal-naïve |
|---|---|---|
| SMAPE | 33 % | 47 % |

*Speaker note:* "Always report against a baseline. A model without one is uninterpretable."

---

## Slide 8 — Hyperparameter tuning *(addresses feedback #3)*
**`retailmind/tuning.py` — grid search with the same walk-forward CV.**
| Parameter | Values | Rationale |
|---|---|---|
| n_estimators | 200 / 400 / 800 | capacity vs overfit |
| learning_rate | 0.05 / 0.1 | LightGBM standard vs faster |
| num_leaves | 31 / 63 / 127 | tree complexity |
| min_data_in_leaf | 20 / 50 | regularisation on noisy days |

12 combos × 3 folds = 36 fits. Best params + full trial table reported.

*Speaker note:* "Reviewer said hyperparameters weren't documented. They are now — values, rationale, search method, and the resulting selection."

---

## Slide 9 — Anomaly detection
Three independent detectors combined:
- **IsolationForest** — multivariate, catches subtle joint anomalies.
- **STL residual z-score** — handles seasonality before flagging.
- **IQR rule** — robust per-entity baseline.

Every flagged row carries a `reason` string and a `method` tag.

*Example:* `Rossmann store 523, 2013-05-20: STL residual z=-7.2 (seasonally adjusted, expected≈21679)`

*Speaker note:* "Anomalies without explanations are just noise. Every alert is actionable."

---

## Slide 10 — Driver analysis & order recommendations
**Drivers:** LightGBM feature importance with direction sign (↑ / ↓ / ≈). Top Rossmann drivers: `is_open`, `sales_lag_14`, `sales_lag_1`, `promo`, `sales_rmean_14`.
**Recommendations:** classic reorder-point with safety stock — `ROP = mean_demand × lead_time + z(SL) × std × √lead_time`. User picks service level and lead time in the UI.

*Speaker note:* "Tactical output — the small retailer doesn't need a forecast, they need to know how much to order."

---

## Slide 11 — Live demo *(addresses feedback #5 & deployment)*
**Three ways to interact:**
1. **Static report (GitHub Pages):** [https://&lt;you&gt;.github.io/retailmind/](#) — pre-rendered HTML with all results.
2. **Streamlit app (Streamlit Cloud):** upload your own CSV, get the full report in 2 minutes.
3. **Natural-language Q&A** — built into the app, works offline with no API key. Optional Groq mode for richer answers.

*Speaker note:* "v1's Groq chatbot needed reviewers to paste their own API key. v2's assistant uses pipeline outputs directly — always returns an answer."

---

## Slide 12 — Validation: how I prove universality
**`pytest tests/test_universal.py`** — same 7 assertions parametrized across both datasets. All 14 tests pass.
Drop a third dataset into the test config → it must pass the same assertions, no new code allowed.

*Speaker note:* "This is the test that would actually catch a regression if I broke universality."

---

## Slide 13 — Limitations & honest reporting
- Walmart honest R² is 0.054 (was 0.85 with leakage). Small, globally-aggregated transactional data is hard. Reporting this *is* the point.
- Recursive multi-step forecasts compound error — for horizons > 60 days, retrain on direct multi-step instead.
- Schema mapper handles English column names well; other languages need a translation pass.
- Recommendations assume constant lead time + Normal demand — true for stable categories, less so for fashion / fresh.

*Speaker note:* "An honest pipeline punishes you for leakage instead of hiding it. That's how we know the 0.96 Rossmann R² is real."

---

## (Optional) Slide 14 — What changed from v1
| Feedback | v2 response |
|---|---|
| Dataset outdated | Same datasets — but the pipeline is dataset-agnostic; demo a 2025 dataset live. |
| No feature engineering | Section 6 above — 11 helpers, leakage guard. |
| Hyperparameters not mentioned | Section 8 — full grid + rationale. |
| Slides need work | This deck. |
| Chatbot not implemented | Offline assistant in Section 11, no API key required. |
| Single notebook | Now: package (10 modules) + Streamlit app + demo notebook + pytest suite + static report. |
