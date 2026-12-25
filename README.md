# Arçelik use case 13: spare-parts demand under EU right-to-repair

- **Phase 1:** a descriptive dashboard of parts demand, stock and cover.
- **Phase 2:** two scikit-learn models feed into the same dashboard:
  - a supervised forecast of next month's units per depot × part
  - an unsupervised segmentation of the 136 depot-parts
- **Phase 3:** an AI agent in a chat panel ("Ask the agent"). It answers managers' questions with numbers it gets only by calling tools that read the data and run the phase 2 model, and shows the source of each answer.

## Open the dashboard

Double-click `ARÇELİK CASE 13.html`. It needs `data.js` (phase 1 data) and `ml.js` (phase 2 model output) in the same folder, and runs offline. Without `ml.js`, the phase 1 pages still work, and the Segments and Model pages explain how to create it.

## Run the agent (phase 3)

Live version: https://arcelik-cover-monitor.onrender.com (Render free plan; the first visit after a quiet period takes about 30 seconds to wake up).


```bash
pip3 install -r requirements.txt
cp .env.example .env          # then put your key after ANTHROPIC_API_KEY=
python3 agent_server.py       # open http://localhost:8000
python3 agent_eval.py         # the 10 test questions -> agent_test_results.md
```

- The API key stays on the server: it is read from the `ANTHROPIC_API_KEY` environment variable (or `.env`, which is in `.gitignore`). The browser never sees it.
- Optional login for the whole site: set `DASHBOARD_USER` and `DASHBOARD_PASSWORD`.
- Limits: a monthly spending limit in the Claude Console, plus `MAX_CHATS_PER_DAY` (default 300) and `MAX_CHATS_PER_IP_HOUR` (default 40) on the server.
- Opened by double-click (no server), the dashboard works as before; the chat panel explains that it needs the server.

| File | What it is |
| --- | --- |
| `agent_tools.py` | The 8 tools: `rank_parts`, `lookup_item`, `what_if` (runs the phase 2 model live), `forecast_summary`, `segments_info`, `model_accuracy`, `history`, `data_catalog`. Each returns `data` and `source`, or an error with the valid options when the question is outside the data. `python3 agent_tools.py` checks that the live model reproduces the phase 2 Nov 2026 forecast. |
| `agent_server.py` | Backend: serves the dashboard and `POST /api/chat`, runs the Claude agent loop (Claude Opus 5.5, tool use), returns the answer with its sources |
| `agent_eval.py` | 10 test questions with expected answers computed from the CSVs; writes `agent_test_results.md` / `.json` |
| `agent_test_results*.md` | Run 2 (final, 10 / 10) and run 1 (9 / 10, before the counting fix) |
| `agent_note.tex` | One-page agent note: tools, the 10 questions, where it still fails |

## Run phase 2 from scratch

```bash
pip3 install -r requirements.txt
python3 ml_model.py && python3 ml_segments.py && python3 ml_checks.py
```

- `ml_model.py` takes about 35 seconds. It tunes 64 settings × 4 time-based folds.
- `ml_segments.py` takes a few seconds.
- `ml_checks.py` rebuilds the same model (about as long as `ml_model.py`) and checks whether it finds the relationships built into the dummy data.
- Both are seeded, so reruns give the same numbers.
- Neither script changes `generate_data.py` or the phase 1 CSVs.

To rebuild the phase 1 data as well, first run `python3 generate_data.py`. It recreates the CSVs and `data.js` identically.

## Files

| File | What it is |
| --- | --- |
| `ARÇELİK CASE 13.html` | Dashboard with 6 pages: Overview, Parts & appliance age, Depot stock & cover, Parts list, **Segments**, **Model** |
| `data.js`, `repairs.csv`, `stock_monthly.csv`, `parts.csv`, `models.csv`, `depots.csv` | Phase 1 dummy data |
| `generate_data.py` | Phase 1 seeded generator (unchanged) |
| `ml_model.py` | Supervised model, which writes `predictions.csv` and `model_metrics.json` |
| `ml_segments.py` | Segmentation, which writes `segments.csv` and adds the `segments` block to `model_metrics.json` |
| `ml_checks.py` | Rule 6 check: for each relationship built into the data, compares the built-in effect, the raw data and the model's prediction when only that input changes; adds the `builtin_check` block to `model_metrics.json` |
| `ml_common.py` | Shared loading code, and the builder of `ml.js` |
| `predictions.csv` | One row per depot, part and target month. See the column list below. |
| `segments.csv` | One row per depot-part: the 6 clustering features, 12-month units and value, `segment_id`, `segment_name` |
| `model_metrics.json` | Contents:<br>• test metrics, overall and by month<br>• validation scores<br>• permutation importances<br>• error tables by part, depot and month, plus the worst misses<br>• the flag check<br>• the elbow and silhouette scan with the reason for k |
| `ml.js` | The same output in compact form (`window.ML_DATA`), loaded by the dashboard after `data.js` |
| `_ml_dashboard.json`, `_ml_segments.json` | Intermediate files that `ml.js` is built from |
| `model_note.tex` | One-page model note (A4), in the style of the phase 1 memo |
| `requirements.txt` | numpy, pandas, scikit-learn |

`predictions.csv` columns:
- `depot`, `part`, `month`
- `actual`
- `baseline_3m` (the phase 1 rule)
- `last_month`
- `predicted`
- `is_test`
- `split`: `train` (in-sample, for reference only), `test` (Aug – Oct 2026, held out) or `next_month_forecast` (Nov 2026)

## How the supervised model was built

- **Rows and target.** There is one row per depot × part × month t. The target is the units issued in t + 1. Issued units equal repair demand, even when stock ran out.
- **Features.** All are known at the end of month t:
  - units in t, t−1 and t−2
  - 3-month and 6-month averages
  - mean appliance age and out-of-warranty share of the last 3 months
  - target month of year
  - category
  - depot size
  - failure profile
  - unit cost
  - a flag for after Aug 2026
- **No leakage.** Nothing from month t + 1 is used: no receipts, closing stock, backorders or units issued.
- **Split.**
  - The data is split by time and never shuffled.
  - The test months are Aug, Sep and Oct 2026 (408 rows). They were set aside first and scored once.
  - Tuning used `TimeSeriesSplit` inside the training months only: 4 folds of 2 months each, Dec 2025 – Jul 2026.
- **Model.**
  - The model is `HistGradientBoostingRegressor`.
  - Predicting units directly (Poisson loss) scored 2.04 on validation, against 2.05 for predicting the ratio of next month to the 3-month average. The direct version was kept.
  - "Same month last year" did not help on validation, so it was left out.

**Test result**, Aug – Oct 2026. MAE is in units per depot-part and month.

| | MAE | WAPE |
| --- | --- | --- |
| **Model** | **2.11** | **32.5%** |
| 3-month average (phase 1 rule) | 2.34 | 36.1% |
| Last month's value | 2.64 | 40.8% |

- The model beats the phase 1 rule in each test month: Aug 2.07 vs 2.19, Sep 1.95 vs 2.48, Oct 2.31 vs 2.34.
- The right-to-repair step starts in the test months, so the tested model never saw it. It under-predicts Oct 2026 in total: 777 units against 975 actual.
- The final model is refit on all months up to Oct 2026 and forecasts Nov 2026.

**Flags.** ML cover is closing stock ÷ predicted next-month use. It uses the phase 1 thresholds: Critical < 1, Watch 1–2, Overstock > 12.

Across Jul – Sep 2026 month ends, 72 depot-parts had their whole shelf used the following month:

| Flag | Shelves correctly flagged | False alarms |
| --- | --- | --- |
| ML flag | 40 | 7 |
| Phase 1 rule | 41 | 8 |

So the model is a better forecast but not a much better alarm.

## Segments (k = 4)

- **Choosing k.** Silhouette is highest at k = 2, but that split only separates slow movers from fast ones. k = 4 is a local silhouette peak, the elbow flattens there, and the four groups need four different stocking actions.
- **The segments:**
  - Core wear parts (54)
  - High-volume young-fleet parts (48)
  - Rising, irregular parts (20)
  - Slow parts for old appliances (14)
- **Profiles and actions.** Each segment's profile and stocking action is on the dashboard's Segments page and in `model_metrics.json`.

## Patterns built into the dummy data (from `generate_data.py`)

- Wear parts rise with appliance age, late parts (bearings, compressor) appear at high age, and control boards fail young.
- Fridges are +28% in Jun–Aug and washers +8% in Dec–Feb.
- Volume grows slowly. From Aug 2026 (month index 21), volume and the out-of-warranty share step up because of right-to-repair.
- The GDW 4310 has 4× the normal rate of dishwasher control-board failures.
- Depot size drives volume.
- Supply shortfalls from 2026 affect stock, not demand.
