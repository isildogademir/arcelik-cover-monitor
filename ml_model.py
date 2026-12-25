"""Phase 2, supervised model: predict next month's units used per depot x part.

    python3 ml_model.py

Rules followed
  * One row per depot x part x month t; target = units issued in month t+1.
  * Features use only what is known at the end of month t (no received / closing / backorder / issued of t+1).
  * Split by time, never shuffled. Test = the last 3 target months (Aug, Sep, Oct 2026), set aside first and
    scored once at the end. Tuning uses TimeSeriesSplit over the training months only.
  * Baselines: the phase 1 rule (average of the last 3 months) and "last month's value".

Outputs: predictions.csv, model_metrics.json, _ml_dashboard.json, ml.js
"""
import itertools
import json
import os
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")   # tiny data: one thread is faster and reproducible

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer
from sklearn.model_selection import TimeSeriesSplit

from ml_common import HERE, SEED, build_ml_js, load, r

warnings.filterwarnings("ignore", category=UserWarning)

D = load()
U, CLOSE, months = D["U"], D["CLOSE"], D["months"]
nD, nP, nM = U.shape
parts, depots = D["parts"], D["depots"]
R2R = months.index("2026-08")              # right-to-repair step (month index 21)
TEST_TARGETS = list(range(nM - 3, nM))     # target months Aug, Sep, Oct 2026
FIRST_T = 5                                # need 6 months of history for the 6-month average

# ------------------------------------------------------------------ feature table
cat_of = dict(zip(parts["part_sku"], parts["appliance_category"]))
prof_of = dict(zip(parts["part_sku"], parts["failure_profile"]))
cost_of = dict(zip(parts["part_sku"], parts["unit_cost_eur"]))
size_of = dict(zip(depots["depot"], depots["base_repairs_per_month"]))

rows = []
for d in range(nD):
    for p in range(nP):
        sku, dep = D["skus"][p], D["dep_names"][d]
        for t in range(FIRST_T, nM):           # t = nM-1 is the forecast row (no target yet)
            u = U[d, p]
            w3 = slice(t - 2, t + 1)
            lines3 = D["LINES"][d, p, w3].sum()
            tgt = t + 1
            ly = tgt - 12
            rows.append({
                "d": d, "p": p, "t": t, "target_month": tgt,
                "depot": dep, "part_sku": sku,
                "u_t": u[t], "u_t1": u[t - 1], "u_t2": u[t - 2],
                "avg3": u[t - 2:t + 1].mean(), "avg6": u[t - 5:t + 1].mean(),
                "same_month_ly": u[ly] if 0 <= ly < nM else np.nan,
                "age3": D["AGESUM"][d, p, w3].sum() / lines3 if lines3 else np.nan,
                "oow3": D["OOW"][d, p, w3].sum() / lines3 if lines3 else np.nan,
                "target_moy": (int(months[0][5:]) - 1 + tgt) % 12 + 1,
                "category": cat_of[sku], "profile": prof_of[sku],
                "depot_size": size_of[dep], "unit_cost": cost_of[sku],
                "post_r2r": int(tgt >= R2R),
                "y": u[tgt] if tgt < nM else np.nan,
            })
df = pd.DataFrame(rows)
df["category"] = df["category"].astype("category")
df["profile"] = df["profile"].astype("category")

BASE_FEATURES = ["u_t", "u_t1", "u_t2", "avg3", "avg6", "age3", "oow3", "target_moy",
                 "category", "profile", "depot_size", "unit_cost", "post_r2r"]

train = df[(df["target_month"] < TEST_TARGETS[0])].copy()            # targets May 2025 .. Jul 2026
test = df[df["target_month"].isin(TEST_TARGETS)].copy()              # set aside, scored once
forecast_rows = df[df["t"] == nM - 1].copy()                         # predict Nov 2026


# ------------------------------------------------------------------ model wrapper
class NextMonthModel(BaseEstimator, RegressorMixin):
    """HistGradientBoosting on units ('direct') or on the ratio next / (3-month avg + 0.5) ('ratio')."""

    def __init__(self, mode="direct", features=None, learning_rate=0.05, max_leaf_nodes=15,
                 min_samples_leaf=40, max_iter=200, loss="poisson"):
        self.mode, self.features = mode, features
        self.learning_rate, self.max_leaf_nodes = learning_rate, max_leaf_nodes
        self.min_samples_leaf, self.max_iter, self.loss = min_samples_leaf, max_iter, loss

    def _hgb(self, loss):
        return HistGradientBoostingRegressor(
            loss=loss, learning_rate=self.learning_rate, max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf, max_iter=self.max_iter, l2_regularization=1.0,
            early_stopping=False, categorical_features="from_dtype", random_state=SEED)

    def fit(self, X, y):
        X = X[self.features]
        if self.mode == "direct":
            self.m_ = self._hgb(self.loss).fit(X, y)
        else:
            base = X["avg3"].to_numpy() + 0.5
            self.m_ = self._hgb("squared_error").fit(X, np.asarray(y) / base, sample_weight=base)
        return self

    def predict(self, X):
        X = X[self.features]
        out = self.m_.predict(X)
        if self.mode == "ratio":
            out = np.clip(out, 0, None) * (X["avg3"].to_numpy() + 0.5)
        return np.clip(out, 0, None)


def mae(y, yhat):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def wape(y, yhat):
    y = np.asarray(y)
    return float(np.sum(np.abs(y - np.asarray(yhat))) / np.sum(y))


# ------------------------------------------------------------------ tuning: TimeSeriesSplit on training months
train_months = np.array(sorted(train["target_month"].unique()))
tss = TimeSeriesSplit(n_splits=4, test_size=2)
folds = [(train_months[a], train_months[b]) for a, b in tss.split(train_months)]

grid = []
for mode, use_ly, lr, leaves, msl, iters in itertools.product(
        ["direct", "ratio"], [False, True], [0.03, 0.08], [7, 15], [30, 80], [150, 400]):
    feats = BASE_FEATURES + (["same_month_ly"] if use_ly else [])
    grid.append(dict(mode=mode, features=feats, learning_rate=lr, max_leaf_nodes=leaves,
                     min_samples_leaf=msl, max_iter=iters))

cv_rows = []
for cfg in grid:
    scores = []
    for tr_m, va_m in folds:
        tr, va = train[train["target_month"].isin(tr_m)], train[train["target_month"].isin(va_m)]
        model = NextMonthModel(**cfg).fit(tr, tr["y"])
        scores.append(mae(va["y"], model.predict(va)))
    cv_rows.append({**{k: v for k, v in cfg.items() if k != "features"},
                    "same_month_ly": "same_month_ly" in cfg["features"], "cv_mae": float(np.mean(scores))})
cv = pd.DataFrame(cv_rows).sort_values("cv_mae")

# baselines on the same validation folds
cv_base3 = np.mean([mae(train[train["target_month"].isin(v)]["y"], train[train["target_month"].isin(v)]["avg3"])
                    for _, v in folds])
cv_last = np.mean([mae(train[train["target_month"].isin(v)]["y"], train[train["target_month"].isin(v)]["u_t"])
                   for _, v in folds])
best_by_mode = cv.groupby("mode")["cv_mae"].min().to_dict()
best_ly = cv.groupby("same_month_ly")["cv_mae"].min().to_dict()
best = cv.iloc[0].to_dict()
best_cfg = dict(mode=best["mode"], learning_rate=best["learning_rate"], max_leaf_nodes=int(best["max_leaf_nodes"]),
                min_samples_leaf=int(best["min_samples_leaf"]), max_iter=int(best["max_iter"]),
                features=BASE_FEATURES + (["same_month_ly"] if best["same_month_ly"] else []))
FEATURES = best_cfg["features"]
print(f"CV (validation months {months[folds[0][1][0]]}..{months[folds[-1][1][-1]]}): "
      f"best {best_cfg['mode']}, same_month_ly={best['same_month_ly']}, MAE {best['cv_mae']:.3f} "
      f"| 3-mo avg {cv_base3:.3f} | last month {cv_last:.3f}")
print("  best direct vs ratio:", {k: round(v, 3) for k, v in best_by_mode.items()},
      "| with/without same-month-last-year:", {str(k): round(v, 3) for k, v in best_ly.items()})

# ------------------------------------------------------------------ fit on all training months, score the test ONCE
model = NextMonthModel(**best_cfg).fit(train, train["y"])
test["pred"] = model.predict(test)
test["base3"] = test["avg3"]
test["last"] = test["u_t"]
train["pred"] = model.predict(train)    # in-sample, for reference only

def scores(frame):
    return {
        "model": {"mae": r(mae(frame["y"], frame["pred"])), "wape": r(wape(frame["y"], frame["pred"]), 4)},
        "baseline_3m": {"mae": r(mae(frame["y"], frame["base3"])), "wape": r(wape(frame["y"], frame["base3"]), 4)},
        "last_month": {"mae": r(mae(frame["y"], frame["last"])), "wape": r(wape(frame["y"], frame["last"]), 4)},
        "actual_units": int(frame["y"].sum()), "pred_units": r(frame["pred"].sum(), 1),
        "base3_units": r(frame["base3"].sum(), 1), "n": int(len(frame)),
    }

overall = scores(test)
by_month = [{"month": months[m], **scores(test[test["target_month"] == m])} for m in TEST_TARGETS]
beats = overall["model"]["mae"] < overall["baseline_3m"]["mae"]
print(f"TEST (Aug-Oct 2026): model MAE {overall['model']['mae']:.3f} WAPE {overall['model']['wape']:.1%} | "
      f"3-mo avg MAE {overall['baseline_3m']['mae']:.3f} WAPE {overall['baseline_3m']['wape']:.1%} | "
      f"last month MAE {overall['last_month']['mae']:.3f} WAPE {overall['last_month']['wape']:.1%} "
      f"-> {'beats' if beats else 'does NOT beat'} the 3-month baseline")
for b in by_month:
    print(f"  {b['month']}: model {b['model']['mae']:.2f} | 3-mo {b['baseline_3m']['mae']:.2f} | last {b['last_month']['mae']:.2f}"
          f"  (actual {b['actual_units']}, model {b['pred_units']:.0f}, 3-mo {b['base3_units']:.0f})")

# ------------------------------------------------------------------ drivers: permutation importance on test
neg_mae = make_scorer(mae, greater_is_better=False)
pi = permutation_importance(model, test, test["y"], scoring=neg_mae, n_repeats=20, random_state=SEED,
                            n_jobs=1)
# permutation_importance permutes every column it is given; keep only model features
cols = list(test.columns)
imp = sorted(({"feature": f, "mae_increase": r(pi.importances_mean[cols.index(f)]),
               "std": r(pi.importances_std[cols.index(f)])} for f in FEATURES),
             key=lambda x: -x["mae_increase"])
print("top drivers:", [(i["feature"], i["mae_increase"]) for i in imp[:6]])

# ------------------------------------------------------------------ errors
test["err"] = test["pred"] - test["y"]
test["abs_err"] = test["err"].abs()
test["abs_err_base"] = (test["base3"] - test["y"]).abs()

def err_table(key, label):
    g = test.groupby(key).agg(actual=("y", "sum"), pred=("pred", "sum"), mae=("abs_err", "mean"),
                              mae_base=("abs_err_base", "mean"), bias=("err", "mean")).reset_index()
    g = g.sort_values("mae", ascending=False)
    return [{label: (months[k] if key == "target_month" else k), "actual": int(a), "pred": r(pp, 1), "mae": r(m_),
             "mae_baseline_3m": r(mb), "bias": r(b)} for k, a, pp, m_, mb, b in g.itertuples(index=False)]

by_part = err_table("part_sku", "part")
by_depot = err_table("depot", "depot")
by_tm = err_table("target_month", "month")
worst = test.sort_values("abs_err", ascending=False).head(12)
worst_rows = [{"depot": w.depot, "part": w.part_sku, "month": months[w.target_month], "actual": int(w.y),
               "pred": r(w.pred, 1), "baseline_3m": r(w.base3, 1), "error": r(w.err, 1)} for w in worst.itertuples()]
under = test[test["err"] < -0.5]
over = test[test["err"] > 0.5]
direction = {"under_n": int(len(under)), "under_units": r(-under["err"].sum(), 1),
             "over_n": int(len(over)), "over_units": r(over["err"].sum(), 1),
             "within_half_unit_n": int(len(test) - len(under) - len(over)),
             "bias_units_total": r(test["err"].sum(), 1),
             "bias_baseline_3m_total": r((test["base3"] - test["y"]).sum(), 1)}

# ------------------------------------------------------------------ flags: does the ML cover catch real shortfalls?
# At each test feature month t, a depot-part "runs out" when next month's actual use empties the shelf:
# actual units in t+1 >= closing stock at t (and > 0), i.e. without a delivery it would end the month at zero.
flag_eval = []
for t in [m - 1 for m in TEST_TARGETS]:
    f = test[test["t"] == t]
    close = CLOSE[f["d"].to_numpy(), f["p"].to_numpy(), t]
    short = (f["y"].to_numpy() >= close) & (f["y"].to_numpy() > 0)
    p1 = close < f["base3"].to_numpy()     # phase 1 Critical: cover < 1 month on the 3-month average
    ml = close < f["pred"].to_numpy()      # ML Critical: cover < 1 month on the prediction
    flag_eval.append({"to_month": months[t], "runs_out_next_month": int(short.sum()),
                      "phase1_flagged": int(p1.sum()), "phase1_hits": int((p1 & short).sum()),
                      "phase1_false_alarms": int((p1 & ~short).sum()),
                      "ml_flagged": int(ml.sum()), "ml_hits": int((ml & short).sum()),
                      "ml_false_alarms": int((ml & ~short).sum()),
                      "ml_only_hits": int((ml & ~p1 & short).sum()), "phase1_only_hits": int((p1 & ~ml & short).sum())})
fe_tot = {k: sum(x[k] for x in flag_eval) for k in flag_eval[0] if k != "to_month"}
print("flag check (Jul-Sep 2026 stock vs next-month actual):", fe_tot)

# example where the ML flag caught a real shortfall the phase 1 rule missed
cands = []
for t in [m - 1 for m in TEST_TARGETS]:
    f = test[test["t"] == t]
    for w in f.itertuples():
        c = CLOSE[w.d, w.p, t]
        if c < w.pred and c >= w.base3 and w.y >= c and w.y > 0:
            cands.append({"to_month": months[t], "depot": w.depot, "part": w.part_sku,
                          "part_name": parts.loc[w.p, "part_name"], "closing": int(c),
                          "avg3": r(w.base3, 2), "pred": r(w.pred, 2), "actual_next": int(w.y),
                          "cover_phase1": r(c / w.base3, 2), "cover_ml": r(c / w.pred, 2),
                          "gap": r(w.y - c, 1)})
cands.sort(key=lambda x: (-x["cover_phase1"], -x["gap"]))
print("ML-only catches:", len(cands), "| best example:", cands[0] if cands else None)

# ------------------------------------------------------------------ final model: all targets up to Oct 2026, forecast Nov 2026
full = df[df["y"].notna()]
final = NextMonthModel(**best_cfg).fit(full, full["y"])
forecast_rows["pred"] = final.predict(forecast_rows)
print(f"Nov 2026 forecast: {forecast_rows['pred'].sum():.0f} units (Oct 2026 actual {U[:, :, -1].sum():.0f}, "
      f"3-mo avg {forecast_rows['avg3'].sum():.0f})")

# ------------------------------------------------------------------ write outputs
out = []
for frame, split in ((train, "train"), (test, "test")):
    for w in frame.itertuples():
        out.append({"depot": w.depot, "part": w.part_sku, "month": months[w.target_month], "actual": int(w.y),
                    "baseline_3m": round(w.avg3, 3), "last_month": int(w.u_t), "predicted": round(w.pred, 3),
                    "is_test": int(split == "test"), "split": split})
for w in forecast_rows.itertuples():
    out.append({"depot": w.depot, "part": w.part_sku, "month": "2026-11", "actual": "",
                "baseline_3m": round(w.avg3, 3), "last_month": int(w.u_t), "predicted": round(w.pred, 3),
                "is_test": 0, "split": "next_month_forecast"})
pd.DataFrame(out).sort_values(["split", "depot", "part", "month"]).to_csv(HERE / "predictions.csv", index=False)

metrics = {
    "target": "units issued per depot x part in month t+1",
    "test_months": [months[m] for m in TEST_TARGETS],
    "train_target_months": [months[int(train_months[0])], months[int(train_months[-1])]],
    "n_train_rows": int(len(train)), "n_test_rows": int(len(test)),
    "features": FEATURES,
    "chosen": {k: (v if not isinstance(v, (np.integer, np.floating)) else v.item())
               for k, v in best_cfg.items() if k != "features"},
    "chosen_uses_same_month_ly": bool(best["same_month_ly"]),
    "cv": {"validation_months": [months[int(v)] for _, vs in folds for v in vs],
           "best_mae": r(best["cv_mae"]), "baseline_3m_mae": r(cv_base3), "last_month_mae": r(cv_last),
           "best_by_mode": {k: r(v) for k, v in best_by_mode.items()},
           "best_with_same_month_ly": r(best_ly.get(True)), "best_without_same_month_ly": r(best_ly.get(False)),
           "n_configs": len(grid)},
    "test": {"overall": overall, "by_month": by_month, "beats_baseline_3m": bool(beats)},
    "importance": imp,
    "errors": {"by_part": by_part, "by_depot": by_depot, "by_month": by_tm, "worst": worst_rows,
               "direction": direction},
    "flag_check": {"by_month": flag_eval, "total": fe_tot, "ml_only_examples": cands[:5]},
    "forecast": {"month": "2026-11", "total_pred": r(forecast_rows["pred"].sum(), 1),
                 "total_avg3": r(forecast_rows["avg3"].sum(), 1), "oct_actual": int(U[:, :, -1].sum())},
}
prev = HERE / "model_metrics.json"
if prev.exists():   # keep the segment block written by ml_segments.py, if any
    old = json.loads(prev.read_text(encoding="utf-8"))
    if "segments" in old:
        metrics["segments"] = old["segments"]
prev.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

# compact arrays for the dashboard: index = depot * nP + part (same order as data.js)
def arr(frame):
    a = np.full(nD * nP, np.nan)
    a[frame["d"].to_numpy() * nP + frame["p"].to_numpy()] = frame["pred"].to_numpy()
    return [r(x, 2) for x in a]

dash = {
    # predicted use for the month AFTER each "To" month: held-out predictions for To = Jul..Sep 2026,
    # the final model's forecast for To = Oct 2026
    "toMonths": [months[t] for t in [m - 1 for m in TEST_TARGETS] + [nM - 1]],
    "toIdx": [m - 1 for m in TEST_TARGETS] + [nM - 1],
    "predNext": [arr(test[test["t"] == m - 1]) for m in TEST_TARGETS] + [arr(forecast_rows)],
    "totals": {"months": months, "actual": [int(x) for x in U.sum(axis=(0, 1))],
               "pred": {months[m]: r(test[test["target_month"] == m]["pred"].sum(), 1) for m in TEST_TARGETS},
               "base3": {months[m]: r(test[test["target_month"] == m]["avg3"].sum(), 1) for m in TEST_TARGETS},
               "last": {months[m]: int(test[test["target_month"] == m]["u_t"].sum()) for m in TEST_TARGETS},
               "forecast": {"2026-11": r(forecast_rows["pred"].sum(), 1)}},
}
(HERE / "_ml_dashboard.json").write_text(json.dumps(dash, separators=(",", ":")), encoding="utf-8")
build_ml_js()
print("wrote predictions.csv, model_metrics.json, ml.js")
