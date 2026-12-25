"""Phase 3: the tools the dashboard agent calls. Every number the agent gives comes from one of these.

The tools read only the phase 1 CSVs and the phase 2 outputs (predictions.csv, segments.csv,
model_metrics.json), and one tool runs the phase 2 model live for what-if cases. Nothing here writes a file.

Each tool returns a dict with
  data     the numbers
  source   where they come from: the files and the computation (shown under each answer in the chat panel)
or, when the question is outside the data, {"error": ..., "valid": ...} so the agent can say so instead of guessing.

    python3 agent_tools.py      runs a self-check (the live model must reproduce the phase 2 Nov 2026 forecast)
"""
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ml_common import HERE, SEED, load

# ------------------------------------------------------------------ load once
D = load()
U, CLOSE, MONTHS = D["U"], D["CLOSE"], D["months"]
nD, nP, nM = U.shape
DEPOTS, SKUS = D["dep_names"], D["skus"]
PARTS, DEPTAB, STOCK, REPAIRS = D["parts"], D["depots"], D["stock"], D["repairs"]
METRICS = json.loads((HERE / "model_metrics.json").read_text(encoding="utf-8"))
PRED = pd.read_csv(HERE / "predictions.csv")
SEG = pd.read_csv(HERE / "segments.csv")

NAME_OF = dict(zip(PARTS["part_sku"], PARTS["part_name"]))
CAT_OF = dict(zip(PARTS["part_sku"], PARTS["appliance_category"]))
PROF_OF = dict(zip(PARTS["part_sku"], PARTS["failure_profile"]))
COST_OF = dict(zip(PARTS["part_sku"], PARTS["unit_cost_eur"]))
SIZE_OF = dict(zip(DEPTAB["depot"], DEPTAB["base_repairs_per_month"]))
COUNTRY_OF = dict(zip(DEPTAB["depot"], DEPTAB["country"]))
CATEGORIES = sorted(PARTS["appliance_category"].unique())
COUNTRIES = sorted(DEPTAB["country"].unique())
SEG_NAMES = {int(s["id"]): s["name"] for s in METRICS["segments"]["summary"]}
SEG_OF = {(r.depot, r.part): (int(r.segment_id), r.segment_name) for r in SEG.itertuples()}
BACKORDER = STOCK.set_index(["depot", "part_sku", "month"])["backorder_units"].to_dict()

AS_OF_MONTHS = MONTHS[-4:]              # 2026-07 .. 2026-10: months with a held-out or final ML forecast
LATEST = MONTHS[-1]                     # 2026-10
R2R = MONTHS.index("2026-08")
THRESHOLDS = "Critical < 1 month, Watch 1-2, OK 2-12, Overstock > 12 (same as phase 1 and 2)"


def next_month(m):
    y, mo = int(m[:4]), int(m[5:])
    return f"{y + (mo == 12)}-{mo % 12 + 1:02d}"


def _err(msg, **valid):
    return {"error": msg, "valid": valid}


# ------------------------------------------------------------------ name matching (outside the data -> error)
def _plain(x):
    """Lower case without accents, so 'Poznan' matches 'Poznań'."""
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", str(x).strip().lower()) if not unicodedata.combining(c))


def _depot(name):
    if name is None or name == "":
        return None, None
    for d in DEPOTS:
        if _plain(d) == _plain(name):
            return d, None
    return None, _err(f"No depot called '{name}' in the data.", depots=DEPOTS)


def _part(q):
    """Match a SKU exactly, or a part name (optionally with a category word) to the SKUs it fits."""
    if q is None or q == "":
        return None, None
    s = str(q).strip().lower()
    for k in SKUS:
        if k.lower() == s:
            return [k], None
    hits = [k for k in SKUS if s in NAME_OF[k].lower() or NAME_OF[k].lower() in s]
    if len(hits) > 1:   # narrow by category words, e.g. "dishwasher control board"
        cat_words = {"wash": "Washing machine", "dish": "Dishwasher", "fridge": "Refrigerator",
                     "refriger": "Refrigerator", "oven": "Oven"}
        cats = {c for w, c in cat_words.items() if w in s}
        if cats:
            hits = [k for k in hits if CAT_OF[k] in cats] or hits
    if hits:
        return hits, None
    return None, _err(f"No part matching '{q}' in the data.",
                      parts=[f"{k} ({NAME_OF[k]}, {CAT_OF[k]})" for k in SKUS])


def _category(c):
    if c is None or c == "":
        return None, None
    s = str(c).strip().lower()
    for k in CATEGORIES:
        if k.lower() == s or s in k.lower() or k.lower().rstrip("s") in s:
            return k, None
    if "fridge" in s:
        return "Refrigerator", None
    return None, _err(f"No appliance category '{c}' in the data.", categories=CATEGORIES)


def _as_of(m):
    if m is None or m == "":
        return LATEST, None
    m = str(m).strip()[:7]
    if m in AS_OF_MONTHS:
        return m, None
    return None, _err(f"Forecasts exist only at the end of {', '.join(AS_OF_MONTHS)} "
                      f"(forecasting {', '.join(next_month(x) for x in AS_OF_MONTHS)}). '{m}' is outside that.",
                      as_of_months=AS_OF_MONTHS)


# ------------------------------------------------------------------ cover table per as-of month
def _status(cover, closing):
    if cover is None:
        return "No use"
    if cover < 1:
        return "Critical"
    if cover < 2:
        return "Watch"
    if cover > 12:
        return "Overstock"
    return "OK"


def _r(x, n=2):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def _cov(x):
    """Cover rounded DOWN to 2 decimals, so a cover just under 1 never shows as 1.0 next to a Critical flag."""
    return None if x is None or not np.isfinite(x) else float(np.floor(x * 100) / 100)


def cover_table(as_of=LATEST):
    """One row per depot x part at the end of month `as_of`: stock, ML forecast for the next month, both covers."""
    t = MONTHS.index(as_of)
    target = next_month(as_of)
    p = PRED[PRED["month"] == target].set_index(["depot", "part"])["predicted"].to_dict()
    rows = []
    for d, dep in enumerate(DEPOTS):
        for k, sku in enumerate(SKUS):
            closing = float(CLOSE[d, k, t])
            avg3 = float(U[d, k, t - 2:t + 1].mean())
            fc = float(p[(dep, sku)])
            cov_ml = closing / fc if fc > 0 else None
            cov_rule = closing / avg3 if avg3 > 0 else None
            sid, sname = SEG_OF[(dep, sku)]
            rows.append({
                "depot": dep, "country": COUNTRY_OF[dep], "part": sku, "part_name": NAME_OF[sku],
                "category": CAT_OF[sku], "closing_stock": int(closing),
                "forecast_next_month": _r(fc), "cover_ml_months": _cov(cov_ml),
                "flag_ml": _status(cov_ml, closing),
                "avg_use_last_3m": _r(avg3), "cover_rule_months": _cov(cov_rule),
                "flag_rule": _status(cov_rule, closing),
                "backorders": int(BACKORDER.get((dep, sku, as_of), 0)),
                "segment": sname, "segment_id": sid,
                "demand_cv_12m": _r(float(SEG.loc[(SEG.depot == dep) & (SEG.part == sku), "cv"].iloc[0]), 3),
            })
    return pd.DataFrame(rows)


_COVER = {m: cover_table(m) for m in AS_OF_MONTHS}

COVER_SOURCE = ("Closing stock: stock_monthly.csv (closing_units at the end of {m}). Forecast: predictions.csv, "
                "phase 2 gradient-boosting model's prediction for {n} ({kind}). ML cover = closing stock / forecast. "
                "Rule cover = closing stock / average units issued in the last 3 months (phase 1). "
                "Segment and demand CV: segments.csv (phase 2 KMeans, last 12 months). Flags: " + THRESHOLDS + ".")


def _cover_source(m):
    kind = "final model, refit on all months" if m == LATEST else "held-out test prediction, made without seeing that month"
    return COVER_SOURCE.format(m=m, n=next_month(m), kind=kind)


# ------------------------------------------------------------------ tool 1: ranked list
def rank_parts(as_of=None, depot=None, country=None, category=None, part=None, segment=None, flag=None,
               basis="ml", sort_by="cover", min_demand_cv=None, limit=10):
    m, e = _as_of(as_of)
    if e:
        return e
    df = _COVER[m].copy()
    filt = []
    if depot:
        dn, e = _depot(depot)
        if e:
            return e
        df = df[df.depot == dn]; filt.append(f"depot = {dn}")
    if country:
        cn = next((c for c in COUNTRIES if c.lower() == str(country).strip().lower()), None)
        if not cn:
            return _err(f"No country '{country}' in the data.", countries=COUNTRIES)
        df = df[df.country == cn]; filt.append(f"country = {cn}")
    if category:
        cn, e = _category(category)
        if e:
            return e
        df = df[df.category == cn]; filt.append(f"category = {cn}")
    if part:
        ks, e = _part(part)
        if e:
            return e
        df = df[df.part.isin(ks)]; filt.append(f"part in {ks}")
    if segment:
        s = str(segment).strip().lower()
        hit = [n for n in SEG_NAMES.values() if s in n.lower() or n.lower() in s]
        if not hit and s.isdigit() and int(s) in SEG_NAMES:
            hit = [SEG_NAMES[int(s)]]
        if not hit:
            return _err(f"No segment '{segment}'.", segments=list(SEG_NAMES.values()))
        df = df[df.segment.isin(hit)]; filt.append(f"segment = {hit[0]}")
    if min_demand_cv is not None:
        df = df[df.demand_cv_12m >= float(min_demand_cv)]; filt.append(f"demand CV >= {min_demand_cv}")
    fcol = "flag_ml" if basis != "rule" else "flag_rule"
    ccol = "cover_ml_months" if basis != "rule" else "cover_rule_months"
    if flag:
        f = str(flag).strip().capitalize()
        if f not in ("Critical", "Watch", "Ok", "OK", "Overstock", "No use"):
            return _err(f"Unknown flag '{flag}'.", flags=["Critical", "Watch", "OK", "Overstock"])
        f = "OK" if f == "Ok" else f
        df = df[df[fcol] == f]; filt.append(f"{fcol} = {f}")
    n_match = len(df)
    flag_counts = df[fcol].value_counts().to_dict()
    # counts computed here, so the agent never has to tally rows itself
    by_depot = {dep: {"rows": int(len(g)), **{k: int(v) for k, v in g[fcol].value_counts().items()}}
                for dep, g in df.groupby("depot")}
    by_part = {sku: int(n) for sku, n in df["part"].value_counts().items()}
    sort_map = {"cover": (ccol, True), "forecast": ("forecast_next_month", False),
                "stock": ("closing_stock", True), "demand_cv": ("demand_cv_12m", False),
                "backorders": ("backorders", False)}
    if sort_by not in sort_map:
        return _err(f"Unknown sort '{sort_by}'.", sort_by=list(sort_map))
    col, asc = sort_map[sort_by]
    df = df.sort_values([col, "depot", "part"], ascending=[asc, True, True], na_position="last")
    limit = max(1, min(int(limit or 10), 40))
    return {
        "data": {"as_of": m, "forecast_month": next_month(m), "basis": "ML forecast" if basis != "rule" else "3-month rule",
                 "filters": filt or ["none (all 136 depot-parts)"], "matching_rows": n_match,
                 "flag_counts": flag_counts, "counts_by_depot": by_depot,
                 "counts_by_part": by_part, "sorted_by": f"{col} ({'lowest' if asc else 'highest'} first)",
                 "rows": df.head(limit).drop(columns=["segment_id"]).to_dict("records")},
        "source": _cover_source(m),
    }


# ------------------------------------------------------------------ tool 2: one item
def lookup_item(depot, part, as_of=None):
    m, e = _as_of(as_of)
    if e:
        return e
    dn, e = _depot(depot)
    if e:
        return e
    if not dn:
        return _err("A depot is needed for one item.", depots=DEPOTS)
    ks, e = _part(part)
    if e:
        return e
    if len(ks) > 1:
        return _err(f"'{part}' matches several parts; say which one.",
                    parts=[f"{k} ({NAME_OF[k]}, {CAT_OF[k]})" for k in ks])
    sku = ks[0]
    row = _COVER[m]
    row = row[(row.depot == dn) & (row.part == sku)].iloc[0].to_dict()
    d, k, t = DEPOTS.index(dn), SKUS.index(sku), MONTHS.index(m)
    hist = [{"month": MONTHS[i], "units_issued": int(U[d, k, i]), "closing_stock": int(CLOSE[d, k, i]),
             "backorders": int(BACKORDER.get((dn, sku, MONTHS[i]), 0))} for i in range(max(0, t - 5), t + 1)]
    after = None
    if t + 1 < nM:   # the forecast month has already happened in the data: show what really happened
        after = {"month": MONTHS[t + 1], "actual_units": int(U[d, k, t + 1])}
    seg = SEG[(SEG.depot == dn) & (SEG.part == sku)].iloc[0]
    row.pop("segment_id", None)
    return {
        "data": {"as_of": m, **row, "unit_cost_eur": float(COST_OF[sku]), "failure_profile": PROF_OF[sku],
                 "last_6_months": hist, "actual_in_forecast_month": after,
                 "segment_profile_12m": {"units_12m": int(seg.units_12m), "zero_share": float(seg.zero_share),
                                         "mean_appliance_age": float(seg.mean_age), "trend_pct":
                                         round((np.exp(seg.trend) - 1) * 100, 1)},
                 "units_to_reach_2_months_ml_cover": max(0, int(np.ceil(2 * (row["forecast_next_month"] or 0)
                                                                       - row["closing_stock"])))},
        "source": _cover_source(m) + " History: stock_monthly.csv. 'units_to_reach_2_months' = "
                                     "max(0, 2 x forecast - closing stock).",
    }


# ------------------------------------------------------------------ the phase 2 model, refit live for what-ifs
FEATURES = METRICS["features"]
CFG = METRICS["chosen"]


def _feature_row(d, k, t, **over):
    """Features of depot d x part k at the end of month t, exactly as ml_model.py builds them."""
    u = U[d, k].astype(float).copy()
    w3 = slice(t - 2, t + 1)
    lines3 = D["LINES"][d, k, w3].sum()
    tgt = t + 1
    sku, dep = SKUS[k], DEPOTS[d]
    row = {"u_t": u[t], "u_t1": u[t - 1], "u_t2": u[t - 2], "avg3": u[t - 2:t + 1].mean(),
           "avg6": u[t - 5:t + 1].mean(),
           "age3": D["AGESUM"][d, k, w3].sum() / lines3 if lines3 else np.nan,
           "oow3": D["OOW"][d, k, w3].sum() / lines3 if lines3 else np.nan,
           "target_moy": (int(MONTHS[0][5:]) - 1 + tgt) % 12 + 1,
           "category": CAT_OF[sku], "profile": PROF_OF[sku], "depot_size": SIZE_OF[dep],
           "unit_cost": COST_OF[sku], "post_r2r": int(tgt >= R2R), "y": u[tgt] if tgt < nM else np.nan,
           "target_month": tgt}
    row.update(over)
    return row


def _frame(rows):
    df = pd.DataFrame(rows)
    df["category"] = pd.Categorical(df["category"], categories=CATEGORIES)
    df["profile"] = pd.Categorical(df["profile"], categories=sorted(PARTS["failure_profile"].unique()))
    return df


def _fit_final():
    rows = [_feature_row(d, k, t) for d in range(nD) for k in range(nP) for t in range(5, nM - 1)]
    df = _frame(rows)
    m = HistGradientBoostingRegressor(
        loss="poisson", learning_rate=CFG["learning_rate"], max_leaf_nodes=CFG["max_leaf_nodes"],
        min_samples_leaf=CFG["min_samples_leaf"], max_iter=CFG["max_iter"], l2_regularization=1.0,
        early_stopping=False, categorical_features="from_dtype", random_state=SEED)
    return m.fit(df[FEATURES], df["y"])


assert CFG["mode"] == "direct", "agent_tools reproduces the direct (Poisson) model chosen in phase 2"
FINAL = _fit_final()


def _predict(rows):
    return np.clip(FINAL.predict(_frame(rows)[FEATURES]), 0, None)


WHATIF_FIELDS = {
    "units_last_3_months": "list of 3 numbers [two months ago, last month, this month]; also updates the 3- and 6-month averages",
    "mean_appliance_age_years": "mean age of appliances repaired with this part in the last 3 months",
    "out_of_warranty_share": "share of those repairs out of warranty, 0-1",
    "right_to_repair_in_force": "true/false",
    "forecast_month_of_year": "1-12, the calendar month being forecast (season)",
    "closing_stock": "stock on hand, used only for the cover",
}


def what_if(depot, part, units_last_3_months=None, mean_appliance_age_years=None, out_of_warranty_share=None,
            right_to_repair_in_force=None, forecast_month_of_year=None, closing_stock=None):
    dn, e = _depot(depot)
    if e:
        return e
    if not dn:
        return _err("A depot is needed.", depots=DEPOTS)
    ks, e = _part(part)
    if e:
        return e
    if len(ks) > 1:
        return _err(f"'{part}' matches several parts; say which one.",
                    parts=[f"{k} ({NAME_OF[k]}, {CAT_OF[k]})" for k in ks])
    sku = ks[0]
    d, k, t = DEPOTS.index(dn), SKUS.index(sku), nM - 1
    base = _feature_row(d, k, t)
    over, changed = {}, []
    if units_last_3_months is not None:
        v = [float(x) for x in units_last_3_months]
        if len(v) != 3 or min(v) < 0:
            return _err("units_last_3_months needs 3 non-negative numbers.", example=[4, 6, 9])
        older = U[d, k, t - 5:t - 2].astype(float)
        over.update(u_t2=v[0], u_t1=v[1], u_t=v[2], avg3=float(np.mean(v)), avg6=float(np.mean(list(older) + v)))
        changed.append(f"units in Aug-Oct 2026 = {v} (actual {[int(x) for x in U[d, k, t - 2:t + 1]]})")
    if mean_appliance_age_years is not None:
        a = float(mean_appliance_age_years)
        if not 0 <= a <= 20:
            return _err("Appliance age must be between 0 and 20 years.")
        over["age3"] = a; changed.append(f"mean appliance age = {a} yrs (actual {_r(base['age3'])})")
    if out_of_warranty_share is not None:
        s = float(out_of_warranty_share)
        s = s / 100 if s > 1 else s
        if not 0 <= s <= 1:
            return _err("Out-of-warranty share must be between 0 and 1.")
        over["oow3"] = s; changed.append(f"out-of-warranty share = {s:.0%} (actual {base['oow3']:.0%})")
    if right_to_repair_in_force is not None:
        over["post_r2r"] = int(bool(right_to_repair_in_force))
        changed.append(f"right-to-repair flag = {over['post_r2r']} (actual {base['post_r2r']})")
    if forecast_month_of_year is not None:
        mo = int(forecast_month_of_year)
        if not 1 <= mo <= 12:
            return _err("Month of year must be 1-12.")
        over["target_moy"] = mo; changed.append(f"forecast month of year = {mo} (actual {base['target_moy']})")
    if not changed and closing_stock is None:
        return _err("Give at least one change.", fields=WHATIF_FIELDS)
    p0, p1 = _predict([base, {**base, **over}])
    stock = float(closing_stock) if closing_stock is not None else float(CLOSE[d, k, t])
    if closing_stock is not None:
        changed.append(f"closing stock = {int(stock)} (actual {int(CLOSE[d, k, t])})")
    c1 = stock / p1 if p1 > 0 else None
    return {
        "data": {"depot": dn, "part": sku, "part_name": NAME_OF[sku], "forecast_month": next_month(LATEST),
                 "changes": changed, "forecast_as_is": _r(p0), "forecast_what_if": _r(p1),
                 "change_units": _r(p1 - p0), "change_pct": _r((p1 / p0 - 1) * 100, 1) if p0 > 0 else None,
                 "closing_stock_used": int(stock), "cover_ml_what_if_months": _cov(c1),
                 "flag_ml_what_if": _status(c1, stock)},
        "source": "Live run of the phase 2 model (HistGradientBoosting, Poisson loss, settings from "
                  "model_metrics.json 'chosen'), refit on all months up to Oct 2026 exactly as in ml_model.py. "
                  "Features of the end-of-Oct-2026 row from stock_monthly.csv and repairs.csv; only the listed "
                  "inputs are changed. Cover = closing stock / what-if forecast. Flags: " + THRESHOLDS + ".",
        "caution": "The model learned from Nov 2024 - Oct 2026 only; inputs far outside that range are extrapolation. "
                   "It saw only 3 months after right-to-repair, so that flag has a weak effect.",
    }


# ------------------------------------------------------------------ tool 4: totals of the forecast
def forecast_summary(as_of=None, group_by="total", depot=None, category=None):
    m, e = _as_of(as_of)
    if e:
        return e
    df = _COVER[m].copy()
    if depot:
        dn, e = _depot(depot)
        if e:
            return e
        df = df[df.depot == dn]
    if category:
        cn, e = _category(category)
        if e:
            return e
        df = df[df.category == cn]
    key = {"total": None, "depot": "depot", "country": "country", "category": "category", "part": "part",
           "segment": "segment"}
    if group_by not in key:
        return _err(f"Unknown group_by '{group_by}'.", group_by=list(key))
    t = MONTHS.index(m)
    actual_next = None
    if t + 1 < nM:
        df["actual_next"] = [U[DEPOTS.index(a), SKUS.index(b), t + 1] for a, b in zip(df.depot, df.part)]
    agg = {"forecast_next_month": "sum", "avg_use_last_3m": "sum", "closing_stock": "sum"}
    if "actual_next" in df:
        agg["actual_next"] = "sum"
    if key[group_by]:
        g = df.groupby(key[group_by]).agg(agg).reset_index().sort_values("forecast_next_month", ascending=False)
        if group_by == "part":
            g.insert(1, "part_name", g.part.map(NAME_OF))
        rows = g.round(1).to_dict("records")
    else:
        rows = [df.agg(agg).round(1).to_dict()]
    return {
        "data": {"as_of": m, "forecast_month": next_month(m), "group_by": group_by,
                 "columns": {"forecast_next_month": "ML forecast, units", "avg_use_last_3m": "phase 1 rule, units",
                             "closing_stock": "units on hand", "actual_next": "what really happened (only for past months)"},
                 "rows": rows[:40]},
        "source": _cover_source(m) + " Sums over the selected depot-parts.",
    }


# ------------------------------------------------------------------ tool 5: segments
def segments_info(segment=None):
    seg = METRICS["segments"]
    out = {"k": seg["k"], "why_k": seg["k_reason"], "window": seg["window"],
           "features": seg["features"],
           "segments": [{k: s[k] for k in ("id", "name", "size", "value_eur", "profile", "action", "top_parts")}
                        for s in seg["summary"]]}
    if segment:
        s = str(segment).strip().lower()
        hit = [x for x in seg["summary"] if s in x["name"].lower() or x["name"].lower() in s or s == str(x["id"])]
        if not hit:
            return _err(f"No segment '{segment}'.", segments=list(SEG_NAMES.values()))
        mem = SEG[SEG.segment_id == hit[0]["id"]][["depot", "part", "part_name", "units_12m", "cv", "trend"]]
        out["members"] = mem.round(3).to_dict("records")
    return {"data": out, "source": "model_metrics.json 'segments' and segments.csv (phase 2: KMeans on 6 "
                                   "standardised features of the last 12 months, k chosen by silhouette, elbow "
                                   "and business sense)."}


# ------------------------------------------------------------------ tool 6: model accuracy
def model_accuracy(part=None, depot=None):
    te = METRICS["test"]
    out = {"test_months": METRICS["test_months"], "overall": te["overall"], "by_month": te["by_month"],
           "top_drivers": METRICS["importance"][:6], "flag_check": METRICS["flag_check"]["total"],
           "nov_2026_forecast": METRICS["forecast"]}
    t = PRED[PRED.split == "test"].copy()
    if part:
        ks, e = _part(part)
        if e:
            return e
        t = t[t.part.isin(ks)]
    if depot:
        dn, e = _depot(depot)
        if e:
            return e
        t = t[t.depot == dn]
    if part or depot:
        out["subset"] = {"rows": int(len(t)), "mae_model": _r(np.mean(abs(t.actual - t.predicted)), 3),
                         "mae_rule_3m": _r(np.mean(abs(t.actual - t.baseline_3m)), 3),
                         "actual_units": int(t.actual.sum()), "predicted_units": _r(t.predicted.sum(), 1)}
    return {"data": out, "source": "model_metrics.json (test = Aug-Oct 2026, held out and scored once) and "
                                   "predictions.csv rows with split = test. MAE in units per depot-part-month."}


# ------------------------------------------------------------------ tool 7: history from the phase 1 data
def history(metric="units_issued", depot=None, country=None, category=None, part=None,
            month_from=None, month_to=None, group_by="month"):
    a, b = (month_from or MONTHS[-6])[:7], (month_to or LATEST)[:7]
    if a not in MONTHS or b not in MONTHS or a > b:
        return _err(f"The data covers {MONTHS[0]} to {LATEST}; '{a}'..'{b}' is outside that.",
                    first=MONTHS[0], last=LATEST)
    metrics = {"units_issued": "stock", "closing_stock": "stock", "backorders": "stock", "received": "stock",
               "repair_lines": "repairs", "out_of_warranty_share": "repairs", "mean_appliance_age": "repairs",
               "parts_cost_eur": "repairs"}
    if metric not in metrics:
        return _err(f"Unknown metric '{metric}'.", metrics=list(metrics))
    if group_by not in ("month", "depot", "country", "category", "part", "total"):
        return _err(f"Unknown group_by '{group_by}'.", group_by=["month", "depot", "country", "category", "part", "total"])
    if metrics[metric] == "stock":
        df = STOCK[(STOCK.month >= a) & (STOCK.month <= b)].rename(columns={"part_sku": "part",
                                                                            "appliance_category": "category"})
    else:
        df = REPAIRS[(REPAIRS.month >= a) & (REPAIRS.month <= b)].rename(columns={"part_sku": "part",
                                                                                   "appliance_category": "category"})
    filt = []
    if depot:
        dn, e = _depot(depot)
        if e:
            return e
        df = df[df.depot == dn]; filt.append(dn)
    if country:
        cn = next((c for c in COUNTRIES if c.lower() == str(country).strip().lower()), None)
        if not cn:
            return _err(f"No country '{country}' in the data.", countries=COUNTRIES)
        df = df[df.country == cn]; filt.append(cn)
    if category:
        cn, e = _category(category)
        if e:
            return e
        df = df[df.category == cn]; filt.append(cn)
    if part:
        ks, e = _part(part)
        if e:
            return e
        df = df[df.part.isin(ks)]; filt.append(",".join(ks))
    keys = [] if group_by == "total" else [group_by]
    if metric in ("units_issued", "closing_stock", "backorders", "received"):
        col = {"units_issued": "issued_units", "closing_stock": "closing_units", "backorders": "backorder_units",
               "received": "received_units"}[metric]
        g = df.groupby(keys)[col].sum() if keys else pd.Series({"total": df[col].sum()})
        note = "sum of " + col + " in stock_monthly.csv" + (
            " (stock is a month-end level: summing across months is not meaningful)" if metric == "closing_stock" else "")
    elif metric == "repair_lines":
        g = df.groupby(keys).size() if keys else pd.Series({"total": len(df)})
        note = "count of repair lines in repairs.csv"
    elif metric == "parts_cost_eur":
        v = df.quantity * df.part_unit_cost_eur
        g = v.groupby([df[k] for k in keys]).sum() if keys else pd.Series({"total": v.sum()})
        note = "sum of quantity x part_unit_cost_eur in repairs.csv"
    elif metric == "out_of_warranty_share":
        v = (df.warranty_status == "Out of warranty").astype(float)
        g = v.groupby([df[k] for k in keys]).mean() if keys else pd.Series({"total": v.mean()})
        note = "share of repair lines with warranty_status = Out of warranty in repairs.csv"
    else:
        g = df.groupby(keys)["appliance_age_years"].mean() if keys else pd.Series({"total": df.appliance_age_years.mean()})
        note = "mean appliance_age_years of repair lines in repairs.csv"
    rows = [{"group": str(k), "value": round(float(v), 3)} for k, v in g.items()]
    return {"data": {"metric": metric, "months": [a, b], "filters": filt or ["none"], "group_by": group_by,
                     "rows": rows[:60]},
            "source": f"Phase 1 data: {note}, {a} to {b}."}


# ------------------------------------------------------------------ tool 8: what the data contains
def data_catalog():
    return {"data": {"depots": [{"depot": d, "country": COUNTRY_OF[d]} for d in DEPOTS],
                     "parts": [{"sku": k, "name": NAME_OF[k], "category": CAT_OF[k], "unit_cost_eur": float(COST_OF[k]),
                                "failure_profile": PROF_OF[k]} for k in SKUS],
                     "categories": CATEGORIES, "months_of_data": [MONTHS[0], LATEST],
                     "forecast_as_of_months": AS_OF_MONTHS,
                     "segments": list(SEG_NAMES.values()), "flag_thresholds": THRESHOLDS,
                     "not_in_the_data": ["prices or margins beyond the part unit cost", "suppliers and lead times",
                                         "sales of new appliances", "other countries, depots or parts",
                                         "anything after Nov 2026", "real Arçelik data (this is a seeded dummy dataset)"]},
            "source": "depots.csv, parts.csv, stock_monthly.csv, segments.csv. Dummy data from generate_data.py."}


# ------------------------------------------------------------------ registry for the agent
TOOLS = {
    "rank_parts": (rank_parts, {
        "description": "Ranked list of depot-parts at a month end, with closing stock, the ML forecast for the next "
                       "month, ML cover (stock / forecast), the phase 1 rule cover (stock / 3-month average), both "
                       "flags, backorders, segment and 12-month demand CV. Use it for 'which parts run out first', "
                       "'which are Critical', 'irregular parts and their cover'. Filter, then sort.",
        "properties": {
            "as_of": {"type": "string", "description": "Month end, YYYY-MM: 2026-07, 2026-08, 2026-09 or 2026-10 (default, latest)."},
            "depot": {"type": "string"}, "country": {"type": "string"},
            "category": {"type": "string", "description": "Washing machine, Refrigerator, Dishwasher or Oven"},
            "part": {"type": "string", "description": "SKU or part name"},
            "segment": {"type": "string", "description": "Phase 2 segment name, e.g. 'Rising, irregular parts'"},
            "flag": {"type": "string", "description": "Critical, Watch, OK, Overstock (on the chosen basis)"},
            "basis": {"type": "string", "enum": ["ml", "rule"], "description": "ml (default) or rule = phase 1 3-month average"},
            "sort_by": {"type": "string", "enum": ["cover", "forecast", "stock", "demand_cv", "backorders"]},
            "min_demand_cv": {"type": "number", "description": "Keep rows with 12-month coefficient of variation at least this (irregular demand)"},
            "limit": {"type": "integer", "description": "Rows to return, 1-40 (default 10)"}}}),
    "lookup_item": (lookup_item, {
        "description": "Everything about one depot x part: stock, ML forecast, both covers and flags, last 6 months "
                       "of use and stock, what actually happened next month (for past month ends), segment, cost.",
        "properties": {"depot": {"type": "string"}, "part": {"type": "string", "description": "SKU or part name"},
                       "as_of": {"type": "string", "description": "2026-07..2026-10, default 2026-10"}},
        "required": ["depot", "part"]}),
    "what_if": (what_if, {
        "description": "Run the phase 2 model live for a what-if case on one depot x part: change recent usage, "
                       "appliance age, out-of-warranty share, the right-to-repair flag, the season or the stock, "
                       "and get the new Nov 2026 forecast and cover next to the as-is forecast.",
        "properties": {"depot": {"type": "string"}, "part": {"type": "string"},
                       "units_last_3_months": {"type": "array", "items": {"type": "number"},
                                               "description": WHATIF_FIELDS["units_last_3_months"]},
                       "mean_appliance_age_years": {"type": "number"},
                       "out_of_warranty_share": {"type": "number", "description": "0-1"},
                       "right_to_repair_in_force": {"type": "boolean"},
                       "forecast_month_of_year": {"type": "integer"},
                       "closing_stock": {"type": "number"}},
        "required": ["depot", "part"]}),
    "forecast_summary": (forecast_summary, {
        "description": "Totals of the ML forecast for the next month (and the phase 1 rule, stock, and the actual "
                       "for past month ends), overall or grouped by depot, country, category, part or segment.",
        "properties": {"as_of": {"type": "string"}, "group_by": {"type": "string",
                       "enum": ["total", "depot", "country", "category", "part", "segment"]},
                       "depot": {"type": "string"}, "category": {"type": "string"}}}),
    "segments_info": (segments_info, {
        "description": "The 4 phase 2 segments: size, value, profile (units/month, CV, zero share, age, trend), "
                       "the stocking action, why k = 4; optionally the members of one segment.",
        "properties": {"segment": {"type": "string"}}}),
    "model_accuracy": (model_accuracy, {
        "description": "How accurate the phase 2 model is on the held-out test months Aug-Oct 2026 (MAE, WAPE vs the "
                       "3-month rule), its top drivers, the flag check, the Nov 2026 total; optionally for one part or depot.",
        "properties": {"part": {"type": "string"}, "depot": {"type": "string"}}}),
    "history": (history, {
        "description": "Past values from the phase 1 data (Nov 2024 - Oct 2026): units issued, closing stock, "
                       "backorders, received, repair lines, out-of-warranty share, mean appliance age or parts cost, "
                       "filtered and grouped by month, depot, country, category or part.",
        "properties": {"metric": {"type": "string", "enum": ["units_issued", "closing_stock", "backorders", "received",
                                                             "repair_lines", "out_of_warranty_share",
                                                             "mean_appliance_age", "parts_cost_eur"]},
                       "depot": {"type": "string"}, "country": {"type": "string"}, "category": {"type": "string"},
                       "part": {"type": "string"},
                       "month_from": {"type": "string", "description": "YYYY-MM, default 6 months before the latest"},
                       "month_to": {"type": "string", "description": "YYYY-MM, default 2026-10"},
                       "group_by": {"type": "string", "enum": ["month", "depot", "country", "category", "part", "total"]}}}),
    "data_catalog": (data_catalog, {
        "description": "What the data contains: depots, parts, categories, months, segments, flag thresholds, and "
                       "what is NOT in the data. Use it to check whether a question can be answered.",
        "properties": {}}),
}


def tool_specs():
    out = []
    for name, (_, spec) in TOOLS.items():
        out.append({"name": name, "description": spec["description"],
                    "input_schema": {"type": "object", "properties": spec["properties"],
                                     "required": spec.get("required", [])}})
    return out


def run_tool(name, args):
    if name not in TOOLS:
        return {"error": f"Unknown tool {name}"}
    try:
        return TOOLS[name][0](**(args or {}))
    except TypeError as e:
        return {"error": f"Bad arguments for {name}: {e}"}
    except Exception as e:  # a tool error goes back to the agent, not to a crash
        return {"error": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    fc = PRED[PRED.split == "next_month_forecast"].set_index(["depot", "part"])["predicted"]
    live = _predict([_feature_row(d, k, nM - 1) for d in range(nD) for k in range(nP)])
    saved = np.array([fc[(DEPOTS[d], SKUS[k])] for d in range(nD) for k in range(nP)])
    print(f"live model vs predictions.csv Nov 2026: max abs diff {np.max(np.abs(live - saved)):.4f}, "
          f"totals {live.sum():.1f} vs {saved.sum():.1f}")
    print(json.dumps(rank_parts(depot="Madrid", limit=3)["data"]["rows"][0], indent=1))
    print(json.dumps(what_if("Madrid", "DW-HTR-02", out_of_warranty_share=0.9)["data"], indent=1))
