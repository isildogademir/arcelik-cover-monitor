"""Phase 2, unsupervised model: cluster the 136 depot-parts by demand pattern (last 12 months).

    python3 ml_segments.py        (run after ml_model.py)

Features per depot x part, Nov 2025 - Oct 2026:
  log_mean_units   log(1 + mean monthly units)
  cv               coefficient of variation of monthly units (irregularity)
  zero_share       share of months with zero units
  mean_age         mean appliance age of its repair lines
  share_age6       share of its repair lines on appliances aged 6+
  trend            log((last 3 months + 1) / (previous 3 months + 1))
StandardScaler -> KMeans for k = 2..8; inertia (elbow) and silhouette are saved for the dashboard.

Outputs: segments.csv, the "segments" block of model_metrics.json, _ml_segments.json, ml.js
"""
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from ml_common import HERE, SEED, build_ml_js, load, r

D = load()
U, months = D["U"], D["months"]
nD, nP, nM = U.shape
parts = D["parts"]
cost_of = dict(zip(parts["part_sku"], parts["unit_cost_eur"]))
W = slice(nM - 12, nM)          # last 12 months

rows = []
for d in range(nD):
    for p in range(nP):
        u = U[d, p, W]
        lines = D["LINES"][d, p, W].sum()
        mean = u.mean()
        rows.append({
            "depot": D["dep_names"][d], "part": D["skus"][p], "part_name": parts.loc[p, "part_name"],
            "category": parts.loc[p, "appliance_category"], "d": d, "p": p,
            "units_12m": int(u.sum()),
            "value_12m_eur": float(u.sum() * cost_of[D["skus"][p]]),
            "log_mean_units": np.log1p(mean),
            "cv": u.std() / mean if mean > 0 else 0.0,
            "zero_share": float((u == 0).mean()),
            "mean_age": D["AGESUM"][d, p, W].sum() / lines if lines else np.nan,
            "share_age6": D["AGE6"][d, p, W].sum() / lines if lines else np.nan,
            "trend": float(np.log((u[-3:].sum() + 1) / (u[-6:-3].sum() + 1))),
        })
seg = pd.DataFrame(rows)
FEATS = ["log_mean_units", "cv", "zero_share", "mean_age", "share_age6", "trend"]
X = StandardScaler().fit_transform(seg[FEATS].fillna(seg[FEATS].median()))

scan = []
fits = {}
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(X)
    fits[k] = km
    scan.append({"k": k, "inertia": r(km.inertia_, 2), "silhouette": r(silhouette_score(X, km.labels_), 4)})
for s in scan:
    print(f"k={s['k']}: inertia {s['inertia']:7.1f}  silhouette {s['silhouette']:.3f}")

# Choice of k (rule 5): silhouette and elbow, plus business sense. Silhouette is highest at k = 2, but k = 4
# is a local peak (above k = 3 and k = 5) where the elbow flattens, and four groups need four different
# stocking actions, which is what a planner can use.
K = 4
km = fits[K]
seg["cluster"] = km.labels_

# ------------------------------------------------------------------ name the segments from their profiles
prof = seg.groupby("cluster").agg(n=("part", "size"), units_mean=("units_12m", "mean"),
                                  log_mean=("log_mean_units", "mean"), cv=("cv", "mean"),
                                  zero=("zero_share", "mean"), age=("mean_age", "mean"),
                                  age6=("share_age6", "mean"), trend=("trend", "mean"),
                                  value=("value_12m_eur", "sum"))
print(prof.round(3).to_string())

# Rules read the profile table, so names follow the data rather than KMeans label order.
names = {}
remaining = list(prof.index)
def take(c, name, action, short):
    names[c] = (name, action, short)
    remaining.remove(c)

rising = prof.loc[remaining, "trend"].idxmax()                  # demand jumped in the last 3 months
take(rising, "Rising, irregular parts",
     "Raise the cover target now and review monthly: demand is up sharply and uneven, and some of these "
     "parts (dishwasher control board) also face short supply, so expedite open orders.", "demand rising")
slow_old = prof.loc[remaining, "log_mean"].idxmin()              # lowest volume, oldest appliances
take(slow_old, "Slow parts for old appliances",
     "Pool stock between nearby depots and order in small lots, keeping a minimum of 1-2 units: demand is "
     "low and lumpy, from appliances 6+ years old (compressors, bearings), and will grow with out-of-warranty "
     "repairs.", "low, lumpy, old appliances")
core = prof.loc[remaining, "age"].idxmax()                       # high volume, older appliances: wear parts
take(core, "Core wear parts",
     "Replenish automatically from the ML forecast with about 2 months of cover: high, steady demand from "
     "ageing appliances, the group most exposed to the right-to-repair rise.", "high, steady, ageing fleet")
young = remaining[0]                                             # high volume, young appliances
take(young, "High-volume young-fleet parts",
     "Keep cover at 1.5-2 months and avoid over-ordering: demand is high but steady to easing, coming from "
     "young appliances (sensors, locks, boards, fans).", "high, steady, young appliances")

order = [core, young, rising, slow_old]
seg_id = {c: i + 1 for i, c in enumerate(order)}
seg["segment_id"] = seg["cluster"].map(seg_id)
seg["segment_name"] = seg["cluster"].map(lambda c: names[c][0])

summary = []
for c in order:
    p_ = prof.loc[c]
    top_parts = (seg[seg["cluster"] == c].groupby("part")["units_12m"].sum().sort_values(ascending=False)
                 .head(4).index.tolist())
    summary.append({
        "id": seg_id[c], "name": names[c][0], "action": names[c][1], "tag": names[c][2],
        "size": int(p_["n"]), "value_eur": r(p_["value"], 0),
        "profile": {"units_per_month": r(np.expm1(p_["log_mean"]), 2), "cv": r(p_["cv"], 3),
                    "zero_share": r(p_["zero"], 3), "mean_age": r(p_["age"], 2), "share_age6": r(p_["age6"], 3),
                    "trend_pct": r((np.exp(p_["trend"]) - 1) * 100, 1)},
        "top_parts": top_parts,
    })
for s in summary:
    print(f"S{s['id']} {s['name']}: {s['size']} depot-parts, EUR {s['value_eur']:,.0f}, {s['profile']}, top {s['top_parts']}")

# ------------------------------------------------------------------ write outputs
out = seg[["depot", "part", "part_name", "category", "units_12m", "value_12m_eur"] + FEATS +
          ["segment_id", "segment_name"]].copy()
out["value_12m_eur"] = out["value_12m_eur"].round(0)
for c in FEATS:
    out[c] = out[c].round(4)
out.sort_values(["segment_id", "depot", "part"]).to_csv(HERE / "segments.csv", index=False)

block = {"window": [months[nM - 12], months[-1]], "features": FEATS, "scan": scan, "k": K,
         "k_reason": (f"Silhouette is highest at k = 2 ({scan[0]['silhouette']:.2f}), but two groups only split "
                      "slow, irregular movers from fast, steady ones and hide the parts whose demand is rising. k = 4 is a local silhouette peak "
                      f"({scan[2]['silhouette']:.2f}, above k = 3 at {scan[1]['silhouette']:.2f} and k = 5 at "
                      f"{scan[3]['silhouette']:.2f}) and the point where the elbow flattens (inertia falls "
                      f"{scan[0]['inertia'] - scan[1]['inertia']:.0f}, then {scan[1]['inertia'] - scan[2]['inertia']:.0f}, "
                      f"then only {scan[2]['inertia'] - scan[3]['inertia']:.0f}). Its four groups need four different "
                      "stocking actions, which a planner can act on, so k = 4 is used."),
         "summary": summary}
mpath = HERE / "model_metrics.json"
metrics = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
metrics["segments"] = block
mpath.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

compact = {**block,
           "cols": ["d", "p", "units_12m", "value_eur"] + FEATS + ["segment_id"],
           "rows": [[int(w.d), int(w.p), int(w.units_12m), r(w.value_12m_eur, 0)] + [r(getattr(w, c), 4) for c in FEATS]
                    + [int(w.segment_id)] for w in seg.itertuples()]}
(HERE / "_ml_segments.json").write_text(json.dumps(compact, separators=(",", ":"), ensure_ascii=False),
                                        encoding="utf-8")
build_ml_js()
print("wrote segments.csv, model_metrics.json (segments), ml.js")
