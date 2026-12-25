"""Phase 2, rule 6 check: does the model find the relationships built into the dummy data?

    python3 ml_checks.py        (run after ml_model.py and ml_segments.py)

For each relationship that generate_data.py builds in, this compares
  built in      what the generator does (from generate_data.py)
  in the data   what the raw data shows
  model found   what the trained model predicts when only that input is changed
                (partial dependence: every other feature of the row is kept as it is)
The model used is the one scored on the test months (trained on targets up to Jul 2026).

Output: the "builtin_check" block of model_metrics.json, and ml.js
"""
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

import ml_model as M                      # rebuilds the same model (fixed seed) and rewrites its outputs
from ml_common import HERE, build_ml_js, r

df, model, U, months = M.df, M.model, M.U, M.months
cat_of = M.cat_of
moy = np.array([int(m[5:]) for m in months])
dep_size = M.depots["base_repairs_per_month"].to_numpy()
skus = M.D["skus"]
ref = df[df["y"].notna()].copy()          # every row with a known target: the rows the model is used on


def pd_mean(rows, col, value):
    """Average model prediction when column `col` is set to `value` for every row."""
    x = rows.copy()
    x[col] = value
    if hasattr(rows[col], "cat"):
        x[col] = pd.Categorical(x[col], categories=rows[col].cat.categories)
    return float(model.predict(x).mean())


def pd_months(rows, months_set):
    return float(np.mean([pd_mean(rows, "target_moy", m) for m in months_set]))


def cat_units(cat):
    idx = [i for i, s in enumerate(skus) if cat_of[s] == cat]
    return U[:, idx, :].sum(axis=(0, 1))


checks = []

# 1. fridge summer +28 %
fr = ref[ref["category"] == "Refrigerator"]
summer, rest = [6, 7, 8], [m for m in range(1, 13) if m not in (6, 7, 8)]
u = cat_units("Refrigerator")
data = u[np.isin(moy, summer)].mean() / u[~np.isin(moy, summer)].mean() - 1
mod = pd_months(fr, summer) / pd_months(fr, rest) - 1
checks.append({"name": "Fridge repairs rise in summer", "built": "+28% in Jun-Aug",
               "data": f"{data:+.0%} in Jun-Aug", "model": f"{mod:+.0%} in Jun-Aug",
               "status": "found" if mod > 0.10 else "partly"})

# 2. washer winter +8 %
wm = ref[ref["category"] == "Washing machine"]
winter, rest = [12, 1, 2], [m for m in range(1, 13) if m not in (12, 1, 2)]
u = cat_units("Washing machine")
data = u[np.isin(moy, winter)].mean() / u[~np.isin(moy, winter)].mean() - 1
mod = pd_months(wm, winter) / pd_months(wm, rest) - 1
checks.append({"name": "Washer repairs rise in winter", "built": "+8% in Dec-Feb",
               "data": f"{data:+.0%} in Dec-Feb", "model": f"{mod:+.0%} in Dec-Feb",
               "status": "found" if mod > 0.03 else "too small"})

# 3. depot size drives volume
small, big = dep_size.min(), dep_size.max()
d_small, d_big = int(np.argmin(dep_size)), int(np.argmax(dep_size))
data = U[d_big].sum() / U[d_small].sum()   # the rest of the size effect sits in the usage history (avg6)
mod = pd_mean(ref, "depot_size", big) / pd_mean(ref, "depot_size", small)
checks.append({"name": "Bigger depots use more parts",
               "built": f"{M.D['dep_names'][d_big]} {big} vs {M.D['dep_names'][d_small]} {small} repairs/month ({big / small:.1f}x)",
               "data": f"{data:.1f}x the units", "model": f"{mod:.1f}x the units from depot size alone (the rest is in its usage history)",
               "status": "found" if mod > 1.5 else "partly"})

# 4. failure profile by appliance age: wear and late parts are used on older appliances, boards on young ones
rep = M.D["repairs"]
prof = dict(zip(M.parts["part_sku"], M.parts["failure_profile"]))
rep_age = rep.assign(profile=rep["part_sku"].map(prof)).groupby("profile")["appliance_age_years"].mean()
seg = pd.read_csv(HERE / "segments.csv")
seg["profile"] = seg["part"].map(prof)
old_segs = seg[seg["segment_name"].isin(["Core wear parts", "Slow parts for old appliances"])]
young_seg = seg[seg["segment_name"] == "High-volume young-fleet parts"]
share_old = old_segs["profile"].isin(["wear", "late"]).mean()
share_young_early = young_seg["profile"].isin(["early", "flat"]).mean()
checks.append({"name": "Wear and late parts fail on older appliances, boards on young ones",
               "built": "use rises with age for wear and late parts, falls for boards",
               "data": f"mean age at repair: late {rep_age['late']:.1f}, wear {rep_age['wear']:.1f}, boards {rep_age['early']:.1f} yrs",
               "model": f"segments split on it: {share_old:.0%} of the two older-appliance segments are wear or late parts; "
                        f"{share_young_early:.0%} of the young-fleet segment are boards or flat-rate parts",
               "status": "found" if share_old > 0.6 else "partly"})

# 5. installed-base age inside one part: the forecast model itself (honest: weak)
wear = ref[ref["profile"] == "wear"]
lo, hi = np.nanpercentile(ref["age3"], 25), np.nanpercentile(ref["age3"], 75)
mod = pd_mean(wear, "age3", hi) / pd_mean(wear, "age3", lo) - 1
checks.append({"name": "Older installed base, more wear-part use (within one depot-part)",
               "built": "wear-part use rises with appliance age",
               "data": "already inside each depot-part's usage level",
               "model": f"{mod:+.0%} when the 3-month mean age goes from {lo:.1f} to {hi:.1f} yrs",
               "status": "found" if mod > 0.05 else "not found"})

# 6. right-to-repair step from Aug 2026
u = U.sum(axis=(0, 1))
yoy_after = u[M.R2R:M.R2R + 3].sum() / u[M.R2R - 12:M.R2R - 9].sum() - 1      # Aug-Oct 2026 vs Aug-Oct 2025
yoy_before = u[M.R2R - 3:M.R2R].sum() / u[M.R2R - 15:M.R2R - 12].sum() - 1    # May-Jul 2026 vs May-Jul 2025
checks.append({"name": "Right-to-repair step from Aug 2026",
               "built": "volume +5%, +10%, +15% in Aug, Sep, Oct 2026; more out-of-warranty repairs",
               "data": f"year-on-year growth {yoy_before:+.0%} before (May-Jul) and {yoy_after:+.0%} after (Aug-Oct)",
               "model": "cannot be learned: the step starts in the test months, so the flag is 0 in every training row",
               "status": "not testable"})

# 7. GDW 4310 control boards
gdw = rep[rep["appliance_category"] == "Dishwasher"].copy()
gdw["is_board"] = gdw["part_sku"] == "DW-PCB-03"
cur = M.D["repairs"]["model"].isin(["BDFN 36650", "LDV 52320"])
b_gdw = gdw[gdw["model"] == "GDW 4310"]["is_board"].mean()
b_cur = gdw[gdw["model"].isin(["BDFN 36650", "LDV 52320"])]["is_board"].mean()
checks.append({"name": "GDW 4310 has extra control-board failures",
               "built": "4x the board failure weight",
               "data": f"boards are {b_gdw:.0%} of GDW 4310 repair lines vs {b_cur:.0%} on other current dishwashers",
               "model": "not a model input (forecasts are per depot x part, not per appliance model); "
                        "it shows up only in the board's usage level",
               "status": "not a model input"})

for c in checks:
    print(f"[{c['status']}] {c['name']}: built {c['built']} | data {c['data']} | model {c['model']}")

mpath = HERE / "model_metrics.json"
metrics = json.loads(mpath.read_text(encoding="utf-8"))
metrics["builtin_check"] = checks
mpath.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
build_ml_js()
print("wrote model_metrics.json (builtin_check), ml.js")
