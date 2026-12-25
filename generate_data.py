"""Generate the dummy dataset for use case 13 (spare-parts demand under EU right-to-repair).

Deterministic (fixed seed), standard library only:  python3 generate_data.py

Outputs (same folder):
  repairs.csv        one row per part line used in a repair (Nov 2024 - Oct 2026)
  stock_monthly.csv  month-end stock ledger per depot x part (opening, received, issued, closing)
  parts.csv, models.csv, depots.csv   small dimension tables
  data.js            the same records in compact form, loaded by index.html
"""
import csv
import json
import math
import random
from datetime import date

random.seed(449013)

# ---------------------------------------------------------------- dimensions
MONTHS = [f"{2024 + (10 + i) // 12}-{(10 + i) % 12 + 1:02d}" for i in range(24)]  # 2024-11 .. 2026-10
R2R_MONTH = MONTHS.index("2026-08")  # first full month after the 31 Jul 2026 transposition deadline

DEPOTS = [  # id, name, country, repairs per month (base)
    ("DE-HAM", "Hamburg", "Germany", 108),
    ("DE-MUC", "Munich", "Germany", 92),
    ("FR-LYS", "Lyon", "France", 118),
    ("IT-MIL", "Milan", "Italy", 84),
    ("ES-MAD", "Madrid", "Spain", 78),
    ("NL-UTR", "Utrecht", "Netherlands", 58),
    ("PL-POZ", "Poznań", "Poland", 55),
    ("BE-ANR", "Antwerp", "Belgium", 44),
]
CATEGORIES = {"Washing machine": 0.35, "Refrigerator": 0.28, "Dishwasher": 0.20, "Oven": 0.17}
BRAND_MIX = {
    "Germany": {"Beko": 40, "Grundig": 35, "Blomberg": 25},
    "France": {"Beko": 70, "Grundig": 15, "Blomberg": 15},
    "Italy": {"Beko": 75, "Grundig": 20, "Blomberg": 5},
    "Spain": {"Beko": 80, "Grundig": 15, "Blomberg": 5},
    "Netherlands": {"Beko": 45, "Grundig": 20, "Blomberg": 35},
    "Poland": {"Beko": 65, "Grundig": 25, "Blomberg": 10},
    "Belgium": {"Beko": 55, "Grundig": 25, "Blomberg": 20},
}

# sku, name, category, unit cost EUR, age profile
PARTS = [
    ("WM-PMP-01", "Drain pump", "Washing machine", 38, "wear"),
    ("WM-GSK-02", "Door gasket", "Washing machine", 45, "wear"),
    ("WM-BRG-03", "Drum bearing kit", "Washing machine", 62, "late"),
    ("WM-LCK-04", "Door lock", "Washing machine", 24, "flat"),
    ("WM-PCB-05", "Main control board", "Washing machine", 145, "early"),
    ("RF-CMP-01", "Compressor", "Refrigerator", 210, "late"),
    ("RF-FAN-02", "Evaporator fan", "Refrigerator", 34, "mid"),
    ("RF-NTC-03", "Temperature sensor", "Refrigerator", 18, "flat"),
    ("RF-GSK-04", "Door gasket", "Refrigerator", 40, "wear"),
    ("DW-CPM-01", "Circulation pump", "Dishwasher", 95, "mid"),
    ("DW-HTR-02", "Heating element", "Dishwasher", 58, "wear"),
    ("DW-PCB-03", "Control board", "Dishwasher", 130, "early"),
    ("DW-INV-04", "Inlet valve", "Dishwasher", 22, "flat"),
    ("OV-HTR-01", "Heating element", "Oven", 42, "wear"),
    ("OV-FAN-02", "Convection fan motor", "Oven", 48, "mid"),
    ("OV-HNG-03", "Door hinge set", "Oven", 19, "wear"),
    ("OV-THS-04", "Thermostat", "Oven", 27, "flat"),
]

# two platforms per brand x category: a legacy one (launched 2015) and a current one (2022)
MODEL_CODES = {
    ("Beko", "Washing machine"): ("WTV 8612", "B3WFU 59415"),
    ("Grundig", "Washing machine"): ("GWN 37430", "GW7P 59419"),
    ("Blomberg", "Washing machine"): ("WNF 8447", "LWF 184420"),
    ("Beko", "Refrigerator"): ("RCNA 366", "B5RCNE 594"),
    ("Grundig", "Refrigerator"): ("GKN 16820", "GKPN 66930"),
    ("Blomberg", "Refrigerator"): ("KND 9920", "KNE 4562"),
    ("Beko", "Dishwasher"): ("DFN 26420", "BDFN 36650"),
    ("Grundig", "Dishwasher"): ("GNF 41821", "GDW 4310"),
    ("Blomberg", "Dishwasher"): ("GSN 9583", "LDV 52320"),
    ("Beko", "Oven"): ("BIE 22300", "BBIM 13300"),
    ("Grundig", "Oven"): ("GEBM 11000", "GEDM 23300"),
    ("Blomberg", "Oven"): ("BEO 7442", "OEN 9331"),
}
MODELS = []  # code, brand, category, launch_year
for (brand, cat), (legacy, current) in MODEL_CODES.items():
    MODELS.append((legacy, brand, cat, 2015))
    MODELS.append((current, brand, cat, 2022))
PROBLEM_MODEL = "GDW 4310"  # current Grundig dishwasher with early control-board failures
CHANNELS = ["Own technicians", "Authorised partner", "Independent repairer"]


def age_weight(profile, age):
    if profile == "wear":
        return 0.3 + 0.18 * age
    if profile == "late":
        return 0.1 + 0.03 * age ** 1.6
    if profile == "early":
        return 1.4 * math.exp(-age / 1.2) + 0.35
    if profile == "mid":
        return 0.4 + math.exp(-(((age - 5) / 3) ** 2))
    return 1.0


def pick(weights):
    keys = list(weights)
    return random.choices(keys, [weights[k] for k in keys])[0]


def poisson(lam):
    # normal approximation is fine at these volumes
    return max(0, round(random.gauss(lam, math.sqrt(lam))))


# ---------------------------------------------------------------- repairs
repairs = []
usage = {}  # (month_idx, depot_id, sku) -> units
repair_no = 0
for mi, month in enumerate(MONTHS):
    y, m = map(int, month.split("-"))
    days_in_month = (date(y + (m == 12), m % 12 + 1, 1) - date(y, m, 1)).days
    after = max(0, mi - R2R_MONTH + 1)  # months since right-to-repair rules apply
    growth = (1 + 0.006 * mi) * (1 + 0.05 * after)
    p_oow = min(0.72, 0.50 + 0.0035 * mi + 0.025 * after)
    p_indep = 0.13 + 0.035 * after  # share of out-of-warranty repairs done by independents
    for dep_id, dep_name, country, base in DEPOTS:
        for cat, share in CATEGORIES.items():
            season = 1.0
            if cat == "Refrigerator" and m in (6, 7, 8):
                season = 1.28
            if cat == "Washing machine" and m in (12, 1, 2):
                season = 1.08
            n = poisson(base * share * season * growth)
            cat_parts = [p for p in PARTS if p[2] == cat]
            for _ in range(n):
                repair_no += 1
                oow = random.random() < p_oow
                if oow:
                    age = min(15.0, 2 + random.gammavariate(2.0, 2.1))
                else:
                    age = random.uniform(0.05, 1.99)
                age = round(age, 1)
                brand = pick(BRAND_MIX[country])
                legacy, current = [md for md in MODELS if md[1] == brand and md[2] == cat]
                model = legacy if age > 3.8 or random.random() < 0.35 else current
                # channel: warranty work is never done by independents
                if oow and random.random() < p_indep:
                    channel = "Independent repairer"
                else:
                    channel = "Own technicians" if random.random() < 0.55 else "Authorised partner"
                w = {p: age_weight(p[4], age) for p in cat_parts}
                if model[0] == PROBLEM_MODEL:
                    for p in cat_parts:
                        if p[0] == "DW-PCB-03":
                            w[p] *= 4.0
                n_lines = 2 if random.random() < 0.14 else 1
                chosen = []
                while len(chosen) < n_lines:
                    p = pick(w)
                    if p not in chosen:
                        chosen.append(p)
                d = random.randint(1, days_in_month)
                for li, p in enumerate(chosen):
                    qty = 2 if (p[4] == "wear" and random.random() < 0.04) else 1
                    repairs.append({
                        "repair_id": f"R{month[2:4]}{month[5:]}-{repair_no:06d}",
                        "line_no": li + 1,
                        "repair_date": f"{month}-{d:02d}",
                        "country": country,
                        "depot": dep_name,
                        "brand": brand,
                        "appliance_category": cat,
                        "model": model[0],
                        "appliance_age_years": age,
                        "warranty_status": "Out of warranty" if oow else "In warranty",
                        "repair_channel": channel,
                        "part_sku": p[0],
                        "part_name": p[1],
                        "quantity": qty,
                        "part_unit_cost_eur": p[3],
                        "_m": mi, "_dep": dep_id,
                    })
                    key = (mi, dep_id, p[0])
                    usage[key] = usage.get(key, 0) + qty

repairs.sort(key=lambda r: (r["repair_date"], r["repair_id"], r["line_no"]))

# ---------------------------------------------------------------- stock ledger
# Replenishment rule used by the (dummy) planners: at each month end, order up to
# TARGET months of trailing-3-month usage; the order arrives the next month.
# Supply problems: some boards and compressors arrive short; a few slow movers were over-bought.
SHORT_SUPPLY = {  # sku -> (first month idx, last month idx, fill rate)
    "DW-PCB-03": (16, 23, 0.25),
    "RF-CMP-01": (18, 23, 0.30),
    "WM-PCB-05": (19, 23, 0.35),
    "WM-BRG-03": (20, 23, 0.40),
    "WM-PMP-01": (21, 23, 0.50),
    "RF-FAN-02": (21, 23, 0.50),
}
OVERBOUGHT = {("DE-MUC", "OV-HNG-03"), ("FR-LYS", "RF-NTC-03"), ("IT-MIL", "OV-THS-04"), ("PL-POZ", "DW-INV-04")}
stock_rows = []
for dep_id, dep_name, country, _ in DEPOTS:
    for sku, name, cat, cost, _p in PARTS:
        hist = [usage.get((mi, dep_id, sku), 0) for mi in range(len(MONTHS))]
        target = 3.1 * random.uniform(0.85, 1.3)
        if (dep_id, sku) in OVERBOUGHT:
            target = 15
        expected = max(1.0, sum(hist[:3]) / 3)
        closing = round(expected * target)
        pending = 0
        for mi, month in enumerate(MONTHS):
            opening = closing
            received = pending
            if sku in SHORT_SUPPLY:
                a, b, fill = SHORT_SUPPLY[sku]
                if a <= mi <= b and random.random() < 0.8:
                    received = round(pending * fill)
            issued = hist[mi]
            available = opening + received
            closing = max(0, available - issued)
            backorder = max(0, issued - available)
            trail = hist[max(0, mi - 2): mi + 1]
            avg = max(0.5, sum(trail) / len(trail))
            pending = max(0, round(avg * target - closing))
            y, m = map(int, month.split("-"))
            month_end = date(y + (m == 12), m % 12 + 1, 1).fromordinal(date(y + (m == 12), m % 12 + 1, 1).toordinal() - 1)
            stock_rows.append({
                "snapshot_date": month_end.isoformat(),
                "month": month,
                "country": country,
                "depot": dep_name,
                "appliance_category": cat,
                "part_sku": sku,
                "part_name": name,
                "opening_units": opening,
                "received_units": received,
                "issued_units": issued,
                "closing_units": closing,
                "backorder_units": backorder,
                "part_unit_cost_eur": cost,
                "_m": mi, "_dep": dep_id,
            })

# ---------------------------------------------------------------- write files
def write_csv(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


REPAIR_COLS = ["repair_id", "line_no", "repair_date", "country", "depot", "brand", "appliance_category", "model",
               "appliance_age_years", "warranty_status", "repair_channel", "part_sku", "part_name", "quantity",
               "part_unit_cost_eur"]
STOCK_COLS = ["snapshot_date", "month", "country", "depot", "appliance_category", "part_sku", "part_name",
              "opening_units", "received_units", "issued_units", "closing_units", "backorder_units", "part_unit_cost_eur"]
write_csv("repairs.csv", repairs, REPAIR_COLS)
write_csv("stock_monthly.csv", stock_rows, STOCK_COLS)
write_csv("parts.csv", [dict(zip(["part_sku", "part_name", "appliance_category", "unit_cost_eur", "failure_profile"], p)) for p in PARTS],
          ["part_sku", "part_name", "appliance_category", "unit_cost_eur", "failure_profile"])
write_csv("models.csv", [dict(zip(["model", "brand", "appliance_category", "platform_launch_year"], md)) for md in MODELS],
          ["model", "brand", "appliance_category", "platform_launch_year"])
write_csv("depots.csv", [dict(zip(["depot_id", "depot", "country", "base_repairs_per_month"], d)) for d in DEPOTS],
          ["depot_id", "depot", "country", "base_repairs_per_month"])

# compact form for the browser
dep_idx = {d[0]: i for i, d in enumerate(DEPOTS)}
part_idx = {p[0]: i for i, p in enumerate(PARTS)}
model_idx = {md[0]: i for i, md in enumerate(MODELS)}
rid_idx = {}
compact_repairs = []
for r in repairs:
    rid = rid_idx.setdefault(r["repair_id"], len(rid_idx))
    compact_repairs.append([r["_m"], int(r["repair_date"][8:]), dep_idx[r["_dep"]], model_idx[r["model"]],
                            round(r["appliance_age_years"] * 10), part_idx[r["part_sku"]], r["quantity"],
                            CHANNELS.index(r["repair_channel"]), rid])
compact_stock = [[s["_m"], dep_idx[s["_dep"]], part_idx[s["part_sku"]], s["opening_units"], s["received_units"],
                  s["issued_units"], s["closing_units"], s["backorder_units"]] for s in stock_rows]
payload = {
    "months": MONTHS,
    "r2rMonth": R2R_MONTH,
    "depots": [{"id": d[0], "name": d[1], "country": d[2]} for d in DEPOTS],
    "parts": [{"sku": p[0], "name": p[1], "cat": p[2], "cost": p[3]} for p in PARTS],
    "models": [{"code": md[0], "brand": md[1], "cat": md[2], "launch": md[3]} for md in MODELS],
    "channels": CHANNELS,
    "repairCols": ["month", "day", "depot", "model", "age10", "part", "qty", "channel", "repair"],
    "repairs": compact_repairs,
    "stockCols": ["month", "depot", "part", "opening", "received", "issued", "closing", "backorder"],
    "stock": compact_stock,
}
with open("data.js", "w", encoding="utf-8") as f:
    f.write("// Generated by generate_data.py - dummy data for use case 13. Do not edit by hand.\n")
    f.write("window.DASHBOARD_DATA = ")
    json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
    f.write(";\n")

print(f"repair lines: {len(repairs):,}  repairs: {len(rid_idx):,}  stock rows: {len(stock_rows):,}")
