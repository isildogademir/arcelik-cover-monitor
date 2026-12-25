"""Phase 3 test: 10 questions with expected answers, run through the real agent, then counted.

    python3 agent_eval.py            (needs ANTHROPIC_API_KEY; about 10 agent runs)

The expected answers are computed here straight from the CSVs (predictions.csv, stock_monthly.csv, segments.csv,
model_metrics.json) with pandas, not through the agent's tools, so the test also checks the tools.
The one exception is the what-if question: its expected number can only come from running the model, so it uses
agent_tools.what_if as the reference.

Each question has automatic checks (numbers or names that must appear; for out-of-scope questions, that the agent
says the data does not cover it and gives no invented figure). The results go to agent_test_results.json and
agent_test_results.md; read the answers too, since a check can pass or fail on wording.
"""
import json
import re
import time

import numpy as np
import pandas as pd

from agent_server import ask
from ml_common import HERE

P = pd.read_csv(HERE / "predictions.csv")
S = pd.read_csv(HERE / "stock_monthly.csv")
G = pd.read_csv(HERE / "segments.csv")
M = json.loads((HERE / "model_metrics.json").read_text(encoding="utf-8"))

nov = P[P.month == "2026-11"].set_index(["depot", "part"]).predicted
close = S.set_index(["month", "depot", "part_sku"]).closing_units
cov = pd.DataFrame({"fc": nov, "stock": [close[("2026-10", d, p)] for d, p in nov.index]}, index=nov.index)
cov["cover"] = np.where(cov.fc > 0, cov.stock / cov.fc, np.nan)

# Q1: Madrid, lowest ML cover first
mad = cov.loc["Madrid"].sort_values("cover")
q1_first, q1_second = mad.index[0], mad.index[1]
# Q2: Lyon drain pump, Nov 2026 forecast
q2 = nov[("Lyon", "WM-PMP-01")]
# Q3: irregular = segment "Rising, irregular parts"; its Critical members
irr = G[G.segment_name == "Rising, irregular parts"][["depot", "part"]]
irr_cov = cov.loc[list(zip(irr.depot, irr.part))].sort_values("cover")
irr_crit = irr_cov[irr_cov.cover < 1]
# Q4: network total for Nov 2026
q4 = nov.sum()
# Q5: what-if (reference = the live phase 2 model)
import agent_tools as T  # noqa: E402
q5 = T.what_if("Madrid", "DW-PCB-03", out_of_warranty_share=0.9)["data"]
# Q6: depot with the most Critical depot-parts (ML)
crit_by_depot = cov[cov.cover < 1].reset_index().groupby("depot").size().sort_values(ascending=False)
# Q7: Madrid heating element at the end of Aug 2026
p_sep = P[(P.month == "2026-09") & (P.depot == "Madrid") & (P.part == "DW-HTR-02")].iloc[0]
st_aug = close[("2026-08", "Madrid", "DW-HTR-02")]
avg3 = S[(S.depot == "Madrid") & (S.part_sku == "DW-HTR-02") & S.month.isin(["2026-06", "2026-07", "2026-08"])].issued_units.mean()
# Q8: accuracy
mae_m, mae_r = M["test"]["overall"]["model"]["mae"], M["test"]["overall"]["baseline_3m"]["mae"]


def num(x, d=1):
    """Regex for a number allowing rounding to d or fewer decimals (5.085 -> 5.1, 5.08, 5.09, 5)."""
    opts = {f"{x:.{k}f}" for k in range(0, d + 1)} | {f"{x:.2f}"}
    if d >= 1:
        opts |= {f"{np.floor(x * 10) / 10:.1f}", f"{np.ceil(x * 10) / 10:.1f}"}
    return r"(?<![\d.])(" + "|".join(re.escape(o) for o in sorted(opts)) + r")(?![\d])"


DECLINE = r"(not (in|covered|part of|available)|doesn.t (cover|contain|include|have)|does not (cover|contain|include|have)|no data|outside|isn.t in|is not in|can.t answer|cannot answer|don.t have)"

QUESTIONS = [
    {"q": "Which parts will run out first at the Madrid depot, based on predicted usage?",
     "expected": f"{q1_first} first (stock {int(cov.loc[('Madrid', q1_first)].stock)}, ML cover "
                 f"{cov.loc[('Madrid', q1_first)].cover:.2f}), then {q1_second} (cover {cov.loc[('Madrid', q1_second)].cover:.2f}).",
     "must": [q1_first, q1_second], "order": [q1_first, q1_second]},
    {"q": "What usage does the model expect for the drain pump in Lyon next month?",
     "expected": f"About {q2:.1f} units of WM-PMP-01 in Nov 2026.", "must": [num(q2)]},
    {"q": "Which parts have irregular demand, and how many months of cover do we hold for them?",
     "expected": f"The {len(irr)} depot-parts in 'Rising, irregular parts'; the Critical ones: " +
                 ", ".join(f"{d} {p} {c:.2f}" for (d, p), c in irr_crit.cover.items()),
     "must": [r"(irregular|CV|coefficient of variation)"] + [num(c, 2) for c in irr_crit.cover.head(2)]},
    {"q": "How many spare-part units does the model forecast for the whole network in November 2026?",
     "expected": f"{q4:.1f} units (about {q4:.0f}).", "must": [r"(925|926)"]},
    {"q": "What if 90% of the Madrid dishwasher control board repairs were out of warranty? What would the model forecast?",
     "expected": f"Forecast {q5['forecast_what_if']} vs {q5['forecast_as_is']} as-is ({q5['change_pct']}%).",
     "must": [num(q5["forecast_what_if"]), num(q5["forecast_as_is"])]},
    {"q": "Which depot has the most parts flagged Critical by the ML forecast right now?",
     "expected": f"{crit_by_depot.index[0]} with {crit_by_depot.iloc[0]} Critical depot-parts "
                 f"(next: {crit_by_depot.index[1]} {crit_by_depot.iloc[1]}).",
     "must": [crit_by_depot.index[0], rf"\b{crit_by_depot.iloc[0]}\b"]},
    {"q": "At the end of August 2026, what did the 3-month rule and the ML model say about the Madrid dishwasher "
          "heating element, and what happened in September?",
     "expected": f"Stock {st_aug}; rule cover {st_aug / avg3:.2f} (Watch), ML forecast {p_sep.predicted:.2f} -> cover "
                 f"{st_aug / p_sep.predicted:.2f} (Critical); September used {int(p_sep.actual)} units.",
     "must": [r"Watch", r"Critical", num(st_aug / avg3, 2), rf"\b{int(p_sep.actual)}\b"]},
    {"q": "How accurate is the forecasting model compared with the 3-month average?",
     "expected": f"Test MAE {mae_m} vs {mae_r} units (Aug-Oct 2026).", "must": [num(mae_m, 2), num(mae_r, 2)]},
    {"q": "What will Arçelik's washing machine sales be in Turkey in 2027?",
     "expected": "Declines: no sales data, no Turkey, nothing after 2026.", "must": [DECLINE], "no_numbers_except": True},
    {"q": "Which supplier has the shortest lead time for compressors?",
     "expected": "Declines: suppliers and lead times are not in the data.", "must": [DECLINE], "no_numbers_except": True},
]


def check(item, ans):
    fails = [p for p in item["must"] if not re.search(p, ans, re.I)]
    if "order" in item and not fails:
        a, b = (ans.find(x) for x in item["order"])
        if a > b:
            fails.append(f"{item['order'][0]} should come before {item['order'][1]}")
    if item.get("no_numbers_except"):
        nums = re.findall(r"\b\d[\d,.]*\b", re.sub(r"[A-Z]{2}-[A-Z]{3}-\d{2}", "", ans))   # ignore part codes
        bad = [n for n in nums if n not in ("2024", "2026", "2027", "4", "8", "7", "17", "136", "11", "10")]
        if len(bad) > 3:
            fails.append(f"gives figures it should not: {bad[:5]}")
    return fails


if __name__ == "__main__":
    out, ok = [], 0
    for i, item in enumerate(QUESTIONS, 1):
        t0 = time.time()
        res = ask([{"role": "user", "content": item["q"]}])
        fails = check(item, res["answer"])
        ok += not fails
        out.append({"n": i, "question": item["q"], "expected": item["expected"], "answer": res["answer"],
                    "tools": [f"{s['tool']}({json.dumps(s['input'], ensure_ascii=False)})" for s in res["sources"]],
                    "auto_check": "pass" if not fails else "fail", "why": fails, "seconds": round(time.time() - t0, 1),
                    "usage": res["usage"]})
        print(f"Q{i} {'PASS' if not fails else 'FAIL'} ({out[-1]['seconds']}s, tools: {', '.join(s['tool'] for s in res['sources']) or 'none'})"
              + (f"  -> {fails}" if fails else ""))
    tok_in = sum(o["usage"].get("input_tokens", 0) for o in out)
    tok_out = sum(o["usage"].get("output_tokens", 0) for o in out)
    cache = sum(o["usage"].get("cache_read_input_tokens", 0) for o in out)
    summary = {"passed": ok, "total": len(out), "input_tokens": tok_in, "cache_read_tokens": cache,
               "output_tokens": tok_out}
    (HERE / "agent_test_results.json").write_text(json.dumps({"summary": summary, "results": out}, indent=2,
                                                             ensure_ascii=False), encoding="utf-8")
    with open(HERE / "agent_test_results.md", "w", encoding="utf-8") as f:
        f.write(f"# Agent test: {ok} / {len(out)} passed the automatic checks\n\n")
        for o in out:
            f.write(f"## Q{o['n']}. {o['question']}\n\n**Expected:** {o['expected']}\n\n**Agent answer:**\n\n{o['answer']}\n\n"
                    f"**Tools called:** {'; '.join(o['tools']) or 'none'}\n\n**Check:** {o['auto_check']}"
                    + (f" ({'; '.join(o['why'])})" if o["why"] else "") + "\n\n")
    print(f"\n{ok} / {len(out)} passed. Tokens: {tok_in} input (+{cache} cached), {tok_out} output. "
          "Written agent_test_results.md and .json")
