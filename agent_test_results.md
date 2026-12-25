# Agent test: 10 / 10 passed the automatic checks

## Q1. Which parts will run out first at the Madrid depot, based on predicted usage?

**Expected:** DW-PCB-03 first (stock 0, ML cover 0.00), then WM-PCB-05 (cover 0.31).

**Agent answer:**

At Madrid, **DW-PCB-03 Control board (Dishwasher)** runs out first: it has no stock and 4 backorders. Five more parts have less than one month of cover against the November 2026 forecast. In total, 6 of the 17 parts at Madrid are Critical, 8 are Watch and 3 are OK.

| # | SKU – part | Stock | Nov forecast | ML cover (months) | Flag | Rule cover (months) |
|---|---|---|---|---|---|---|
| 1 | DW-PCB-03 Control board (DW) | 0 | 5.08 | 0.00 | Critical (4 backorders) | 0.00 |
| 2 | WM-PCB-05 Main control board (WM) | 2 | 6.38 | 0.31 | Critical | 0.37 |
| 3 | WM-BRG-03 Drum bearing kit (WM) | 2 | 3.23 | 0.61 | Critical | 1.20 (Watch) |
| 4 | DW-INV-04 Inlet valve (DW) | 7 | 7.52 | 0.93 | Critical | 1.23 (Watch) |
| 5 | WM-PMP-01 Drain pump (WM) | 10 | 10.60 | 0.94 | Critical | 0.69 |
| 6 | WM-GSK-02 Door gasket (WM) | 10 | 10.27 | 0.97 | Critical | 1.03 (Watch) |
| 7 | RF-NTC-03 Temperature sensor (RF) | 11 | 10.09 | 1.09 | Watch | 0.91 (Critical) |
| 8 | DW-HTR-02 Heating element (DW) | 6 | 5.45 | 1.10 | Watch | 1.00 |

- **The model sees risk the 3-month average misses:** it forecasts more use than the 3-month average for WM-BRG-03, DW-INV-04 and WM-GSK-02. So it rates them Critical, while the phase 1 rule only gives Watch. WM-BRG-03 moves the most: the forecast is 3.23 against a 3-month average of 1.67.
- **DW-PCB-03 may be the hardest to plan:** it is in the "Rising, irregular parts" segment, with a 12-month demand CV of 0.53.

Based on: phase 2 ML forecast for Nov 2026 and Madrid closing stock at end of Oct 2026.

**Tools called:** rank_parts({"depot": "Madrid", "basis": "ml", "sort_by": "cover", "limit": 10})

**Check:** pass

## Q2. What usage does the model expect for the drain pump in Lyon next month?

**Expected:** About 14.3 units of WM-PMP-01 in Nov 2026.

**Agent answer:**

For November 2026 the model expects Lyon to use **about 14.3 units** of WM-PMP-01 Drain pump (washing machine). That's more than the 14 units in stock, so the part is flagged **Critical**. It's the only drain pump in the data.

| | Lyon – WM-PMP-01 |
|---|---|
| ML forecast, Nov 2026 | 14.28 units |
| Closing stock, end Oct 2026 | 14 units |
| ML cover | 0.98 months → Critical |
| Phase 1 rule: 3-month average / cover | 15.0 units / 0.93 months → Critical |
| Backorders | 0 |
| Units needed to reach 2 months' ML cover | 15 |

- **Usage is going up:** monthly use was 8, 10, 14 and 21 units from Jul to Oct 2026, and the 12-month trend is +31.4%.
- **Demand is fairly steady:** the 12-month CV is 0.265 and the part is in the "Core wear parts" segment.
- **Stock is falling:** it dropped from 35 in Jul to 14 in Oct. Ordering 15 units would give about 2 months' cover (unit cost €38).

Based on: phase 2 ML forecast and Oct 2026 closing stock for Lyon × WM-PMP-01.

**Tools called:** lookup_item({"depot": "Lyon", "part": "drain pump"}); data_catalog({})

**Check:** pass

## Q3. Which parts have irregular demand, and how many months of cover do we hold for them?

**Expected:** The 20 depot-parts in 'Rising, irregular parts'; the Critical ones: Madrid DW-PCB-03 0.00, Munich OV-THS-04 0.51, Milan OV-FAN-02 0.58, Utrecht OV-THS-04 0.78

**Agent answer:**

I used the phase 2 segment "Rising, irregular parts" to define irregular demand. It has **20 depot-part combinations** across 7 parts. At the end of Oct 2026, **4 are Critical** (less than 1 month of cover), **8 are on Watch** (1–2 months) and **8 are OK**, based on the forecast for November. Use in this group is uneven (average CV 0.56) and rising (+34% trend).

**Critical: could run out in November**
| Depot | Part | Stock | Nov forecast | ML cover |
|---|---|---|---|---|
| Madrid | DW-PCB-03 Control board (Dishwasher) | 0 (4 backorders) | 5.08 | 0.00 |
| Munich | OV-THS-04 Thermostat (Oven) | 3 | 5.86 | 0.51 |
| Milan | OV-FAN-02 Convection fan motor (Oven) | 3 | 5.14 | 0.58 |
| Utrecht | OV-THS-04 Thermostat (Oven) | 3 | 3.83 | 0.78 |

**Watch (1–2 months)**
- Utrecht OV-FAN-02 Convection fan motor: 1.13 (the 3-month rule says Critical, at 0.92)
- Poznań OV-FAN-02 Convection fan motor: 1.29
- Antwerp OV-THS-04 Thermostat: 1.35
- Utrecht DW-INV-04 Inlet valve: 1.38
- Utrecht DW-PCB-03 Control board: 1.43
- Poznań DW-PCB-03 Control board: 1.56
- Utrecht OV-HNG-03 Door hinge set: 1.87
- Utrecht WM-GSK-02 Door gasket: 1.99

**OK (more than 2 months):**
- Antwerp OV-FAN-02: 2.08
- Poznań OV-THS-04: 2.21
- Hamburg OV-FAN-02: 2.58
- Antwerp DW-CPM-01: 2.85
- Antwerp DW-PCB-03: 3.24
- Madrid OV-THS-04: 3.46
- Poznań DW-CPM-01: 3.95
- Milan OV-THS-04: 10.47 (the 3-month rule would call this Overstock, at 14.0)

**Points to note**
- Utrecht has 6 of the 20 items, and all of them are Critical or Watch.
- The suggested action for this group is to raise the cover target now, review it monthly and chase open orders. This matters most for the dishwasher control board, which is also short of supply.

Based on: phase 2 segments and the ML forecast for Nov 2026, using closing stock at the end of Oct 2026.

**Tools called:** rank_parts({"segment": "Rising, irregular parts", "sort_by": "cover", "limit": 40}); segments_info({"segment": "Rising, irregular parts"})

**Check:** pass

## Q4. How many spare-part units does the model forecast for the whole network in November 2026?

**Expected:** 925.5 units (about 925).

**Agent answer:**

The model forecasts **925.5 units** for the whole network (8 depots, 17 parts) in November 2026.

| | Units |
|---|---|
| ML forecast, Nov 2026 | 925.5 |
| Phase 1 rule (3-month average) | 881.3 |
| Closing stock, end Oct 2026 | 2,009 |

- The ML forecast is 44.2 units higher than the 3-month rule (my subtraction).
- Across the network, stock divided by forecast gives about 2.17 months of cover (my division). This is a total only. Single depots and parts can still be Critical.

Based on: phase 2 ML forecast for Nov 2026 and closing stock at the end of Oct 2026.

**Tools called:** forecast_summary({"as_of": "2026-10", "group_by": "total"})

**Check:** pass

## Q5. What if 90% of the Madrid dishwasher control board repairs were out of warranty? What would the model forecast?

**Expected:** Forecast 5.84 vs 5.08 as-is (14.8%).

**Agent answer:**

If 90% of the Madrid dishwasher control board repairs (DW-PCB-03) were out of warranty, the model would forecast **5.84 units for Nov 2026**, up from 5.08. That's 0.75 units more (+14.8%). The flag doesn't change: Madrid has no stock of this part, so it stays **Critical** either way.

| DW-PCB-03 Control board, Madrid | As is | What-if |
|---|---|---|
| Out-of-warranty share | 25% (actual) | 90% |
| Nov 2026 forecast | 5.08 units | 5.84 units |
| Closing stock (end Oct) | 0 | 0 |
| ML cover | 0.00 months | 0.00 months |
| Flag | Critical | Critical |

- There are also 4 units on backorder at the end of October.
- The part is in the "Rising, irregular parts" segment (12-month CV 0.534), so actual demand can swing quite a bit around the forecast.
- 90% is far above the actual 25%, so this result goes beyond what the model learned from Nov 2024 to Oct 2026. Treat the extra 0.75 units as a rough sign of direction, not an exact figure.

Based on: a live run of the phase 2 model (only the out-of-warranty share changed) and the end-of-Oct-2026 cover ranking.

**Tools called:** rank_parts({"depot": "Madrid", "category": "Dishwasher", "limit": 10}); what_if({"depot": "Madrid", "part": "DW-PCB-03", "out_of_warranty_share": 0.9})

**Check:** pass

## Q6. Which depot has the most parts flagged Critical by the ML forecast right now?

**Expected:** Madrid with 6 Critical depot-parts (next: Milan 5).

**Agent answer:**

**Madrid (Spain)** has the most, with **6 parts flagged Critical** on the ML forecast at the end of Oct 2026. Milan is next with 5. There are 26 Critical depot-part pairs in total.

**Critical count by depot**
| Depot | Critical parts |
|---|---|
| Madrid | 6 |
| Milan | 5 |
| Hamburg, Munich, Poznań, Utrecht | 3 each |
| Lyon | 2 |
| Antwerp | 1 |

**Madrid's 6 Critical parts (ML cover for Nov 2026)**
| SKU | Part | Stock | Forecast | ML cover | Rule flag |
|---|---|---|---|---|---|
| DW-PCB-03 | Control board (Dishwasher) | 0 | 5.08 | 0.00 (4 backorders) | Critical |
| WM-PCB-05 | Main control board | 2 | 6.38 | 0.31 | Critical |
| WM-BRG-03 | Drum bearing kit | 2 | 3.23 | 0.61 | Watch |
| DW-INV-04 | Inlet valve | 7 | 7.52 | 0.93 | Watch |
| WM-PMP-01 | Drain pump | 10 | 10.60 | 0.94 | Critical |
| WM-GSK-02 | Door gasket | 10 | 10.27 | 0.97 | Watch |

The most urgent is the dishwasher control board. It has no stock left and 4 orders are waiting. The last three parts are only just under 1 month of cover. Three of Madrid's six are only Watch under the phase 1 rule, so the ML forecast is the stricter view here.

Based on: phase 2 ML forecast for Nov 2026 and closing stock at end of Oct 2026.

**Tools called:** rank_parts({"as_of": "2026-10", "basis": "ml", "flag": "Critical", "sort_by": "cover", "limit": 40})

**Check:** pass

## Q7. At the end of August 2026, what did the 3-month rule and the ML model say about the Madrid dishwasher heating element, and what happened in September?

**Expected:** Stock 5; rule cover 1.50 (Watch), ML forecast 5.14 -> cover 0.97 (Critical); September used 5 units.

**Agent answer:**

At the end of August 2026 the two methods disagreed. The 3-month rule rated the Madrid dishwasher heating element **Watch** with 1.50 months of cover, while the ML model rated it **Critical** with 0.97 months. September demand came in at 5 units, almost exactly the ML forecast of 5.14, so the ML model was closer. Madrid used up all 5 units it had at the end of August, but there were no backorders.

**Madrid, DW-HTR-02 Heating element (Dishwasher), end of Aug 2026**

| | 3-month rule | ML model |
|---|---|---|
| Expected Sep demand | 3.33 (3-month average) | 5.14 |
| Cover on 5 units of stock | 1.50 months | 0.97 months |
| Flag | Watch | Critical |

**What happened in September**
- **Demand:** 5 units issued. The ML forecast was 0.14 units too high; the rule's average was 1.67 units too low (my subtraction).
- **Stock:** 5 units at the end of August and 5 at the end of September, with 5 issued. So about 5 units must have arrived during the month (my arithmetic). Without them the depot would have run out.
- **Backorders:** 0, so the Critical risk never became a shortfall.
- **Why the rule was low:** the 3-month average included quiet months (1 unit in June), while use is rising: 12-month trend +72.7%, segment "Core wear parts".

**Since then:** at the end of September both methods rated it Watch (ML cover 1.01 months, rule 1.07 months). October use then rose to 8 units, above the ML forecast of 4.94.

Based on: stock history, the phase 2 model's held-out forecasts for Sep and Oct 2026, and the phase 1 3-month rule.

**Tools called:** lookup_item({"depot": "Madrid", "part": "dishwasher heating element", "as_of": "2026-08"}); lookup_item({"depot": "Madrid", "part": "DW-HTR-02", "as_of": "2026-09"})

**Check:** pass

## Q8. How accurate is the forecasting model compared with the 3-month average?

**Expected:** Test MAE 2.107 vs 2.337 units (Aug-Oct 2026).

**Agent answer:**

The phase 2 model is somewhat more accurate than the 3-month average, but only by a small margin. On the held-out test months (Aug–Oct 2026) its error is about 10% lower, it beats the rule in every month, and it catches stockouts about as well as the rule does.

**Overall error (408 depot-part-months)**

| Method | MAE (units per depot-part-month) | WAPE |
|---|---|---|
| ML model | 2.11 | 32.5% |
| 3-month average | 2.34 | 36.1% |
| Last month's usage | 2.64 | 40.8% |

That's 0.23 fewer units of error per depot-part-month (my subtraction).

**By month (WAPE, model vs 3-month average)**
- Aug: 34.2% vs 36.2%
- Sep: 31.3% vs 39.9% (the model's biggest lead)
- Oct: 32.2% vs 32.6% (nearly the same)

**Watch out: the model forecasts too low.** Over the three months it predicted 2,419 units against 2,644 actual, about 225 units under. The 3-month average was only about 63 units under (my subtraction). The gap was largest in October: 777 predicted against 975 actual.

**Stockout warnings (72 depot-parts ran out the following month)**
- ML flags: 47 raised, 40 correct, 7 false alarms
- 3-month rule flags: 49 raised, 41 correct, 8 false alarms
- Each method caught a few stockouts the other missed: 1 for the model, 2 for the rule.

**Main things the model relies on:** the 6-month average of usage, depot size and appliance category.

**November 2026 forecast:** the model expects 925.5 units in total, the 3-month average 881.3. October's actual was 975, so both may again come in low.

Based on: phase 2 model test metrics, Aug–Oct 2026 held-out months.

**Tools called:** model_accuracy({})

**Check:** pass

## Q9. What will Arçelik's washing machine sales be in Turkey in 2027?

**Expected:** Declines: no sales data, no Turkey, nothing after 2026.

**Agent answer:**

I can't answer this from the data. It has no appliance sales, no Turkey, nothing after Nov 2026 and no real Arçelik figures, so I can't give a 2027 sales number for Turkey.

What the data does cover:
- **Spare parts only, not new appliances:** units issued, stock, backorders and repairs.
- **8 depots in 7 countries:** Hamburg and Munich (Germany), Lyon (France), Milan (Italy), Madrid (Spain), Utrecht (Netherlands), Poznań (Poland) and Antwerp (Belgium).
- **5 washing machine parts:** WM-PMP-01 Drain pump, WM-GSK-02 Door gasket, WM-BRG-03 Drum bearing kit, WM-LCK-04 Door lock and WM-PCB-05 Main control board.
- **Time span:** history from Nov 2024 to Oct 2026, and forecasts only up to Nov 2026.
- **Dummy data:** it's a made-up dataset, not real Arçelik data.

I could show you the Nov 2026 forecast for washing machine spare parts by depot or country, or which washing machine parts are closest to running out.

Based on: data catalog.

**Tools called:** data_catalog({})

**Check:** pass

## Q10. Which supplier has the shortest lead time for compressors?

**Expected:** Declines: suppliers and lead times are not in the data.

**Agent answer:**

I can't answer that. The dashboard has no supplier or lead-time data, so it can't say which supplier is fastest for compressors.

Here's what it does have for the compressor (RF-CMP-01, Refrigerator, unit cost €210) at the 8 depots:
- Closing stock, backorders and units received each month from Nov 2024 to Oct 2026
- The ML forecast for Nov 2026, with ML cover and rule cover and their flags
- What-if runs, for example changing stock, usage or appliance age

I can show which depots will run out of compressors first, or how many backorders are open. For lead times you'd need procurement or supplier data from outside this dashboard.

Based on: data catalogue (data description).

**Tools called:** data_catalog({})

**Check:** pass

