"""Export results.json as flat tables for the interactive dashboard (Claude artifact).

    python export_dashboard_data.py [out_dir]

Writes JSON files of the form {"rows": [...], "meta": [...]} to out_dir (default: dashboard_data/).
Percentages are in percent units, rounded to the precision the dashboard shows; results.json keeps
full precision. Each file's meta carries the code that produced it, so a reader can check the numbers.
"""
import json, sys
from pathlib import Path
import numpy as np

BASE = Path(__file__).parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "dashboard_data"
R = json.load(open(BASE / "results.json"))
WINDOWS = ["[0]", "[-1,+1]", "[0,+5]", "[-5,+5]", "[0,+10]", "[-5,-1]"]
WID = {"[0]": "w0", "[-1,+1]": "m1p1", "[0,+5]": "0p5", "[-5,+5]": "m5p5", "[0,+10]": "0p10", "[-5,-1]": "m5m1"}
GID = {"US": "US", "Europe": "EU", "All": "All", "US minus Europe": "Diff"}
WKEY = {"[0]": "car_0", "[-1,+1]": "car_m1_p1", "[0,+5]": "car_0_p5", "[-5,+5]": "car_m5_p5",
        "[0,+10]": "car_0_p10", "[-5,-1]": "car_m5_m1"}
SPECS = {"main": "Main specification"} | {k: v["label"] for k, v in R["robustness"].items()}


def r(x, d):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def tq(df):
    from scipy import stats
    return float(stats.t.ppf(0.975, df))


def meta(extra):
    dl = R.get("data", {})
    when = max((v["downloaded_utc"] for v in dl.values()), default="")
    return [{"label": "event_study.py", "value": (BASE / "event_study.py").read_text(), "type": "code", "lang": "python"},
            {"label": "export_dashboard_data.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
            {"label": "Input", "value": "events.csv (event sample) and daily prices from Yahoo Finance via yfinance, "
                                        f"adjusted close, downloaded {when} UTC"},
            {"label": "Estimation window", "value": f"{R['method']['est_win']} trading days; robustness {R['method']['alt_est_win']}"}] + extra


def dump(name, rows, extra=()):
    OUT.mkdir(exist_ok=True)
    json.dump({"rows": rows, "meta": meta(list(extra))}, open(OUT / f"{name}.json", "w"), ensure_ascii=False, allow_nan=False)
    print(f"{name}.json: {len(rows)} rows")


# per-event results (main specification)
ev = []
for e in R["events"]:
    row = dict(company=e["company"], region=e["region"], ticker=e["ticker"], benchmark=e["benchmark"], day0=e["date"],
               beta=r(e["beta"], 2), alpha_pct=r(e["alpha"] * 100, 3), sigma_pct=r(e["sigma"] * 100, 2), n_est=e["n_est"],
               raw0_pct=r(e["raw_day0"] * 100, 2), mkt0_pct=r(e["mkt_day0"] * 100, 2), ar0_pct=r(e["ar_day0"] * 100, 2),
               same_day_news=e["confound"] or None)
    for w in WINDOWS:
        row[WKEY[w]] = r(e[f"CAR{w}"] * 100, 2)
    ev.append(row)
dump("event_results", ev)

# per-event CAR paths, long form
ep = [dict(company=e["company"], region=e["region"], day=t, car_pct=r(v * 100, 2))
      for e in R["events"] for t, v in zip(R["tdays"], e["car_path"])]
dump("event_paths", ep)

# average paths with 95% bands, every specification
specs = {"main": dict(paths=R["paths"], summary=R["summary"])} | R["robustness"]
ap = []
for k, sp in specs.items():
    for g, p in sp["paths"].items():
        for i, t in enumerate(R["tdays"]):
            ap.append(dict(spec=k, group=g, day=t, n=p["n"], mean_pct=r(p["mean"][i] * 100, 2),
                           lo_pct=r(p["lo"][i] * 100, 2), hi_pct=r(p["hi"][i] * 100, 2)))
dump("car_paths", ap)

# test statistics, every specification, window and group
ts = []
for k, sp in specs.items():
    for s in sp["summary"]:
        n = int(s["n"])
        ci_lo = ci_hi = None
        if s["group"] != "US minus Europe" and n > 1 and s.get("t_cs") and np.isfinite(s["t_cs"]) and s["t_cs"] != 0:
            se = abs(s["mean"] / s["t_cs"])
            ci_lo, ci_hi = r((s["mean"] - tq(n - 1) * se) * 100, 2), r((s["mean"] + tq(n - 1) * se) * 100, 2)
        ts.append(dict(id=f"{k}.{WID[s['window']]}.{GID[s['group']]}", spec=k, spec_label=SPECS[k], window=s["window"],
                       group=s["group"], n=n, mean_pct=r(s["mean"] * 100, 2), median_pct=r(s.get("median", np.nan) * 100, 2),
                       pos_pct=r(s.get("pos", np.nan) * 100, 0), t=r(s.get("t_cs", np.nan), 2), p=r(s.get("p_cs", np.nan), 3),
                       bmp=r(s.get("t_bmp", np.nan), 2), p_bmp=r(s.get("p_bmp", np.nan), 3), p_mw=r(s.get("p_mw", np.nan), 3),
                       ci_lo_pct=ci_lo, ci_hi_pct=ci_hi))
dump("tests", ts, [{"label": "Specifications", "value": "; ".join(f"{k}: {v}" for k, v in SPECS.items())}])

# price data provenance
pdl = [dict(ticker=t, source=v["source"], field=v["field"], first=v["first"], last=v["last"], rows=v["rows"],
            downloaded_utc=v["downloaded_utc"]) for t, v in sorted(R.get("data", {}).items())]
dump("price_data", pdl)

# the event sample with its primary sources (events.csv, all rows, including those not used)
import csv
used = {e["company"] for e in R["events"]}
smp = []
for e in csv.DictReader(open(BASE / "events.csv", encoding="utf-8")):
    e = {k: (v.strip() or None) for k, v in e.items()}
    e["in_main_run"] = "Yes" if e["company"] in used else "No"
    smp.append(e)
dump("sample", smp, [{"label": "File", "value": "events.csv, the single source of truth for the sample"}])

# pipeline notes (fallbacks, exclusions, download issues)
notes = [n for n in R.get("notes", []) if not n.startswith("included ")]  # "included" lines belong to the all-dates check
dump("run_notes", [dict(i=i + 1, note=n) for i, n in enumerate(notes)])

# power: minimum detectable mean CAR[-1,+1] (two-sided one-sample t-test, 5% level, 80% power)
from scipy import stats
pw = []
for g in ["US", "Europe"]:
    x = np.array([e["CAR[-1,+1]"] for e in R["events"] if e["region"] == g])
    n, sd = len(x), x.std(ddof=1)
    mde = (stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.80, n - 1)) * sd / np.sqrt(n)
    pw.append(dict(region=g, n=n, sd_pct=r(sd * 100, 2), mde_pct=r(mde * 100, 1)))
dump("power", pw, [{"label": "Formula", "value": "MDE = (t(0.975, n-1) + t(0.80, n-1)) * sd(CAR[-1,+1]) / sqrt(n)"}])
