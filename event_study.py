"""Event study: market reaction to layoffs attributed to AI (US vs Europe).

Method (MacKinlay 1997): market model estimated on [-250,-30] trading days,
abnormal returns AR = R - (a + b*Rm) over [-10,+10], CARs over standard windows,
cross-sectional t-test and BMP (Boehmer-Musumeci-Poulsen 1991) standardized test,
plus a Welch test of the US-Europe difference.

Input: prices/<TICKER>.csv with columns Date, Close (Adj Close if available).
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).parent
PR = BASE / "prices"

# company, region, date, ticker, benchmark
EVENTS = [
    ("Lufthansa", "Europe", "2025-09-29", "LHA.DE", "^STOXX"),
    ("ABN AMRO", "Europe", "2025-11-25", "ABN.AS", "^STOXX"),
    ("Commerzbank", "Europe", "2026-05-08", "CBK.DE", "^STOXX"),
    ("Allianz", "Europe", "2026-07-08", "ALV.DE", "^STOXX"),
    ("Barclays", "Europe", "2026-10-22", "BARC.L", "^STOXX"),
    ("Salesforce", "US", "2025-09-02", "CRM", "^GSPC"),
    ("Amazon", "US", "2025-10-28", "AMZN", "^GSPC"),
    ("Pegasystems", "US", "2026-01-07", "PEGA", "^GSPC"),
    ("Pinterest", "US", "2026-01-26", "PINS", "^GSPC"),
    ("Block", "US", "2026-02-26", "XYZ", "^GSPC"),
    ("Atlassian", "US", "2026-03-11", "TEAM", "^GSPC"),
    ("Snap", "US", "2026-04-16", "SNAP", "^GSPC"),
    ("Vertex", "US", "2026-04-28", "VERX", "^GSPC"),
    ("Coinbase", "US", "2026-05-05", "COIN", "^GSPC"),
    ("Freshworks", "US", "2026-05-05", "FRSH", "^GSPC"),
    ("Cloudflare", "US", "2026-05-07", "NET", "^GSPC"),
    ("Cisco", "US", "2026-05-13", "CSCO", "^GSPC"),
    ("Groupon", "US", "2026-05-21", "GRPN", "^GSPC"),
    ("SentinelOne", "US", "2026-05-28", "S", "^GSPC"),
    ("Oracle", "US", "2026-06-22", "ORCL", "^GSPC"),
    ("Elastic", "US", "2026-06-23", "ESTC", "^GSPC"),
    ("Zscaler", "US", "2026-09-01", "ZS", "^GSPC"),
]
EST, GAP, W = 250, 30, 10
WINDOWS = {"[0]": (0, 0), "[-1,+1]": (-1, 1), "[0,+5]": (0, 5), "[-5,+5]": (-5, 5), "[0,+10]": (0, 10)}


def load(t):
    df = pd.read_csv(PR / f"{t.replace('^','_')}.csv", parse_dates=["Date"]).set_index("Date").sort_index()
    col = "Adj Close" if "Adj Close" in df else "Close"
    return df[col].astype(float).pct_change().dropna()


def one(name, region, date, tic, bm):
    r, m = load(tic), load(bm)
    d = pd.concat([r, m], axis=1, join="inner").dropna(); d.columns = ["r", "m"]
    d0 = d.index[d.index.searchsorted(pd.Timestamp(date))]  # first trading day on/after announcement
    i = d.index.get_loc(d0)
    if i - GAP - EST < 0 or i + W >= len(d):
        return None
    est = d.iloc[i - GAP - EST:i - GAP]
    b, a = np.polyfit(est.m, est.r, 1)
    s = np.std(est.r - (a + b * est.m), ddof=2)
    ev = d.iloc[i - W:i + W + 1].copy()
    ev["ar"] = ev.r - (a + b * ev.m); ev["t"] = range(-W, W + 1)
    out = dict(company=name, region=region, date=str(d0.date()), ticker=tic, alpha=a, beta=b, sigma=s,
               raw_day0=float(ev.r.iloc[W]), ar=ev.ar.tolist())
    for k, (x, y) in WINDOWS.items():
        seg = ev[(ev.t >= x) & (ev.t <= y)]
        out[f"CAR{k}"] = float(seg.ar.sum())
        out[f"SCAR{k}"] = float(seg.ar.sum() / (s * np.sqrt(len(seg))))
    return out


def tests(df, col):
    x = df[f"CAR{col}"]; z = df[f"SCAR{col}"]
    n = len(x)
    t_cs = x.mean() / (x.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    t_bmp = z.mean() / (z.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    return dict(n=n, mean=x.mean(), median=x.median(), pos=(x > 0).mean(),
                t_cs=t_cs, p_cs=2 * stats.t.sf(abs(t_cs), n - 1) if n > 1 else np.nan,
                t_bmp=t_bmp, p_bmp=2 * stats.t.sf(abs(t_bmp), n - 1) if n > 1 else np.nan)


def fetch():
    """Download daily prices with yfinance for every ticker that has no CSV yet."""
    import yfinance as yf
    PR.mkdir(exist_ok=True)
    for t in sorted({e[3] for e in EVENTS} | {e[4] for e in EVENTS}):
        f = PR / f"{t.replace('^','_')}.csv"
        if f.exists():
            continue
        d = yf.download(t, start="2024-06-01", auto_adjust=False, progress=False)
        if d.empty:
            print("no data:", t); continue
        d.columns = [c[0] if isinstance(c, tuple) else c for c in d.columns]
        d.reset_index()[["Date", "Close", "Adj Close"]].to_csv(f, index=False)
        print("saved", t, len(d))


def main():
    if "--fetch" in sys.argv:
        fetch()
    res =[o for e in EVENTS if (PR / f"{e[3].replace('^','_')}.csv").exists() for o in [one(*e)] if o]
    df = pd.DataFrame(res)
    summ = []
    for col in WINDOWS:
        for reg in ["All", "US", "Europe"]:
            sub = df if reg == "All" else df[df.region == reg]
            if len(sub): summ.append(dict(window=col, group=reg, **tests(sub, col)))
        us, eu = df[df.region == "US"][f"CAR{col}"], df[df.region == "Europe"][f"CAR{col}"]
        if len(us) > 1 and len(eu) > 1:
            t, p = stats.ttest_ind(us, eu, equal_var=False)
            summ.append(dict(window=col, group="US minus Europe", n=len(us) + len(eu), mean=us.mean() - eu.mean(), t_cs=t, p_cs=p))
    S = pd.DataFrame(summ)
    # average CAR paths
    paths = {}
    for reg in ["US", "Europe", "All"]:
        sub = df if reg == "All" else df[df.region == reg]
        if len(sub): paths[reg] = np.cumsum(np.vstack(sub.ar.values), axis=1).mean(axis=0).tolist()
    json.dump(dict(events=res, summary=S.to_dict("records"), paths=paths, tdays=list(range(-W, W + 1))),
              open(BASE / "results.json", "w"), indent=1, default=float)
    print(df[["company", "region", "date", "beta", "raw_day0", "CAR[0]", "CAR[-1,+1]", "CAR[0,+5]", "CAR[0,+10]"]].round(4).to_string())
    print(S.round(4).to_string())


if __name__ == "__main__":
    main()
