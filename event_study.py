"""Event study: market reaction to layoffs attributed to AI (US vs Europe).

Method (MacKinlay 1997): market model estimated on trading days [-250,-30],
abnormal returns AR = R - (a + b*Rm) over [-10,+10], CARs over standard windows,
cross-sectional t-test and BMP (Boehmer-Musumeci-Poulsen 1991) standardized test,
plus a Welch test of the US-Europe difference.

The sample is read from events.csv (the single source of truth). Only rows whose
announcement_date is a full YYYY-MM-DD date are used.

Benchmarks: ^GSPC for region US, ^STOXX (STOXX Europe 600) for region Europe.
If ^STOXX returns no data, ^STOXX50E (Euro STOXX 50) is used instead and the
substitution is reported.

Input: prices/<TICKER>.csv with columns Date, Close, Adj Close (written by --fetch).
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

BASE = Path(__file__).parent
PR = BASE / "prices"
EVENTS_CSV = BASE / "events.csv"

BENCHMARK = {"US": "^GSPC", "Europe": "^STOXX"}
FALLBACK = {"^STOXX": "^STOXX50E"}
# Robustness (a): local index by listing venue (ticker suffix)
LOCAL_INDEX = {".DE": "^GDAXI", ".AS": "^AEX", ".L": "^FTSE", ".HE": "^OMXH25", ".OL": "OBX.OL"}
ALT_EST_WIN = (-120, -11)      # robustness (c)

EST_WIN = (-250, -30)          # estimation window, trading days relative to day 0 (inclusive)
W = 10                         # event window [-W, +W]
WINDOWS = {"[0]": (0, 0), "[-1,+1]": (-1, 1), "[0,+5]": (0, 5), "[-5,+5]": (-5, 5), "[0,+10]": (0, 10),
           "[-5,-1]": (-5, -1)}  # last one is a diagnostic: pre-announcement drift

NOTES = []                     # messages about substitutions and skipped rows, saved to results.json


def note(msg):
    if msg in NOTES:
        return
    print("NOTE:", msg)
    NOTES.append(msg)


# --------------------------------------------------------------------------- sample
def load_events(path=EVENTS_CSV, include_unverified=False):
    """Read events.csv. Keep rows whose announcement_date is a full YYYY-MM-DD date.

    Day 0 is the `day0` column (the next trading day when the news broke after the
    close); it defaults to announcement_date. Per AGENTS.md only rows with
    date_status 'Confirmed' enter the main run; include_unverified=True keeps the rest.
    """
    ev = pd.read_csv(path, dtype=str).fillna("")
    full = ev.announcement_date.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    for _, r in ev[~full].iterrows():
        note(f"skipped {r.company}: announcement_date '{r.announcement_date}' is not a full date")
    ev = ev[full].copy()
    if "day0" not in ev:
        ev["day0"] = ""
    ev.loc[ev.day0 == "", "day0"] = ev.announcement_date
    unconfirmed = ev[ev.date_status != "Confirmed"]
    for _, r in unconfirmed.iterrows():
        verb = "included" if include_unverified else "excluded"
        note(f"{verb} {r.company} ({r.announcement_date}): date_status is '{r.date_status}'")
    if not include_unverified:
        ev = ev[ev.date_status == "Confirmed"]
    return ev.to_dict("records")


# --------------------------------------------------------------------------- prices
def pfile(t):
    return PR / f"{t.replace('^', '_')}.csv"


def has_data(t):
    f = pfile(t)
    return f.exists() and len(pd.read_csv(f)) > 0


def resolve_benchmark(region):
    """Region benchmark, with the ^STOXX -> ^STOXX50E fallback when ^STOXX has no data."""
    bm = BENCHMARK[region]
    if not has_data(bm) and bm in FALLBACK:
        fb = FALLBACK[bm]
        msg = f"{bm} returned no data; using {fb} as the {region} benchmark"
        if msg not in NOTES:
            note(msg)
        return fb
    return bm


DATA_LOG = {}                  # per-ticker download record, saved to results.json


def download(t, start):
    import yfinance as yf
    d = yf.download(t, start=start, auto_adjust=False, progress=False)
    if d is None or d.empty:
        return False
    d.columns = [c[0] if isinstance(c, tuple) else c for c in d.columns]
    cols = ["Date", "Close"] + (["Adj Close"] if "Adj Close" in d.columns else [])
    d.reset_index()[cols].dropna().to_csv(pfile(t), index=False)
    print(f"saved {t}: {len(d)} rows, last {d.index[-1].date()}")
    DATA_LOG[t] = dict(rows=len(d), first=str(d.index[0].date()), last=str(d.index[-1].date()),
                       field="Adj Close" if "Adj Close" in cols else "Close",
                       downloaded_utc=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M"),
                       source=f"Yahoo Finance via yfinance {yf.__version__}")
    return True


def fetch(events, extra=()):
    """Download daily prices with yfinance (always refreshed, so the latest data is used)."""
    PR.mkdir(exist_ok=True)
    first = min(pd.Timestamp(e["day0"]) for e in events)
    start = (first - pd.Timedelta(days=500)).strftime("%Y-%m-%d")   # room for [-250,-30]
    tickers = {e["ticker"] for e in events} | {BENCHMARK[e["region"]] for e in events} | set(extra)
    for t in sorted(tickers):
        if not download(t, start):
            print("no data:", t)
            if t in FALLBACK:
                note(f"{t} returned no data from yfinance; downloading {FALLBACK[t]} instead")
                download(FALLBACK[t], start)


def load(t):
    df = pd.read_csv(pfile(t), parse_dates=["Date"]).set_index("Date").sort_index()
    col = "Adj Close" if "Adj Close" in df else "Close"
    return df[col].astype(float).pct_change().dropna()


# --------------------------------------------------------------------------- one event
def one(e, bm, est_win=EST_WIN):
    """Market-model abnormal returns for one event. Returns None if data are insufficient."""
    r, m = load(e["ticker"]), load(bm)
    d = pd.concat([r, m], axis=1, join="inner").dropna()
    d.columns = ["r", "m"]
    pos = d.index.searchsorted(pd.Timestamp(e["day0"]))   # first common trading day on/after day 0
    if pos >= len(d):
        return None
    i = pos
    lo, hi = est_win
    if i + lo < 0 or i + W >= len(d):
        return None
    est = d.iloc[i + lo:i + hi + 1]
    b, a = np.polyfit(est.m, est.r, 1)
    resid = est.r - (a + b * est.m)
    T = len(est)
    s = np.sqrt((resid ** 2).sum() / (T - 2))
    ev = d.iloc[i - W:i + W + 1].copy()
    ev["ar"] = ev.r - (a + b * ev.m)
    ev["t"] = range(-W, W + 1)
    # prediction-error-corrected standard deviation of each AR (used by BMP)
    mm, sxx = est.m.mean(), ((est.m - est.m.mean()) ** 2).sum()
    ev["sd"] = s * np.sqrt(1 + 1 / T + (ev.m - mm) ** 2 / sxx)
    ev["sar"] = ev.ar / ev.sd
    meta = {k: e.get(k, "") for k in ("announcement_date", "announcement_time", "hq", "sector", "jobs_cut",
                                      "pct_workforce", "ai_wording", "confound", "confound_window",
                                      "date_status", "source", "source_url", "verification_note")}
    out = dict(company=e["company"], region=e["region"], ticker=e["ticker"], benchmark=bm,
               date=str(d.index[i].date()), **meta, alpha=float(a), beta=float(b), sigma=float(s), n_est=T,
               raw_day0=float(ev.r.iloc[W]), mkt_day0=float(ev.m.iloc[W]), ar_day0=float(ev.ar.iloc[W]),
               ar=ev.ar.tolist(), car_path=ev.ar.cumsum().tolist())
    for k, (x, y) in WINDOWS.items():
        seg = ev[(ev.t >= x) & (ev.t <= y)]
        out[f"CAR{k}"] = float(seg.ar.sum())
        out[f"SCAR{k}"] = float(seg.sar.sum() / np.sqrt(len(seg)))
    return out


# --------------------------------------------------------------------------- tests
def tests(df, col):
    x, z = df[f"CAR{col}"], df[f"SCAR{col}"]
    n = len(x)
    t_cs = x.mean() / (x.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    t_bmp = z.mean() / (z.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    return dict(n=n, mean=x.mean(), median=x.median(), pos=(x > 0).mean(),
                t_cs=t_cs, p_cs=2 * stats.t.sf(abs(t_cs), n - 1) if n > 1 else np.nan,
                t_bmp=t_bmp, p_bmp=2 * stats.t.sf(abs(t_bmp), n - 1) if n > 1 else np.nan)


def summarise(df):
    summ = []
    for col in WINDOWS:
        for reg in ["All", "US", "Europe"]:
            sub = df if reg == "All" else df[df.region == reg]
            if len(sub):
                summ.append(dict(window=col, group=reg, **tests(sub, col)))
        us, eu = df[df.region == "US"][f"CAR{col}"], df[df.region == "Europe"][f"CAR{col}"]
        if len(us) > 1 and len(eu) > 1:
            t, p = stats.ttest_ind(us, eu, equal_var=False)
            mw = stats.mannwhitneyu(us, eu, alternative="two-sided").pvalue
            summ.append(dict(window=col, group="US minus Europe", n=len(us) + len(eu),
                             mean=us.mean() - eu.mean(), median=us.median() - eu.median(), t_cs=t, p_cs=p,
                             p_mw=mw))
    return pd.DataFrame(summ)


def paths(df):
    """Average CAR path per group with 95% confidence bands (cross-sectional s.e.)."""
    out = {}
    for reg in ["US", "Europe", "All"]:
        sub = df if reg == "All" else df[df.region == reg]
        if len(sub) < 2:
            continue
        P = np.vstack(sub.car_path.values)
        n = len(P)
        mean, se = P.mean(0), P.std(0, ddof=1) / np.sqrt(n)
        q = stats.t.ppf(0.975, n - 1)
        out[reg] = dict(n=n, mean=mean.tolist(), lo=(mean - q * se).tolist(), hi=(mean + q * se).tolist())
    return out


def run(events, est_win=EST_WIN, bench=None):
    """Run the event study on a list of event dicts. bench(e) -> benchmark ticker."""
    bench = bench or (lambda e: resolve_benchmark(e["region"]))
    res = []
    for e in events:
        if not has_data(e["ticker"]):
            note(f"no price data for {e['company']} ({e['ticker']}); event dropped")
            continue
        bm = bench(e)
        if not has_data(bm):
            note(f"no price data for benchmark {bm}; {e['company']} dropped")
            continue
        o = one(e, bm, est_win)
        if o is None:
            note(f"insufficient data around {e['company']} {e['day0']}; event dropped")
            continue
        res.append(o)
    df = pd.DataFrame(res)
    return df, summarise(df), paths(df)


def provenance():
    """Where the price data came from: the --fetch log if available, else the CSV files on disk."""
    log = json.load(open(PR / "download_log.json")) if (PR / "download_log.json").exists() else {}
    log.update(DATA_LOG)
    if DATA_LOG:
        json.dump(log, open(PR / "download_log.json", "w"), indent=1)
    return log


def local_bench(e):
    """Local index for European firms (DAX, AEX, FTSE 100, OMX Helsinki 25, OBX); US unchanged."""
    if e["region"] == "Europe":
        for suf, idx in LOCAL_INDEX.items():
            if e["ticker"].endswith(suf):
                return idx
    return resolve_benchmark(e["region"])


def robustness(events, events_all):
    specs = {}

    def add(key, label, desc, evs, **kw):
        df, S, P = run(evs, **kw)
        cols = ["company", "region", "benchmark", "date", "beta", "ar_day0"] + [f"CAR{w}" for w in WINDOWS]
        specs[key] = dict(label=label, description=desc, summary=S.to_dict("records"), paths=P,
                          events=df[cols].to_dict("records"))

    add("local", "(a) European firms vs local index",
        "DAX for German, AEX for Dutch, FTSE 100 for UK, OMX Helsinki 25 for Finnish and OBX for Norwegian "
        "listings; US firms keep the S&P 500.", events, bench=local_bench)
    clean = [e for e in events if not e.get("confound")]
    add("no_confound", "(b) Without same-day confounded events",
        "Drops events with other price-relevant news on day 0 (results, capital markets days, investor events, "
        "the UniCredit offer, a CTO departure).", clean)
    cleaner = [e for e in clean if not e.get("confound_window")]
    add("no_confound_window", "(b') Also without results inside [-5,+10]",
        "Additionally drops events whose quarterly results (8-K Item 2.02) or a podcast/memo fall inside the "
        "event window.", cleaner)
    add("est120", "(c) Estimation window [-120,-11]",
        "Market model re-estimated on trading days -120 to -11 instead of -250 to -30.", events, est_win=ALT_EST_WIN)
    add("all_dates", "Sensitivity: including unverified dates",
        "Adds the events whose date could not be confirmed by a primary source (date_status 'To verify'); "
        "AGENTS.md keeps them out of the main run.", events_all)
    return specs


def main():
    events = load_events(include_unverified="--include-unverified" in sys.argv)
    events_all = load_events(include_unverified=True)
    if "--fetch" in sys.argv:
        fetch(events_all, extra=LOCAL_INDEX.values())
    df, S, P = run(events)
    rob = robustness(events, events_all)
    json.dump(dict(events=df.to_dict("records"), summary=S.to_dict("records"), paths=P,
                   tdays=list(range(-W, W + 1)), notes=NOTES, data=provenance(), robustness=rob,
                   method=dict(est_win=list(EST_WIN), alt_est_win=list(ALT_EST_WIN), local_index=LOCAL_INDEX,
                               event_win=[-W, W], windows=WINDOWS,
                               model="market model, OLS", returns="simple daily returns on adjusted close")),
              open(BASE / "results.json", "w"), indent=1, default=float)
    pd.set_option("display.width", 200)
    print(df[["company", "region", "date", "benchmark", "beta", "raw_day0", "CAR[0]", "CAR[-1,+1]",
              "CAR[0,+5]", "CAR[0,+10]"]].round(4).to_string())
    print(S.round(4).to_string())


if __name__ == "__main__":
    main()
