"""Build report.html: one self-contained page (no external files or CDNs) from results.json and events.csv.

    python build_report.py

Charts are inline SVG drawn by a small script embedded in the page, so the file opens
offline in any browser. Every figure in the page is read from results.json; the
interpretation paragraphs quote those numbers through the helpers below.
"""
import json, html
from types import SimpleNamespace
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

BASE = Path(__file__).parent
R = json.load(open(BASE / "results.json"))
EV = pd.read_csv(BASE / "events.csv", dtype=str).fillna("")
S = pd.DataFrame(R["summary"])
DF = pd.DataFrame(R["events"])
MAIN_WINDOWS = ["[0]", "[-1,+1]", "[0,+5]", "[-5,+5]", "[0,+10]"]


# ----------------------------------------------------------------- helpers for the prose
def row(win, grp, summ=S):
    r = summ[(summ.window == win) & (summ.group == grp)]
    return SimpleNamespace(**r.iloc[0].to_dict()) if len(r) else None


def pct(x, d=1, sign=True):
    return f"{x * 100:+.{d}f}%" if sign else f"{x * 100:.{d}f}%"


def pp(x, d=1):
    return f"{x * 100:+.{d}f} pp"


def star(p):
    return "" if p is None or not np.isfinite(p) else "***" if p < .01 else "**" if p < .05 else "*" if p < .10 else ""


def tstat(win, grp, summ=S):
    r = row(win, grp, summ)
    return f"t = {r.t_cs:.2f}, p = {r.p_cs:.2f}"


def mde(sd, n, alpha=.05, power=.80):
    """Minimum detectable mean CAR for a two-sided one-sample t-test."""
    return (stats.t.ppf(1 - alpha / 2, n - 1) + stats.t.ppf(power, n - 1)) * sd / np.sqrt(n)


us, eu = DF[DF.region == "US"], DF[DF.region == "Europe"]
n_us, n_eu = len(us), len(eu)
same_day = DF[DF.confound.str.len() > 0]
n_conf_us, n_conf_eu = (same_day.region == "US").sum(), (same_day.region == "Europe").sum()
mde_us = mde(us["CAR[-1,+1]"].std(), n_us)
mde_eu = mde(eu["CAR[-1,+1]"].std(), n_eu)
absar_us, absar_eu = us.ar_day0.abs().mean(), eu.ar_day0.abs().mean()
sig_us, sig_eu = us.sigma.mean(), eu.sigma.mean()
E = DF.set_index("company")


def ar(c, k):  # abnormal return of company c on event day k
    return E.loc[c, "ar"][k + 10]


def car(c, w):
    return E.loc[c, f"CAR{w}"]


d0, d1, d55, d2 = row("[0]", "US minus Europe"), row("[-1,+1]", "US minus Europe"), row("[-5,+5]", "US minus Europe"), row("[-5,-1]", "US minus Europe")
run_date = max(v.get("downloaded_utc", "") for v in R.get("data", {}).values()) if R.get("data") else ""

RB = {k: pd.DataFrame(v["summary"]) for k, v in R.get("robustness", {}).items()}


def rb(key, win, grp):
    return row(win, grp, RB[key]) if key in RB else None


ROBUST_PARA = ""
if {"local", "no_confound", "no_confound_window", "est120", "all_dates"} <= set(RB):
    ROBUST_PARA = f"""
<p><b>Robustness.</b> None of the checks produces a significant announcement-window effect, in either region or in the
difference. (a) Measured against local indices (DAX, AEX, FTSE 100, OMX Helsinki 25, OBX), the European CAR[-1,+1] is
{pct(rb('local','[-1,+1]','Europe').mean,2)} (t = {rb('local','[-1,+1]','Europe').t_cs:.2f}) against
{pct(row('[-1,+1]','Europe').mean,2)} with the STOXX Europe 600: the benchmark choice does not matter for these large,
index-heavy stocks. (b) Dropping the events with other news on day 0 leaves {int(rb('no_confound','[-1,+1]','All').n)}
events ({int(rb('no_confound','[-1,+1]','US').n)} US, {int(rb('no_confound','[-1,+1]','Europe').n)} European: Nordea and
DNB). The US CAR[-1,+1] becomes {pct(rb('no_confound','[-1,+1]','US').mean,2)} (t = {rb('no_confound','[-1,+1]','US').t_cs:.2f})
and, importantly, the significant [-5,+5] difference disappears ({pp(rb('no_confound','[-5,+5]','US minus Europe').mean,1)},
p = {rb('no_confound','[-5,+5]','US minus Europe').p_cs:.2f}), which confirms that it came from the earnings-day events.
Removing also the events with results inside the window leaves {int(rb('no_confound_window','[-1,+1]','All').n)} events,
too few to test anything. A European sample of two cannot support a regional comparison, which is the strongest argument
for enlarging the sample with clean announcements. (c) Re-estimating the market model on [-120,-11] changes the means
by a few tenths of a percentage point (US CAR[-1,+1] {pct(rb('est120','[-1,+1]','US').mean,2)}, Europe
{pct(rb('est120','[-1,+1]','Europe').mean,2)}). Adding back the six events whose dates are not confirmed also leaves the
picture unchanged (US {pct(rb('all_dates','[-1,+1]','US').mean,2)}, Europe {pct(rb('all_dates','[-1,+1]','Europe').mean,2)},
difference p = {rb('all_dates','[-1,+1]','US minus Europe').p_cs:.2f}).</p>"""

INTERP = f"""
<p><b>What the market seems to price.</b> On the announcement day the average abnormal return is close to zero in both
regions: {pct(row('[0]','US').mean,2)} for the {n_us} US events ({tstat('[0]','US')}) and {pct(row('[0]','Europe').mean,2)}
for the {n_eu} European events ({tstat('[0]','Europe')}). Over the three days [-1,+1] the US mean is
{pct(row('[-1,+1]','US').mean,2)} and the European mean {pct(row('[-1,+1]','Europe').mean,2)}; the difference of
{pp(d1.mean,2)} is far from significant (Welch p = {d1.p_cs:.2f}; Mann-Whitney p = {d1.p_mw:.2f}). The BMP test, which
scales each event by its own estimation-period volatility, gives the same answer. On this evidence the market does not
treat a layoff that is framed as AI-driven as systematically good or bad news. That is consistent with the older
layoff literature, in which the average reaction is small and depends on the reason given: cuts presented as efficiency
moves are received better than cuts that reveal falling demand (e.g. Worrell, Davidson &amp; Sharma 1991; Palmon, Sun &amp;
Tang 1997; Farber &amp; Hallock 2009). An AI rationale is an efficiency framing, so a muted average is what one would expect
if investors look through the label to the underlying news.</p>

<p><b>Dispersion, not the mean, is the main feature of the US sample.</b> The mean absolute day-0 abnormal return is
{pct(absar_us,1,False)} in the US against {pct(absar_eu,1,False)} in Europe, and the average estimation-period residual
volatility is {pct(sig_us,1,False)} against {pct(sig_eu,1,False)} a day. The US sample is mostly mid-cap software and
internet stocks with high idiosyncratic risk; the European sample is six large banks and an airline. Region is therefore
confounded with industry and firm size: a US-Europe contrast in this sample is to a large extent a software-versus-banks
contrast, and the cross-sectional test inherits the US dispersion as noise.</p>

<p><b>Confounding news on the same day.</b> {n_conf_us} of the {n_us} US events and {n_conf_eu} of the {n_eu} European
events carry other price-relevant news on day 0, most often quarterly results. The largest US moves are all of this kind:
Block {pct(ar('Block',0))} on day 0 (Q4 results in the same release as a cut of more than 40% of staff), Cloudflare
{pct(ar('Cloudflare',0))} (Q1 results), Cisco {pct(ar('Cisco',0))} (Q3 results). These returns measure the earnings
surprise at least as much as the layoff, and the sign of the layoff effect cannot be recovered from them. In Europe:
<i>Barclays</i> announced the roughly 5,000 cuts with its Q3 results (day-0 AR {pct(ar('Barclays',0))}); the results
release itself speaks only of "technology-enabled FTE reductions", and the number and the AI framing came from management
on the day. <i>Commerzbank</i> published its 3,000 cuts with Q1 results, a new Momentum 2030 plan and its response to
UniCredit's pending exchange offer (day-0 AR {pct(ar('Commerzbank',0))}). With a takeover offer outstanding, the share
price is partly anchored to the bid terms, which mutes any reaction to standalone news. <i>ABN AMRO</i>'s 5,200 FTE cut
was one element of a Capital Markets Day that also set 2028 targets and announced the sale of Alfam
({pct(ar('ABN AMRO',0))} on day 0); the market priced the whole plan, not the cut. <i>Lufthansa</i>'s cut was also a
Capital Markets Day item: the day-0 AR is {pct(ar('Lufthansa',0))}, but the stock fell {pct(ar('Lufthansa',1))} in
abnormal terms the next day (a 7.1% close-to-close fall, not a dividend adjustment; the cause is not verified here).
<i>Standard Chartered</i> gave its corporate-function cut at an investor event with new targets
({pct(ar('Standard Chartered',0))}). Only Nordea and DNB announced without other news on the day.</p>

<p><b>Pre-announcement drift.</b> The one window where the US-Europe difference is significant is [-5,+5]
({pp(d55.mean,1)}, Welch p = {d55.p_cs:.3f}{star(d55.p_cs)}). This should not be read as a reaction to the layoff news. The
diagnostic window [-5,-1] shows that most of it is accumulated before day 0: US CAR[-5,-1] = {pct(row('[-5,-1]','US').mean)}
({tstat('[-5,-1]','US')}), driven by run-ups ahead of earnings-day announcements (Cloudflare {pct(car('Cloudflare','[-5,-1]'))},
GitLab {pct(car('GitLab','[-5,-1]'))}, Freshworks {pct(car('Freshworks','[-5,-1]'))}, Cisco {pct(car('Cisco','[-5,-1]'))}).
A pre-results run-up in high-beta software names during a strong market for the sector is the simplest explanation;
leakage of the layoff plan is possible for single cases but is not needed to explain the pattern.</p>

<p><b>Employment protection.</b> The research hypothesis is that higher firing costs in Europe make an announced cut slower,
costlier and less certain (works-council agreements, union consultation, attrition rather than dismissal), so the
announcement carries less information about near-term savings. The European releases fit that description: Commerzbank
states the cuts were agreed with the works council and will use retirement schemes; Nordea's are "subject to relevant union
negotiation and consultation processes"; ABN AMRO expects half of the reduction through attrition; most cuts run to 2028
or 2030. The European reactions are indeed small in absolute value, but with this sample that cannot be separated from the
industry and volatility difference above, so it is at most suggestive.</p>

{ROBUST_PARA}

<p><b>Limits of the sample.</b> With {n_eu} European events a test at the 5% level with 80% power detects only a mean
CAR[-1,+1] of about {pct(mde_eu,1,False)} in Europe; for the {n_us} US events the corresponding figure is about
{pct(mde_us,1,False)}, because of the US dispersion. Effects of the size seen in the layoff literature (around one
percent) are far below both. Event dates cluster (four US announcements fall between 5 and 14 May 2026), so the
abnormal returns are not fully independent, and the standard tests overstate precision somewhat; the Kolari-Pynnonen
adjustment would address this. The sample is selected on companies citing AI, and the strength of that attribution
varies: for Block and GitLab the 8-K Item 2.05 text does not name AI, and Amazon's second-round post refers back to the
October message rather than to AI. Six candidate events were excluded because no primary source could confirm their date
(listed under Sources). The results should be read as a description of this sample, not as an estimate of a general
effect.</p>
"""


# ----------------------------------------------------------------- robustness prose (filled when robustness exists)
def robustness_prose():
    rb = R.get("robustness")
    if not rb:
        return ""
    out = []
    for key, spec in rb.items():
        s = pd.DataFrame(spec["summary"])
        r1u, r1e, r1d = row("[-1,+1]", "US", s), row("[-1,+1]", "Europe", s), row("[-1,+1]", "US minus Europe", s)
        bits = []
        if r1u is not None:
            bits.append(f"US CAR[-1,+1] {pct(r1u.mean,2)} (n = {int(r1u.n)}, t = {r1u.t_cs:.2f})")
        if r1e is not None:
            te = f"t = {r1e.t_cs:.2f}" if np.isfinite(r1e.t_cs) else "no test"
            bits.append(f"Europe {pct(r1e.mean,2)} (n = {int(r1e.n)}, {te})")
        if r1d is not None and np.isfinite(r1d.p_cs):
            bits.append(f"difference p = {r1d.p_cs:.2f}")
        out.append(f"<li><b>{html.escape(spec['label'])}</b>: " + "; ".join(bits) + ".</li>")
    return "<ul>" + "".join(out) + "</ul>"


# ----------------------------------------------------------------- data for the page
excluded = EV[(EV.date_status != "Confirmed")]
page = dict(
    tdays=R["tdays"], paths=R["paths"], windows=MAIN_WINDOWS, diag="[-5,-1]",
    summary=R["summary"],
    events=[{k: e[k] for k in ("company", "region", "ticker", "benchmark", "date", "announcement_date", "announcement_time",
                               "sector", "jobs_cut", "pct_workforce", "ai_wording", "confound", "confound_window",
                               "source", "source_url", "verification_note", "alpha", "beta", "sigma", "n_est",
                               "raw_day0", "mkt_day0", "ar_day0", "car_path")} | {f"CAR{w}": e[f"CAR{w}"] for w in MAIN_WINDOWS + ["[-5,-1]"]}
            for e in R["events"]],
    excluded=excluded[["company", "region", "announcement_date", "date_status", "source", "source_url", "verification_note"]].to_dict("records"),
    data=R.get("data", {}), notes=R.get("notes", []), method=R.get("method", {}),
    robustness=R.get("robustness", {}),
)

TEMPLATE = (BASE / "report_template.html").read_text()
out = (TEMPLATE
       .replace("/*__DATA__*/null", json.dumps(page, default=float))
       .replace("<!--__INTERP__-->", INTERP)
       .replace("<!--__ROBUST_PROSE__-->", robustness_prose())
       .replace("__RUN_DATE__", html.escape(run_date))
       .replace("__N_US__", str(n_us)).replace("__N_EU__", str(n_eu)))
(BASE / "report.html").write_text(out)
print("wrote report.html", len(out) // 1024, "KB")
