# AI-attributed layoffs and stock returns: US vs Europe

Master's thesis research (M2 International Management, IAE Poitiers).

**Question:** Do markets reward or punish layoffs that companies attribute to AI, and does the reaction differ between the US and Europe, given Europe's stronger employment protection?

## Quick start
```bash
pip install -r requirements.txt
python event_study.py --fetch   # downloads prices, runs the event study and robustness checks, writes results.json
python build_report.py          # writes report.html (self-contained, opens offline)
python export_dashboard_data.py # writes dashboard_data/*.json for the interactive dashboard
```
`python event_study.py --include-unverified` runs the main specification with the unconfirmed dates added back.

## Contents
| File | What it is |
|---|---|
| `events.csv` | Event sample: 33 candidate announcements (9 Europe, 24 US-listed) with announcement time, day 0, size of the cut, how AI was cited, confounding news, primary source and URL |
| `event_study.py` | Market-model event study: abnormal returns, CARs, t and BMP tests, US-Europe Welch and Mann-Whitney tests, robustness checks |
| `build_report.py`, `report_template.html` | Build `report.html` from `results.json` and `events.csv` |
| `export_dashboard_data.py` | Flattens `results.json` and `events.csv` into the JSON files behind the interactive dashboard; each file carries the code that produced it |
| `AGENTS.md` | Project context for AI coding agents (Claude Code, Antigravity) |

Generated and git-ignored: `prices/` (with `download_log.json`), `results.json`, `dashboard_data/`. `report.html` is generated but committed.

## Status
27 events have a date confirmed by a primary source (SEC 8-K filing time, company release or exchange notice): 20 US, 7 Europe. Six are still `To verify` (ING, Allianz Partners, Salesforce twice, Goldman Sachs, Oracle); the reason is recorded in `verification_note` and they are left out of the main run.

Main result: no significant announcement effect in either region, and no significant US-Europe difference in any announcement window. This holds against local indices, without confounded events and with a [-120,-11] estimation window. 16 of the 27 events share day 0 with other news (mostly quarterly results), and without them only two European events remain.

## Next steps
1. **Grow the European sample to 15 or more events.** Without confounded events the current European sample is two (Nordea, DNB), which cannot support a regional comparison. Search systematically rather than from news lists: EU MAR Article 17 inside-information notices and regulatory news (RNS, Euronext, Nasdaq Nordic, Oslo Børs NewsWeb, EQS) for restructuring announcements that cite AI, automation or digitalisation, 2024-2026. Favour announcements made without results or capital markets days on the same day. Confirm ING (deck of 18 March 2026) and look for an Allianz SE statement.
2. **Volatility around the events (GARCH).** Fit a GARCH(1,1) to each stock's estimation-window residuals, test whether conditional volatility rises after day 0, and use the conditional variance to standardise abnormal returns (a GARCH-adjusted BMP test). Report the change in volatility by region.
3. **Cross-sectional regression of CAR.** Regress CAR[-1,+1] (and CAR[0,+5]) on the OECD Employment Protection Legislation index for the firm's main country of employment (individual and collective dismissals), the size of the cut (share of workforce, log of jobs), sector dummies, firm size and a confound dummy, with robust standard errors. The EPL coefficient is the direct test of the hypothesis that higher firing costs dampen the market reaction.
4. **Event clustering.** Several announcements share dates or weeks (e.g. May 2026); apply the Kolari-Pynnönen adjustment to the BMP test.
