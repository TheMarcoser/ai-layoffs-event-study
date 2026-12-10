# AI-attributed layoffs and stock returns: US vs Europe

Master's thesis research (M2 International Management, IAE Poitiers).

**Question:** Do markets reward or punish layoffs that companies attribute to AI, and does the reaction differ between the US and Europe, given Europe's stronger employment protection?

## Quick start
```bash
pip install -r requirements.txt
python event_study.py --fetch   # downloads prices, runs the event study, writes results.json
```

## Contents
| File | What it is |
|---|---|
| `events.csv` | Event sample: 33 announcements (9 Europe, 24 US-listed), with dates, size of the cut, how AI was cited, and confounding news |
| `event_study.py` | Market-model event study: abnormal returns, CARs, t and BMP tests, US-Europe difference |
| `AGENTS.md` | Project context for AI coding agents (Claude Code, Antigravity) |

## Status
Starter sample. Dates marked `To verify` or `Plan date (check 8-K)` still need checking against primary sources before the final analysis.
