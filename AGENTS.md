# AGENTS.md: project context for AI coding agents

Shared instructions for every agent working in this repo (Claude Code reads them through `CLAUDE.md`, and Antigravity reads this file directly).

## What this is
Master's thesis research, M2 International Management, IAE Poitiers. Supervisor: Prof. Sophie Nivoix (stock returns, volatility, market efficiency, time-series econometrics). Defence: September 2027.

**Research question:** How do stock markets react when companies attribute layoffs to AI, and does the reaction differ between the US and Europe, where employment protection and firing costs are higher?

## Method
- Event study (MacKinlay 1997). Market model estimated on trading days [-250, -30]. Abnormal returns over [-10, +10].
- CAR windows: [0], [-1,+1], [0,+5], [-5,+5], [0,+10].
- Tests: cross-sectional t, BMP standardized test (Boehmer, Musumeci & Poulsen 1991), Welch t for US minus Europe.
- Benchmarks: S&P 500 (`^GSPC`) for US-listed firms, STOXX Europe 600 (`^STOXX`) for European firms. Robustness: local indices (DAX, AEX, FTSE 100, OMXH25, OBX).
- Next steps: volatility around events (GARCH), a cross-sectional regression of CAR on an employment-protection index (OECD EPL), size of the cut, sector and confounds.

## Files
- `events.csv`: the event sample. `date_status` is `Confirmed`, `To verify`, or `Plan date (check 8-K)`. Only confirmed exact dates should go into the final run.
- `event_study.py`: the pipeline. `python event_study.py --fetch` downloads prices with yfinance into `prices/`, then writes `results.json`.
- `prices/`, `results.json`, `*.html`: generated, git-ignored, except `report.html`, which is committed so the report can be read without running the pipeline.

## Rules
- Verify every announcement date against a primary source: the company's press release, the SEC 8-K (EDGAR), or the exchange's regulatory announcement (EU MAR Art. 17). A news article's date doesn't count.
- Flag confounding news on the same day (earnings, M&A, capital markets days). Don't silently drop the event.
- Use the most recent and complete data available.
- Write in plain, direct academic English. No hype.
- Keep `events.csv` as the single source of truth for the sample. The hard-coded `EVENTS` list in `event_study.py` should be replaced by reading `events.csv`.
