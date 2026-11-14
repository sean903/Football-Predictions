# Instructions for Claude sessions on this repo

Owner: Sean. Goal: profitable football trading on Kalshi, reached through
models he can understand, change and backtest. He has a data science
background but wants plain-English comments and docs.

## Commands
- `pip install -e ".[dev]"`, `pytest`
- `python -m footy download | backtest | corners | predict H A | ratings | promoted | kalshi-scan`
- Match data lives in `data/raw/` (committed by the refresh-data workflow).
  Cloud sandboxes usually cannot reach football-data.co.uk, so use the
  committed CSVs.

## Rules
- Never use information from after a match to predict it. Every new feature
  must be computable from data dated strictly before kickoff. Keep
  `test_walk_forward_has_no_lookahead` passing.
- Judge every model change by out-of-sample log loss vs the market first,
  CLV second, ROI last. Report sample sizes and standard errors. Say plainly
  when a result is within noise.
- Tunable numbers go in `config.yaml`, not in code.
- Comment the why in plain English. Update `docs/MODEL.md` when the model's
  inputs or logic change.
- Never place a live order. Build and dry-run only. Sean runs `--live`.
- Never commit keys or `.env`.

## Research questions
When Sean asks something like "does X help Y?":
1. Restate it as two groups and one measurable outcome. Say what data is
   needed and whether the repo has it.
2. Build it with `footy.analysis` (add helpers there if reusable).
3. Run `compare_groups` or a regression. Report effect size, 95% interval,
   p-value and n. Check obvious confounders (e.g. richer clubs spend more
   and are also better).
4. Save `analyses/YYYY-MM-DD-short-title.md` with question, method, result,
   caveats, and the script that produced it.
5. Lead the reply with the answer in one sentence, then the evidence.
