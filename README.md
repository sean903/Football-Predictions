# Football Predictions

Predict football matches, test the predictions honestly against bookmaker
odds, research any football question with data, and (when a model has earned
it) trade the disagreements on Kalshi.

## Status

| Piece | State |
|---|---|
| Historical data loader (results, corners, odds, 2005 onward) | Built. Needs a first download (see Quick start) |
| Goals model (Dixon-Coles Poisson): scores, 1X2, over/under, BTTS | Built, tested on synthetic data |
| Corners model | Built, tested on synthetic data. No historical corner odds yet, so it is scored against the base rate, not a bookmaker |
| Walk-forward backtest with staking, ROI, closing line value | Built, tested on synthetic data |
| Research toolkit (league tables, promoted teams, significance tests) | Built |
| Kalshi client (live prices, model comparison, orders) | Built to the current API docs. Not yet run against the live API. Orders are dry-run by default |
| Real-data backtest results | Not run yet |

## Quick start

```bash
pip install -e ".[dev]"
python -m footy download          # about 40 CSVs from football-data.co.uk
python -m footy backtest          # does the model beat the bookmaker?
python -m footy corners           # does the corners model beat the base rate?
python -m footy predict Arsenal Chelsea
python -m footy ratings
python -m footy promoted
pytest                            # runs on synthetic data, no download needed
```

## How to change the model

Everything tunable is in `config.yaml`. Change a number, run
`python -m footy backtest`, compare the output with the previous run. The
numbers that matter, in order:

1. `model_minus_market` log loss. Negative means the model's probabilities
   were better than the bookmaker's. This is the hardest test and the most
   trustworthy.
2. `avg_clv_pct`. Positive means the odds you took were better than the
   closing odds. Reliable with a few hundred bets.
3. `roi_pct` with `roi_std_err_pct`. An ROI smaller than about two standard
   errors is indistinguishable from luck.

Bigger changes (new features, a different model) go in `src/footy/model.py`.
Any class with `fit(matches, as_of)` and `score_matrix(home, away)` plugs
straight into the backtest.

## Asking research questions

Open a Claude session on this repo and ask in plain English, for example
"do promoted teams that spend more survive more often?". `CLAUDE.md` tells
Claude how to answer: build the comparison from the data, run a significance
test, and save the write-up in `analyses/`. Helpers live in
`src/footy/analysis.py`.

Questions about money (transfer spend, wages) need a dataset this repo does
not ship. Drop a CSV with `Season, Team, <your columns>` into
`data/external/` and `analysis.with_external()` joins it on.

## Kalshi

```bash
python -m footy kalshi-scan --env prod      # read-only, no account needed
python -m footy kalshi-order TICKER bid 0.42 10            # dry run, prints the order
python -m footy kalshi-order TICKER bid 0.42 10 --live     # really sends it
```

For signed requests set `KALSHI_KEY_ID` and `KALSHI_PRIVATE_KEY_PATH`. Keep
the key file outside this repo. `config.yaml` starts on the demo exchange
with a $25 per-order cap.

## Layout

```
config.yaml            every tunable setting
src/footy/data.py      download and load match data
src/footy/model.py     the prediction model (read the docstring first)
src/footy/markets.py   scoreline grid -> market probabilities
src/footy/odds.py      bookmaker odds helpers
src/footy/backtest.py  walk-forward backtest, accuracy and betting simulation
src/footy/analysis.py  research toolkit
src/footy/kalshi.py    Kalshi client and model-vs-market scan
docs/MODEL.md          the model explained without maths
analyses/              research write-ups
```

## Earlier work

`legacy/fyp/` holds the original final-year project (2021-22): a neural
network on 12 features, led by an Elo rating, that matched bookmaker accuracy
on 720 Premier League games. Elo is a candidate feature to bring into the
current model.
