# What goes into the model

## Inputs

Only past results: who played whom, where, when, and the score (or corner
count). No odds, no injuries, no transfer data. Bookmaker odds are used only
to grade the model and to decide bets, never as an input. That is a deliberate
starting point: a simple model whose every number can be inspected.

## What it learns

For each team, two numbers:

- **attack**: above 0 means it scores more than an average team
- **defence**: above 0 means it concedes fewer than an average team

Plus three league-wide numbers: the average scoring rate, the home advantage,
and a small correction for low-scoring draws (`rho`).

Run `python -m footy ratings` to see them. If the table does not look like
the league table of the last year or so, something is wrong.

## How a prediction is made

1. Expected goals for each side come from the ratings:
   home = average x home advantage x home attack / away defence, and the
   mirror image for the away side.
2. Those two expectations become a grid of scoreline probabilities
   (0-0, 1-0, 0-1, ...) using the Poisson distribution, the standard way to
   model counts of rare events.
3. Every market is a sum over that grid. Home win is every cell where home
   goals exceed away goals. Over 2.5 is every cell with three or more goals.

Corners use the identical machinery with corner counts in place of goals.

## The settings and what they trade off

| Setting | Higher means | Risk if too high | Risk if too low |
|---|---|---|---|
| `half_life_days` | longer memory | slow to notice a team has changed | overreacts to a hot streak |
| `ridge` | ratings pulled harder to average | good and bad teams look too similar | early-season ratings are noisy |
| `new_team_prior` | promoted teams start stronger | overrates promoted sides | underrates them |
| `train_days` | more history used | old, irrelevant seasons leak in | too little data |

## Known weaknesses (the to-do list)

- Knows nothing about line-ups, injuries, managers, transfers or schedule
  congestion. The market does.
- Uses goals, which are noisy. Shots and expected goals (xG) are steadier
  signals of team quality and are the most likely first upgrade.
- Promoted teams start from one fixed prior instead of their record in the
  division below.
- Corner counts are more spread out than Poisson assumes, so probabilities
  for extreme totals are too confident.
- Beating a sharp bookmaker's closing price with public data alone is rare.
  Expect the first real backtest to show the market ahead. The realistic
  edge is more likely to be in thinner markets (Kalshi prices that lag the
  sharp books, corners, lower leagues) than in Premier League match odds.
