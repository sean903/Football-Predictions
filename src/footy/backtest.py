"""Walk-forward backtesting.

"Walk-forward" means we replay history honestly: stand at a date, fit the
model using only matches played before it, predict the next week of fixtures,
then step forward a week and repeat. The model never sees a result before
predicting it, which is the single most important rule in backtesting.

Three questions, three functions:
    walk_forward()   what would the model have predicted?
    evaluate()       were those probabilities better than the bookmaker's?
    simulate_bets()  would betting on the disagreements have made money?
"""
import numpy as np
import pandas as pd

from . import markets as mk
from .odds import OUTCOMES, devig, pick_odds

CORNER_LINES = [8.5, 9.5, 10.5, 11.5]


def walk_forward(matches, make_model, division, start, refit_days=7,
                 train_days=1460, kind="goals") -> pd.DataFrame:
    """Out-of-sample predictions for every match in `division` from `start`.

    kind="goals"   adds p_home, p_draw, p_away, p_over, p_under, p_btts, exp_hg, exp_ag
    kind="corners" adds exp_hc, exp_ac and p_over_<line> for each corner line,
                   plus base_over_<line>: how often that line went over in the
                   training window (the naive benchmark to beat).
    """
    df = matches[matches["Div"] == division].sort_values("Date")
    start = pd.Timestamp(start)
    rows = []
    block_start, last = start, df["Date"].max()
    while block_start <= last:
        block_end = block_start + pd.Timedelta(days=refit_days)
        block = df[(df["Date"] >= block_start) & (df["Date"] < block_end)]
        train = df[(df["Date"] < block_start)
                   & (df["Date"] >= block_start - pd.Timedelta(days=train_days))]
        if len(block) and len(train) >= 100:
            model = make_model().fit(train, as_of=block_start)
            if kind == "corners":
                tot = (train["HC"] + train["AC"]).dropna()
            for i, r in block.iterrows():
                m = model.score_matrix(r["HomeTeam"], r["AwayTeam"])
                eh, ea = mk.expected(m)
                if kind == "goals":
                    row = {f"p_{k}": v for k, v in mk.match_odds(m).items()}
                    over = mk.total_over(m, 2.5)
                    row.update(p_over=over, p_under=1 - over, p_btts=mk.btts(m),
                               exp_hg=eh, exp_ag=ea)
                else:
                    row = {"exp_hc": eh, "exp_ac": ea}
                    for line in CORNER_LINES:
                        row[f"p_over_{line}"] = mk.total_over(m, line)
                        row[f"base_over_{line}"] = float((tot > line).mean())
                rows.append({"idx": i, **row})
        block_start = block_end
    preds = pd.DataFrame(rows).set_index("idx")
    return df.loc[preds.index].join(preds)


# ---------------------------------------------------------------- accuracy
def _log_loss(p):
    """Average of -log(probability given to what actually happened). Lower is
    better. Confidently wrong predictions are punished hard."""
    return float(-np.log(np.clip(p, 1e-12, None)).mean())


def evaluate(preds: pd.DataFrame) -> pd.DataFrame:
    """Model vs bookmaker on the same matches. If the model's log loss is not
    lower than the market's, any betting profit below is probably luck."""
    out = []
    # --- match result
    o = pick_odds(preds, "1x2")
    ok = o.notna().all(axis=1)
    p, mktp, res = preds[ok], devig(o[ok]), preds.loc[ok, "FTR"]
    col = res.map({"H": "home", "D": "draw", "A": "away"})
    pm = np.select([col == c for c in OUTCOMES["1x2"]], [p[f"p_{c}"] for c in OUTCOMES["1x2"]])
    pk = np.select([col == c for c in OUTCOMES["1x2"]], [mktp[f"mkt_{c}"] for c in OUTCOMES["1x2"]])
    out.append({"market": "1x2", "matches": int(ok.sum()),
                "model_log_loss": _log_loss(pm), "market_log_loss": _log_loss(pk)})
    # --- over/under 2.5 goals
    o = pick_odds(preds, "ou25")
    ok = o.notna().all(axis=1)
    if ok.any():
        p, mktp = preds[ok], devig(o[ok])
        over = (p["FTHG"] + p["FTAG"]) > 2.5
        out.append({"market": "ou25", "matches": int(ok.sum()),
                    "model_log_loss": _log_loss(np.where(over, p["p_over"], p["p_under"])),
                    "market_log_loss": _log_loss(np.where(over, mktp["mkt_over"], mktp["mkt_under"]))})
    t = pd.DataFrame(out)
    t["model_minus_market"] = t["model_log_loss"] - t["market_log_loss"]   # negative = model better
    return t.round(4)


def evaluate_corners(preds: pd.DataFrame) -> pd.DataFrame:
    """Corners have no historical odds in this dataset, so the benchmark is the
    naive base rate. The model must beat it before corner bets are worth a look."""
    p = preds.dropna(subset=["HC", "AC"])
    total = p["HC"] + p["AC"]
    out = []
    for line in CORNER_LINES:
        over = total > line
        pm, pb = p[f"p_over_{line}"], p[f"base_over_{line}"]
        out.append({"line": line, "matches": len(p), "actual_over_rate": over.mean(),
                    "model_avg_prob": pm.mean(),
                    "model_log_loss": _log_loss(np.where(over, pm, 1 - pm)),
                    "base_log_loss": _log_loss(np.where(over, pb, 1 - pb))})
    t = pd.DataFrame(out)
    t["model_minus_base"] = t["model_log_loss"] - t["base_log_loss"]
    return t.round(4)


def calibration(prob, happened, bins=10) -> pd.DataFrame:
    """When the model says 30%, does it happen about 30% of the time?"""
    d = pd.DataFrame({"prob": np.asarray(prob), "hit": np.asarray(happened, float)})
    d["bucket"] = pd.cut(d["prob"], np.linspace(0, 1, bins + 1))
    return d.groupby("bucket", observed=True).agg(
        n=("hit", "size"), predicted=("prob", "mean"), actual=("hit", "mean")).round(3)


# ----------------------------------------------------------------- betting
def simulate_bets(preds, markets=("1x2", "ou25"), bankroll=1000, min_edge=0.03,
                  max_edge=0.5, kelly_fraction=0.25, max_stake_pct=0.02) -> pd.DataFrame:
    """Place a hypothetical bet whenever the model sees value.

    edge  = model_probability * decimal_odds - 1   (expected profit per 1 staked)
    stake = bankroll * min(max_stake_pct, kelly_fraction * edge / (odds - 1))
    At most one bet per market per match (the outcome with the biggest edge).
    Stakes are sized off the starting bankroll (no compounding) so results from
    different settings are easy to compare.

    `clv` is closing line value: odds taken / closing odds - 1. Consistently
    positive CLV is the best early sign of a real edge, because it shows up
    long before profit and loss stops being noise.
    """
    bets = []
    for market in markets:
        names = OUTCOMES[market]
        o = pick_odds(preds, market)
        oc = pick_odds(preds, market + "_close")
        ok = o.notna().all(axis=1)
        probs = preds.loc[ok, [f"p_{n}" for n in names]].to_numpy()
        odds = o[ok].to_numpy()
        edge = probs * odds - 1
        best = edge.argmax(axis=1)
        r = np.arange(len(best))
        e, od, pr = edge[r, best], odds[r, best], probs[r, best]
        sub = preds[ok]
        if market == "1x2":
            actual = sub["FTR"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
        else:
            actual = np.where((sub["FTHG"] + sub["FTAG"]) > 2.5, 0, 1)
        take = (e > min_edge) & (e < max_edge)
        stake = bankroll * np.minimum(max_stake_pct, kelly_fraction * e / (od - 1))
        won = best == actual
        b = pd.DataFrame({
            "Date": sub["Date"].to_numpy(), "HomeTeam": sub["HomeTeam"].to_numpy(),
            "AwayTeam": sub["AwayTeam"].to_numpy(), "market": market,
            "pick": [names[k] for k in best], "model_prob": pr, "odds": od,
            "edge": e, "stake": stake, "won": won,
            "pnl": np.where(won, stake * (od - 1), -stake),
            "clv": od / oc[ok].to_numpy()[r, best] - 1,
        })[take]
        bets.append(b)
    return pd.concat(bets).sort_values("Date").reset_index(drop=True)


def summarize(bets: pd.DataFrame, bankroll=1000) -> dict:
    """Headline numbers for a set of simulated bets."""
    if bets.empty:
        return {"bets": 0}
    equity = bankroll + bets["pnl"].cumsum()
    roi = bets["pnl"].sum() / bets["stake"].sum()
    # Rough standard error of ROI, to judge whether the result could be luck.
    unit = bets["pnl"] / bets["stake"]
    return {
        "bets": len(bets),
        "staked": round(float(bets["stake"].sum()), 2),
        "profit": round(float(bets["pnl"].sum()), 2),
        "roi_pct": round(float(100 * roi), 2),
        "roi_std_err_pct": round(float(100 * unit.std() / np.sqrt(len(bets))), 2),
        "win_rate_pct": round(float(100 * bets["won"].mean()), 1),
        "avg_odds": round(float(bets["odds"].mean()), 2),
        "avg_clv_pct": round(float(100 * bets["clv"].mean()), 2) if bets["clv"].notna().any() else None,
        "max_drawdown": round(float((equity.cummax() - equity).max()), 2),
    }
