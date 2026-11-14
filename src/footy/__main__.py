"""Command line entry point. Run `python -m footy --help`."""
import argparse
from pathlib import Path

import pandas as pd

from . import analysis, backtest as bt, markets as mk
from .config import ROOT, load_config
from .data import download, load_matches
from .model import corners_model, goals_model

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def _matches(cfg):
    return load_matches(ROOT / cfg["data"]["raw_dir"], cfg["data"]["divisions"])


def _fit(cfg, matches, division, factory):
    d = matches[matches["Div"] == division]
    d = d[d["Date"] >= d["Date"].max() - pd.Timedelta(days=cfg["model"]["train_days"])]
    return factory(cfg).fit(d)


def cmd_download(cfg, args):
    d = cfg["data"]
    saved = download(d["divisions"], d["first_season"], d["last_season"],
                     ROOT / d["raw_dir"], force=args.force)
    print(f"Downloaded {len(saved)} files into {d['raw_dir']}")


def cmd_ratings(cfg, args):
    print(_fit(cfg, _matches(cfg), args.division, goals_model).ratings().to_string())


def cmd_predict(cfg, args):
    matches = _matches(cfg)
    g = _fit(cfg, matches, args.division, goals_model)
    m = g.score_matrix(args.home, args.away)
    eh, ea = mk.expected(m)
    print(f"\n{args.home} vs {args.away}")
    print(f"Expected goals: {eh:.2f} - {ea:.2f}")
    for k, v in mk.match_odds(m).items():
        print(f"  {k:<5} {v:6.1%}   fair odds {1 / v:5.2f}")
    for line in (1.5, 2.5, 3.5):
        print(f"  over {line} goals {mk.total_over(m, line):6.1%}")
    print(f"  both teams score {mk.btts(m):6.1%}")
    print("  likeliest scores: " + ", ".join(f"{s} ({p:.0%})" for s, p in mk.top_scores(m)))
    c = _fit(cfg, matches, args.division, corners_model)
    cm = c.score_matrix(args.home, args.away)
    ch, ca = mk.expected(cm)
    print(f"Expected corners: {ch:.1f} - {ca:.1f} (total {ch + ca:.1f})")
    for line in bt.CORNER_LINES:
        print(f"  over {line} corners {mk.total_over(cm, line):6.1%}")


def cmd_backtest(cfg, args):
    b = cfg["backtest"]
    div = args.division or b["division"]
    matches = _matches(cfg)
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    preds = bt.walk_forward(matches, lambda: goals_model(cfg), div, b["start"],
                            b["refit_days"], cfg["model"]["train_days"], "goals")
    print(f"\n{div}: {len(preds)} out-of-sample matches from {b['start']}")
    print("\nAccuracy vs bookmaker (lower log loss is better):")
    print(bt.evaluate(preds).to_string(index=False))
    bets = bt.simulate_bets(preds, b["markets"], b["bankroll"], b["min_edge"], b["max_edge"],
                            b["kelly_fraction"], b["max_stake_pct"])
    print("\nSimulated betting:")
    for market in ["all"] + list(b["markets"]):
        sub = bets if market == "all" else bets[bets["market"] == market]
        print(f"  {market:<5} {bt.summarize(sub, b['bankroll'])}")
    preds.to_csv(out / f"preds_{div}.csv", index=False)
    bets.to_csv(out / f"bets_{div}.csv", index=False)
    print(f"\nSaved outputs/preds_{div}.csv and outputs/bets_{div}.csv")


def cmd_corners(cfg, args):
    b = cfg["backtest"]
    div = args.division or b["division"]
    preds = bt.walk_forward(_matches(cfg), lambda: corners_model(cfg), div, b["start"],
                            b["refit_days"], cfg["model"]["train_days"], "corners")
    print(f"\n{div} corners: {len(preds)} out-of-sample matches")
    print(bt.evaluate_corners(preds).to_string(index=False))
    tot = preds["HC"] + preds["AC"]
    print("\nCalibration, over 9.5 corners:")
    print(bt.calibration(preds["p_over_9.5"], tot > 9.5).to_string())


def cmd_promoted(cfg, args):
    p = analysis.promoted_teams(_matches(cfg), args.division)
    print(p[["Season", "Team", "Pos", "Pts", "GD", "relegated"]].to_string(index=False))
    print(f"\n{len(p)} promoted team-seasons. Relegated straight back: {p['relegated'].mean():.0%}. "
          f"Average points: {p['Pts'].mean():.1f}")


def cmd_kalshi_scan(cfg, args):
    from .kalshi import KalshiClient, scan
    k = cfg["kalshi"]
    model = _fit(cfg, _matches(cfg), args.division, goals_model)
    client = KalshiClient(args.env or k["env"], max_order_dollars=k["max_order_dollars"])
    rows = [r for s in k["series"] for r in scan(client, s, model, k["fee_rate"])]
    print(pd.DataFrame(rows).to_string(index=False) if rows else "No open events found.")


def cmd_kalshi_order(cfg, args):
    from .kalshi import KalshiClient
    k = cfg["kalshi"]
    client = KalshiClient(args.env or k["env"], max_order_dollars=k["max_order_dollars"])
    print(client.place_order(args.ticker, args.side, args.price, args.count, live=args.live))


def main():
    p = argparse.ArgumentParser(prog="footy", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("download", help="fetch historical match data")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_download)
    s = sub.add_parser("ratings", help="current team attack/defence ratings")
    s.add_argument("--division", default="E0")
    s.set_defaults(fn=cmd_ratings)
    s = sub.add_parser("predict", help="score, result, goals and corners for one fixture")
    s.add_argument("home")
    s.add_argument("away")
    s.add_argument("--division", default="E0")
    s.set_defaults(fn=cmd_predict)
    s = sub.add_parser("backtest", help="walk-forward backtest of the goals model vs bookmaker odds")
    s.add_argument("--division")
    s.set_defaults(fn=cmd_backtest)
    s = sub.add_parser("corners", help="walk-forward test of the corners model")
    s.add_argument("--division")
    s.set_defaults(fn=cmd_corners)
    s = sub.add_parser("promoted", help="how promoted teams have fared")
    s.add_argument("--division", default="E0")
    s.set_defaults(fn=cmd_promoted)
    s = sub.add_parser("kalshi-scan", help="compare live Kalshi prices with the model")
    s.add_argument("--division", default="E0")
    s.add_argument("--env", choices=["demo", "prod"])
    s.set_defaults(fn=cmd_kalshi_scan)
    s = sub.add_parser("kalshi-order", help="place one limit order (dry run unless --live)")
    s.add_argument("ticker")
    s.add_argument("side", choices=["bid", "ask"])
    s.add_argument("price", type=float)
    s.add_argument("count", type=int)
    s.add_argument("--env", choices=["demo", "prod"])
    s.add_argument("--live", action="store_true")
    s.set_defaults(fn=cmd_kalshi_order)

    args = p.parse_args()
    args.fn(load_config(), args)


if __name__ == "__main__":
    main()
