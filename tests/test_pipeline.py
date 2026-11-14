import base64

import numpy as np
import pandas as pd
import pytest

from footy import analysis, backtest as bt, markets as mk
from footy.data import load_matches, season_code
from footy.kalshi import KalshiClient, edge_buy_yes, match_team
from footy.model import TeamStrengthPoisson
from footy.odds import devig, pick_odds
from synth import write_csvs


@pytest.fixture(scope="module")
def league(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    att, dfn = write_csvs(raw)
    return load_matches(raw), att, dfn


def test_season_code():
    assert season_code(2005) == "0506" and season_code(1999) == "9900"


def test_load(league):
    m, _, _ = league
    assert len(m) == 5 * 380 and m["Date"].is_monotonic_increasing
    assert set(m["Season"]) == {2018, 2019, 2020, 2021, 2022}


def test_model_recovers_strengths(league):
    m, att, _ = league
    model = TeamStrengthPoisson(half_life_days=2000, ridge=0.1).fit(m)
    est = pd.Series(model.attack_)
    assert np.corrcoef(est, pd.Series(att)[est.index])[0, 1] > 0.9
    assert 0.15 < model.home_adv_ < 0.35


def test_score_matrix_and_markets(league):
    m, _, _ = league
    model = TeamStrengthPoisson().fit(m)
    sm = model.score_matrix("Team00", "Team19")
    assert sm.sum() == pytest.approx(1)
    p = mk.match_odds(sm)
    assert sum(p.values()) == pytest.approx(1) and p["home"] > p["away"]
    assert mk.total_over(sm, 1.5) > mk.total_over(sm, 2.5) > mk.total_over(sm, 3.5)
    assert 0 < mk.btts(sm) < 1
    # A team the model has never seen is rated below average, not crashed on.
    assert model.rates("Nobody FC", "Team10")[0] < model.rates("Team10", "Team10")[0]


def test_devig(league):
    m, _, _ = league
    p = devig(pick_odds(m, "1x2"))
    assert np.allclose(p.sum(axis=1), 1)


def test_walk_forward_has_no_lookahead(league):
    m, _, _ = league
    make = lambda: TeamStrengthPoisson()
    preds = bt.walk_forward(m, make, "E0", "2021-08-01", refit_days=14)
    # Scramble every result from the test period: predictions for the first
    # test block must not change, because they may only use earlier matches.
    m2 = m.copy()
    late = m2["Date"] >= "2021-08-01"
    m2.loc[late, ["FTHG", "FTAG"]] = 9
    preds2 = bt.walk_forward(m2, make, "E0", "2021-08-01", refit_days=14)
    first = preds["Date"] < pd.Timestamp("2021-08-15")
    assert first.sum() > 0
    assert np.allclose(preds.loc[first, "p_home"], preds2.loc[first, "p_home"])


def test_backtest_end_to_end(league):
    m, _, _ = league
    preds = bt.walk_forward(m, lambda: TeamStrengthPoisson(), "E0", "2020-08-01")
    ev = bt.evaluate(preds)
    assert set(ev["market"]) == {"1x2", "ou25"}
    # The fake bookmaker knows the true probabilities, so the model cannot beat it.
    assert (ev["model_log_loss"] > ev["market_log_loss"] - 0.01).all()
    bets = bt.simulate_bets(preds)
    s = bt.summarize(bets)
    assert s["bets"] > 0 and (bets["stake"] <= 20 + 1e-9).all()
    assert (bets["edge"] > 0.03).all()


def test_corners(league):
    m, _, _ = league
    make = lambda: TeamStrengthPoisson("HC", "AC", dixon_coles=False, max_count=25)
    preds = bt.walk_forward(m, make, "E0", "2021-08-01", kind="corners")
    ev = bt.evaluate_corners(preds)
    assert len(ev) == 4 and ev["model_log_loss"].between(0.2, 0.8).all()
    assert abs((preds["exp_hc"] + preds["exp_ac"]).mean() - (preds["HC"] + preds["AC"]).mean()) < 0.6


def test_analysis(league):
    m, _, _ = league
    t = analysis.season_table(m, "E0", 2020)
    assert t["P"].eq(38).all() and t["Pos"].tolist() == list(range(1, 21))
    assert analysis.promoted_teams(m, "E0").empty        # same 20 teams every season
    r = analysis.compare_groups(np.r_[np.ones(50), np.zeros(50)] + 1, np.zeros(100))
    assert r["difference"] == pytest.approx(1.5) and r["p_value"] < 0.01


def test_kalshi_signing_and_dry_run(tmp_path, monkeypatch):
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding, rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = tmp_path / "k.pem"
    pem.write_bytes(key.private_bytes(serialization.Encoding.PEM,
                                      serialization.PrivateFormat.PKCS8,
                                      serialization.NoEncryption()))
    c = KalshiClient("demo", key_id="abc", private_key_path=str(pem), max_order_dollars=25)
    h = c._headers("GET", "/trade-api/v2/portfolio/balance?x=1")
    msg = (h["KALSHI-ACCESS-TIMESTAMP"] + "GET/trade-api/v2/portfolio/balance").encode()
    key.public_key().verify(base64.b64decode(h["KALSHI-ACCESS-SIGNATURE"]), msg,
                            padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                                        salt_length=padding.PSS.DIGEST_LENGTH), hashes.SHA256())

    # A dry run must never touch the network.
    monkeypatch.setattr("requests.request", lambda *a, **k: pytest.fail("network call in dry run"))
    out = c.place_order("KXEPLGAME-X", "bid", 0.42, 10)
    assert out["dry_run"] and out["order"]["price"] == "0.4200" and out["risk_dollars"] == 4.2
    with pytest.raises(ValueError):
        c.place_order("KXEPLGAME-X", "bid", 0.50, 100)   # $50 is over the $25 cap


def test_kalshi_helpers():
    teams = {"Man United", "Arsenal", "Nott'm Forest", "Wolves"}
    assert match_team("Manchester United", teams) == "Man United"
    assert match_team("Arsenal FC", teams) == "Arsenal"
    assert match_team("Real Madrid", teams) is None
    assert edge_buy_yes(0.50, 0.42, 0.07) == pytest.approx(0.08 - 0.07 * 0.42 * 0.58)
