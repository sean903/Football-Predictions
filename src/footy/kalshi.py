"""Kalshi exchange client: read live prices, compare with the model, place orders.

HOW KALSHI PRICES WORK
Each market is a yes/no contract that pays $1.00 if the answer is yes. A price
of $0.42 therefore means the market thinks there is roughly a 42% chance. If
the model says 50%, buying at 0.42 has positive expected value (before fees).

SAFETY
- Reading prices needs no account.
- place_order() does nothing unless live=True. By default it only returns the
  order it would have sent ("dry run").
- Every order is checked against max_order_dollars.
- Start on env="demo" (Kalshi's sandbox with fake money).
- Never commit your private key. Keep it outside the repo and point
  KALSHI_PRIVATE_KEY_PATH at it.

API reference: https://docs.kalshi.com
"""
import base64
import difflib
import math
import os
import time
import uuid

import requests

HOSTS = {"prod": "https://external-api.kalshi.com",
         "demo": "https://external-api.demo.kalshi.co"}
PREFIX = "/trade-api/v2"

# Kalshi team names -> football-data.co.uk team names. Add to this as needed.
ALIASES = {
    "manchester united": "Man United", "manchester city": "Man City",
    "nottingham forest": "Nott'm Forest", "nottingham": "Nott'm Forest",
    "wolverhampton wanderers": "Wolves", "wolverhampton": "Wolves",
    "tottenham hotspur": "Tottenham", "newcastle united": "Newcastle",
    "west ham united": "West Ham", "brighton & hove albion": "Brighton",
    "brighton and hove albion": "Brighton", "leeds united": "Leeds",
    "leicester city": "Leicester", "ipswich town": "Ipswich",
    "sheffield united": "Sheffield United", "west bromwich albion": "West Brom",
    "afc bournemouth": "Bournemouth", "luton town": "Luton",
}


def match_team(name: str, known_teams) -> str | None:
    """Map a Kalshi team name onto the name used in the match data."""
    key = name.lower().replace(" fc", "").replace(" afc", "").strip()
    if key in ALIASES and ALIASES[key] in known_teams:
        return ALIASES[key]
    lookup = {t.lower(): t for t in known_teams}
    hit = difflib.get_close_matches(key, lookup, n=1, cutoff=0.6)
    return lookup[hit[0]] if hit else None


def fee_per_contract(price: float, fee_rate: float) -> float:
    """Approximate taker fee per contract. Highest at 50c, near zero at the
    extremes. Kalshi rounds the total up to the next cent; check their current
    fee schedule, because rates differ by market and change over time."""
    return fee_rate * price * (1 - price)


def edge_buy_yes(model_prob, ask, fee_rate) -> float:
    """Expected profit per contract from buying YES at the ask."""
    return model_prob - ask - fee_per_contract(ask, fee_rate)


def edge_buy_no(model_prob, bid, fee_rate) -> float:
    """Expected profit per contract from buying NO (= selling YES at the bid)."""
    return bid - model_prob - fee_per_contract(bid, fee_rate)


class KalshiClient:
    def __init__(self, env="demo", key_id=None, private_key_path=None, max_order_dollars=25):
        self.host = HOSTS[env]
        self.env = env
        self.key_id = key_id or os.getenv("KALSHI_KEY_ID")
        self.key_path = private_key_path or os.getenv("KALSHI_PRIVATE_KEY_PATH")
        self.max_order_dollars = max_order_dollars
        self._key = None

    # ------------------------------------------------------------- signing
    def _headers(self, method: str, path: str) -> dict:
        """Kalshi auth: sign timestamp + METHOD + path (no query string)."""
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ed25519, padding

        if not (self.key_id and self.key_path):
            raise RuntimeError("Set KALSHI_KEY_ID and KALSHI_PRIVATE_KEY_PATH first.")
        if self._key is None:
            with open(self.key_path, "rb") as f:
                self._key = serialization.load_pem_private_key(f.read(), password=None)
        ts = str(int(time.time() * 1000))
        msg = (ts + method.upper() + path.split("?")[0]).encode()
        if isinstance(self._key, ed25519.Ed25519PrivateKey):
            sig = self._key.sign(msg)
        else:
            sig = self._key.sign(
                msg, padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                                 salt_length=padding.PSS.DIGEST_LENGTH), hashes.SHA256())
        return {"KALSHI-ACCESS-KEY": self.key_id, "KALSHI-ACCESS-TIMESTAMP": ts,
                "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode()}

    def _request(self, method, endpoint, auth=False, **kw):
        path = PREFIX + endpoint
        headers = self._headers(method, path) if auth else {}
        r = requests.request(method, self.host + path, headers=headers, timeout=20, **kw)
        r.raise_for_status()
        return r.json()

    # ---------------------------------------------------------- market data
    def events(self, series_ticker: str, status="open") -> list:
        """All events (matches) in a series, each with its nested markets."""
        out, cursor = [], None
        while True:
            params = {"series_ticker": series_ticker, "status": status,
                      "with_nested_markets": "true", "limit": 200}
            if cursor:
                params["cursor"] = cursor
            data = self._request("GET", "/events", params=params)
            out += data.get("events", [])
            cursor = data.get("cursor")
            if not cursor or not data.get("events"):
                return out

    def balance(self) -> dict:
        return self._request("GET", "/portfolio/balance", auth=True)

    # -------------------------------------------------------------- trading
    def place_order(self, ticker: str, side: str, price: float, count: int, live=False) -> dict:
        """Limit order on the YES contract.

        side="bid" buys YES at `price`. side="ask" sells YES at `price`, which
        is the same bet as buying NO at 1 - price.
        price is in dollars (0.01 to 0.99), count is number of contracts.
        Returns the order payload untouched unless live=True.
        """
        if side not in ("bid", "ask"):
            raise ValueError("side must be 'bid' or 'ask'")
        if not 0.01 <= price <= 0.99 or count < 1:
            raise ValueError("price must be 0.01-0.99 and count at least 1")
        cost = count * (price if side == "bid" else 1 - price)
        if cost > self.max_order_dollars:
            raise ValueError(f"Order risks ${cost:.2f}, above the "
                             f"${self.max_order_dollars} cap in config.yaml")
        body = {"ticker": ticker, "side": side, "count": f"{count:.2f}",
                "price": f"{price:.4f}", "time_in_force": "good_till_canceled",
                "self_trade_prevention_type": "taker_at_cross",
                "client_order_id": str(uuid.uuid4())}
        if not live:
            return {"dry_run": True, "env": self.env, "risk_dollars": round(cost, 2), "order": body}
        return self._request("POST", "/portfolio/events/orders", auth=True, json=body)


def scan(client: KalshiClient, series: str, goals_model, fee_rate: float) -> list:
    """Compare live Kalshi match-winner prices with the model.

    ASSUMPTION TO VERIFY ON FIRST LIVE RUN: the event title reads
    "Home vs Away" and each market's yes_sub_title is a team name or "Tie".
    The raw title is included in the output so a mismatch is easy to spot.
    """
    from . import markets as mk

    known = set(goals_model.attack_)
    rows = []
    for ev in client.events(series):
        title = ev.get("title", "")
        parts = [p.strip() for p in title.replace(" v ", " vs ").replace(" vs. ", " vs ").split(" vs ")]
        if len(parts) != 2:
            rows.append({"event": title, "note": "could not parse teams"})
            continue
        home, away = match_team(parts[0], known), match_team(parts[1], known)
        if not home or not away:
            rows.append({"event": title, "note": "team not in model data, add to ALIASES"})
            continue
        probs = mk.match_odds(goals_model.score_matrix(home, away))
        for m in ev.get("markets", []):
            label = (m.get("yes_sub_title") or "").strip()
            if label.lower() in ("tie", "draw"):
                q = probs["draw"]
            else:
                side = match_team(label, known)
                q = probs["home"] if side == home else probs["away"] if side == away else None
            if q is None:
                continue
            bid = float(m.get("yes_bid_dollars") or 0)
            ask = float(m.get("yes_ask_dollars") or 0)
            rows.append({
                "event": title, "ticker": m.get("ticker"), "outcome": label,
                "model_prob": round(q, 3), "yes_bid": bid, "yes_ask": ask,
                "edge_buy_yes": round(edge_buy_yes(q, ask, fee_rate), 3) if 0 < ask < 1 else math.nan,
                "edge_buy_no": round(edge_buy_no(q, bid, fee_rate), 3) if 0 < bid < 1 else math.nan,
            })
    return rows
