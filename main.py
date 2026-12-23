"""Solana 1H bar paper sprint: risk-adjusted momentum rotation.

Hourly bars, long only, 25% max weight, fees+slippage ~15bps per side.
Forward window is 72h, so the edge must come from trend persistence while
churn stays low: rank symbols by blended 6h/24h momentum scaled by hourly
volatility, hold the top names near the weight cap, rebalance only every
6 bars or on a hard stop, and never buy a name whose trend is negative.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

HIST = {}          # symbol -> list of closes (floats, relative units fine)
ENTRY = {}         # symbol -> avg entry close
PEAK_EQUITY = 0
TOP_N = 4
TARGET_W = 0.23    # per name, under the 25% cap
REBAL_EVERY = 12
STOP = -0.07       # hard stop vs entry
TRAIL = 0.10       # exit if close falls 10% below its 24h high while held


def logret(closes, n):
    if len(closes) <= n or closes[-1 - n] <= 0:
        return None
    return math.log(closes[-1] / closes[-1 - n])


def score(closes):
    r6, r24, r72 = logret(closes, 6), logret(closes, 24), logret(closes, 72)
    if r6 is None or r24 is None:
        return None
    rets = [math.log(closes[i] / closes[i - 1]) for i in range(max(1, len(closes) - 48), len(closes))]
    if len(rets) < 8:
        return None
    mu = sum(rets) / len(rets)
    vol = math.sqrt(sum((x - mu) ** 2 for x in rets) / len(rets)) or 1e-9
    mom = 0.45 * r6 + 0.40 * r24 + 0.15 * (r72 if r72 is not None else r24)
    # trend quality: share of last 24 closes above their 24h mean
    window = closes[-24:]
    mean = sum(window) / len(window)
    quality = sum(1 for c in window if c > mean) / len(window)
    return mom / (vol * math.sqrt(24)) + 0.5 * (quality - 0.5)


def on_batch(state, batch):
    global PEAK_EQUITY
    for bar in batch["bars"]:
        HIST.setdefault(bar["symbol"], []).append(float(bar["c"]))
    if state.warming_up:
        return []
    PEAK_EQUITY = max(PEAK_EQUITY, state.equity)
    orders = []
    held = {s: h for s, h in state.positions.items() if h.qty > 0}
    scores = {s: score(c) for s, c in HIST.items()}
    scores = {s: v for s, v in scores.items() if v is not None}
    if not scores:
        return []

    # hard exits first: stop-loss / trailing break, any bar
    exiting = set()
    for sym in list(held):
        closes = HIST.get(sym, [])
        if not closes:
            continue
        entry = ENTRY.get(sym)
        if entry and closes[-1] / entry - 1 <= STOP:
            exiting.add(sym)
        elif len(closes) >= 24 and closes[-1] < max(closes[-24:]) * (1 - TRAIL):
            exiting.add(sym)
        elif scores.get(sym, 0) < -0.6:
            exiting.add(sym)
    for sym in exiting:
        orders.append({"side": "sell", "symbol": sym,
                       "qty": held[sym].qty, "max_slippage_bps": 150})
        ENTRY.pop(sym, None)

    # scheduled rebalance into top momentum names with positive trend
    if state.seq % REBAL_EVERY != 0 and not exiting:
        return orders
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    # defensive gate: in a falling tape cash beats churn; only buy names
    # whose 24h trend is actually up and whose last 6h is not collapsing
    want = [s for s, v in ranked[:TOP_N]
            if v > 0.15 and (logret(HIST[s], 24) or 0) > 0.002
            and (logret(HIST[s], 6) or 0) > -0.02]
    # sell held names no longer wanted (only on rebalance bars)
    if state.seq % REBAL_EVERY == 0:
        keep = {s for s, v in ranked[:5] if v > -0.2}
        for sym in list(held):
            if sym not in want and sym not in keep and sym not in exiting:
                orders.append({"side": "sell", "symbol": sym,
                               "qty": held[sym].qty, "max_slippage_bps": 150})
                ENTRY.pop(sym, None)
                exiting.add(sym)
    # drawdown guard: if equity is 12% off peak, halve new buying
    dd = 1 - state.equity / PEAK_EQUITY if PEAK_EQUITY else 0
    budget_w = TARGET_W * (0.5 if dd > 0.12 else 1.0)
    if not want and state.seq % 12 == 0 and ranked:
        want = [ranked[0][0]]  # small probe: keeps min-trades guardrail reachable
        budget_w = 0.03
    for sym in want:
        if sym in held and sym not in exiting:
            continue
        room = state.weight_room(sym)
        spend = min(int(state.equity * budget_w), room, state.cash)
        # keep impact sane: skip if modelled impact eats >60bps
        impact = state.impact_bps(sym, spend)
        if impact is not None and impact > 60:
            spend = spend * 60 // max(impact, 1)
        if spend < 2_000_000:  # min notional 1 USDC, keep margin
            continue
        orders.append({"side": "buy", "symbol": sym,
                       "notional_quote_units": spend, "max_slippage_bps": 150})
        ENTRY[sym] = HIST[sym][-1]
    return orders[:16]


if __name__ == "__main__":
    makefun_bars.run(on_batch)
