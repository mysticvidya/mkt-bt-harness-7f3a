#!/usr/bin/env python3
"""
mlz.py — Momentum Launch Zone (MLZ) detection for NIFTY/BANKNIFTY.
The "place from where we expect coming momentum" (Director product vision).

A Momentum Launch Zone is a TIGHT CONSOLIDATION / COIL whose breakout edge is the
trade trigger:
  - The zone = the recent price range that price is squeezing into (volatility squeeze).
  - Breakout of the zone edge = the momentum window opens -> buy the option.
  - The zone is "armed" only when the squeeze is genuine (BB width contraction)
    and the broader structure is a trend (ADX >= 20, price above/below key SMA).

Zones are computed from daily bars (NIFTY / NSE_INDEX via OpenAlgo or parquet).

Output (dict):
  {
    "zone_upper": float, "zone_lower": float, "zone_mid": float,
    "bb_width": float, "bb_width_prev": float, "squeeze": bool,
    "range_pct": float, "range_atr": float,
    "trend_dir": "UP"|"DOWN"|"FLAT", "adx": float,
    "trigger": "break_upper"|"break_lower"|"none",
    "setup": "squeeze_breakout"|"coil"|"none",
    "score": int, "notes": [str]
  }

Free-resources-first: the heavy backtest of this logic runs on GitHub Actions
(see backtest_nse_1x2.py) using the public aswinv90 parquet data.
"""

import statistics


def ema(vals, n):
    k = 2/(n+1); e = vals[0]; out = [e]
    for v in vals[1:]:
        e = v*k + e*(1-k); out.append(e)
    return out


def sma(vals, n):
    out = [None]*len(vals)
    for i in range(len(vals)):
        if i+1 >= n:
            out[i] = sum(vals[i+1-n:i+1])/n
    return out


def atr(rows, n=14):
    trs = []
    for i in range(len(rows)):
        if i == 0:
            trs.append(rows[i]["high"]-rows[i]["low"]); continue
        h, l, pc = rows[i]["high"], rows[i]["low"], rows[i-1]["close"]
        trs.append(max(h-l, abs(h-pc), abs(l-pc)))
    res = [None]*len(rows)
    if len(rows) <= n: return res
    a = sum(trs[1:n+1])/n; res[n] = a
    for i in range(n+1, len(rows)):
        a = (a*(n-1)+trs[i])/n; res[i] = a
    return res


def bollinger_width(closes, n=20, k=2):
    """BB width for the last bar + previous bar + the mean width of the last 60 bars.
    Returns (width_now, width_prev, width_mean60, mid, upper, lower)."""
    if len(closes) < n+2: return (None,)*6
    def _w(i):
        window = closes[i+1-n:i+1]
        m = sum(window)/n
        var = sum((x-m)**2 for x in window)/n
        sd = var**0.5
        return (2*k*sd/m if m else 0), m, m+k*sd, m-k*sd
    w_now, mid, up, lo = _w(len(closes)-1)
    w_prev = _w(len(closes)-2)[0]
    # mean width over the last 60 bars (the squeeze baseline)
    widths = []
    for i in range(max(n, len(closes)-60), len(closes)):
        widths.append(_w(i)[0])
    w_mean = sum(widths)/len(widths) if widths else w_now
    return w_now, w_prev, w_mean, mid, up, lo


def donchian_range(rows, look=10):
    """Donchian high/low over the last `look` bars (excl. the live bar)."""
    window = rows[-look-1:-1] if len(rows) > look else rows
    hi = max(r["high"] for r in window)
    lo = min(r["low"] for r in window)
    return hi, lo


def detect_zone(rows, adx=None, look=10, squeeze_threshold=0.6, min_range_atr=0.3):
    """
    Detect a Momentum Launch Zone from the last completed daily bars.
    `rows` = list of dicts with open/high/low/close (chronological).
    """
    if len(rows) < 40:
        return {"setup": "none", "notes": ["insufficient data"]}
    closes = [r["close"] for r in rows]
    atr_vals = atr(rows, 14)
    a_now = atr_vals[-1]
    if not a_now:
        return {"setup": "none", "notes": ["no ATR"]}

    # Bollinger squeeze: width now well below its recent (60-bar) mean.
    bw, bw_prev, bw_mean, bb_mid, bb_up, bb_lo = bollinger_width(closes, 20, 2)
    if bw is None:
        return {"setup": "none", "notes": ["no BB"]}
    # Squeeze = width is meaningfully below its 60-bar baseline (e.g. <= 75% of mean)
    squeeze = bw_mean is not None and bw <= bw_mean * 0.75

    # Donchian zone (the consolidation range)
    dz_hi, dz_lo = donchian_range(rows, look)
    range_pct = (dz_hi-dz_lo)/closes[-1]*100 if closes[-1] else 0
    range_atr = (dz_hi-dz_lo)/a_now if a_now else 0

    # Trend structure via SMA20 vs SMA50 + ADX
    s20 = sma(closes, 20)[-1]; s50 = sma(closes, 50)[-1]
    if s20 and s50:
        trend_dir = "UP" if s20 > s50 else ("DOWN" if s20 < s50 else "FLAT")
    else:
        trend_dir = "FLAT"
    adx_use = adx if adx is not None else 0

    # Trigger edge: price near one edge of the zone -> the breakout is the trigger.
    last_close = closes[-1]
    dist_up = (dz_hi - last_close)/a_now if a_now else 0
    dist_dn = (last_close - dz_lo)/a_now if a_now else 0
    trigger = "none"
    if dist_up <= 0.25 and trend_dir != "DOWN":
        trigger = "break_upper"
    elif dist_dn <= 0.25 and trend_dir != "UP":
        trigger = "break_lower"

    # Score: squeeze + trend + range tightness + ADX
    score = 0; notes = []
    if squeeze: score += 3; notes.append(f"BB squeeze {bw:.3f}<=0.75x mean {bw_mean:.3f}")
    if adx_use >= 20:
        score += 2; notes.append(f"ADX {adx_use:.1f} trend")
        if trend_dir == "UP": notes.append("structure UP")
        elif trend_dir == "DOWN": notes.append("structure DOWN")
    if range_atr <= 1.0 and range_atr >= min_range_atr:
        score += 1; notes.append(f"tight range {range_atr:.1f}ATR")
    if trigger != "none":
        score += 2; notes.append(f"trigger {trigger} (at edge)")

    # Setup: a Momentum Launch Zone is ARMED when a genuine squeeze + trend exist,
    # and the price is at/near the consolidation edge (breakout imminent). We fire
    # when the breakout actually happens too (price beyond the zone edge).
    setup = "none"
    if squeeze and adx_use >= 20:
        # zone armed; trigger if price at edge OR just broke through
        if trigger != "none":
            setup = "squeeze_breakout"
        elif last_close > dz_hi or last_close < dz_lo:
            setup = "breakout"
        else:
            setup = "armed"
    elif range_atr <= 1.2 and trigger != "none":
        setup = "coil"

    return {
        "zone_upper": dz_hi, "zone_lower": dz_lo,
        "zone_mid": (dz_hi+dz_lo)/2,
        "bb_width": bw, "bb_width_prev": bw_prev, "squeeze": squeeze,
        "range_pct": range_pct, "range_atr": range_atr,
        "trend_dir": trend_dir, "adx": adx_use,
        "trigger": trigger, "setup": setup,
        "score": score, "notes": notes,
    }


if __name__ == "__main__":
    import json, sys
    # quick self-test on synthetic data if no file
    if len(sys.argv) > 1 and sys.argv[1].endswith(".json"):
        rows = json.load(open(sys.argv[1]))
        print(json.dumps(detect_zone(rows, adx=22), indent=2, default=str))
    else:
        # synthetic tightening coil
        import random
        random.seed(7)
        rows = []
        price = 25000
        for i in range(60):
            amp = max(60, 400 - i*6)  # tightening
            o = price; c = price + random.uniform(-amp/2, amp/2)
            rows.append({"open": o, "high": max(o,c)+random.uniform(10, amp*0.4),
                         "low": min(o,c)-random.uniform(10, amp*0.4), "close": c})
            price = c
        print(json.dumps(detect_zone(rows, adx=24), indent=2, default=str))
