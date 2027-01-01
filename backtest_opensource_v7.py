#!/usr/bin/env python3
"""
backtest_opensource_v7.py — ORB optimisation for 4 index instruments:
  NIFTY (^NSEI), BANKNIFTY (^NSEBANK), NIFTYIT (^CNXIT), MIDNIFTY (^NSEMDCP50 / ^CNXMDCP)

Same method as v6: 15m bars, ORB (first 15-min range), ATR-based SL, ADX filter,
option premium model (delta 0.5, theta 0.6%/bar). Grid over sl_mult x tgt_mult x filter.
Ranking: WR first (n>=25), then avgR_prem.
"""
import json, statistics

def load_yf(ticker, interval, period="60d"):
    import yfinance as yf
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
    if df is None or len(df) == 0: return None
    df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).reset_index()
    return df.rename(columns={"Datetime": "date", "Date": "date", "Open": "open", "High": "high",
                              "Low": "low", "Close": "close", "Volume": "volume"})

def ema(vals, n):
    k = 2.0 / (n + 1); e = vals[0]; out = [e]
    for v in vals[1:]:
        e = v * k + e * (1 - k); out.append(e)
    return out

def atr(rows, n=14):
    trs = []
    for i in range(len(rows)):
        if i == 0: trs.append(rows[i]["high"] - rows[i]["low"]); continue
        h, l, pc = rows[i]["high"], rows[i]["low"], rows[i-1]["close"]
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    res = [None] * len(rows)
    if len(rows) <= n: return res
    a = sum(trs[1:n+1]) / n; res[n] = a
    for i in range(n+1, len(rows)):
        a = (a * (n - 1) + trs[i]) / n; res[i] = a
    return res

def adx_at(rows, i, n=14):
    if i < 2 * n: return None
    trs = []; pdm = []; ndm = []
    for k in range(i - 2*n + 1, i + 1):
        h, l, pc = rows[k]["high"], rows[k]["low"], rows[k-1]["close"]
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
        up = rows[k]["high"] - rows[k-1]["high"]; dn = rows[k-1]["low"] - rows[k]["low"]
        pdm.append(up if up > dn and up > 0 else 0); ndm.append(dn if dn > up and dn > 0 else 0)
    tr14 = sum(trs[:n]); p14 = sum(pdm[:n]); n14 = sum(ndm[:n])
    for k in range(n, len(trs)):
        tr14 = tr14 - tr14/n + trs[k]; p14 = p14 - p14/n + pdm[k]; n14 = n14 - n14/n + ndm[k]
    if tr14 == 0: return None
    pdi = 100 * p14 / tr14; ndi = 100 * n14 / tr14
    return 100 * abs(pdi - ndi) / (pdi + ndi) if (pdi + ndi) else 0

def day_key(d): return str(d)[:10]

def orb_signals(df, a14, sl_mult, tgt_mult, adx_min=None, buf_pct=0.001):
    rows = df.to_dict("records")
    sigs = []; days = {}
    for i, r in df.iterrows():
        days.setdefault(day_key(r["date"]), []).append(i)
    for d, idxs in days.items():
        if len(idxs) < 6: continue
        orb_hi = -1e18; orb_lo = 1e18; n_op = 0
        for i in idxs:
            ts = str(df.loc[i, "date"])
            if ts[11:16] <= "09:29":
                orb_hi = max(orb_hi, df.loc[i, "high"]); orb_lo = min(orb_lo, df.loc[i, "low"]); n_op += 1
            else: break
        if n_op == 0: continue
        buf = df.loc[idxs[0], "close"] * buf_pct
        for i in idxs[n_op:]:
            r = df.loc[i]
            if a14[i] is None: continue
            if adx_min is not None:
                adx = adx_at(rows, i)
                if adx is None or adx < adx_min: continue
            side = None
            if r["close"] > orb_hi + buf: side = "long"
            elif r["close"] < orb_lo - buf: side = "short"
            if side is None: continue
            entry = r["close"]
            if side == "long":
                sl = entry - sl_mult * a14[i]; risk = entry - sl
                if risk <= 0: continue
                sigs.append({"i": i, "side": "long", "entry": entry, "sl": sl,
                             "tgt": entry + tgt_mult * risk, "day": d})
            else:
                sl = entry + sl_mult * a14[i]; risk = sl - entry
                if risk <= 0: continue
                sigs.append({"i": i, "side": "short", "entry": entry, "sl": sl,
                             "tgt": entry - tgt_mult * risk, "day": d})
            break
    return sigs

def simulate(df, sigs, maxbars=16, theta_per_bar=0.006):
    highs = df["high"].tolist(); lows = df["low"].tolist(); closes = df["close"].tolist()
    out = []; used = set(); DELTA = 0.5
    for s in sigs:
        i = s["i"]
        if i in used: continue
        used.add(i)
        entry, sl, tgt, side = s["entry"], s["sl"], s["tgt"], s["side"]
        risk = abs(entry - sl)
        if risk <= 0: continue
        outcome = None; ex = None; j = i + 1
        while j < len(df) and j <= i + maxbars:
            hi, lo = highs[j], lows[j]
            if side == "long":
                if lo <= sl: outcome = "stop"; ex = sl; break
                if hi >= tgt: outcome = "tgt"; ex = tgt; break
            else:
                if hi >= sl: outcome = "stop"; ex = sl; break
                if lo <= tgt: outcome = "tgt"; ex = tgt; break
            j += 1
        if outcome is None:
            outcome = "timeout"; ex = closes[min(j, len(df)-1)]
        r_index = (ex - entry) / risk if side == "long" else (entry - ex) / risk
        bars_held = max(1, j - i)
        P0 = entry * 0.005
        theta_total = theta_per_bar * P0 * bars_held
        move = (ex - entry) if side == "long" else (entry - ex)
        risk_prem = DELTA * risk
        r_prem = (DELTA * move - theta_total) / risk_prem if risk_prem else 0
        out.append({**s, "outcome": outcome, "r": r_index, "r_prem": r_prem})
    return out

def stats(tr, days):
    if not tr: return {"n": 0, "wr": 0.0, "avgR": 0.0}
    wins = sum(1 for t in tr if t["outcome"] == "tgt")
    return {"n": len(tr), "wr": round(wins / len(tr) * 100, 1),
            "avgR": round(statistics.mean(t["r_prem"] for t in tr), 3)}

def main():
    cand = {
        "NIFTY": ["^NSEI"],
        "BANKNIFTY": ["^NSEBANK"],
        "NIFTYIT": ["^CNXIT"],
        "MIDNIFTY": ["^NSEMDCP50", "^CNXMDCP", "^NSEMDCP100"],
    }
    out = {}
    for name, tks in cand.items():
        df = None; used_tk = None
        for tk in tks:
            df = load_yf(tk, "15m", "60d")
            if df is not None and len(df) >= 120:
                used_tk = tk; break
            df = None
        if df is None:
            out[name] = {"error": "no data", "tried": tks}; print(name, "NO DATA"); continue
        days = len(set(day_key(d) for d in df["date"]))
        a14 = atr(df.to_dict("records"), 14)
        grid = {}
        for sl_mult in (0.4, 0.5, 0.6, 0.75):
            for tgt_mult in (1.0, 1.25, 1.5, 1.75, 2.0):
                for flt, kw in (("none", {}), ("adx20", {"adx_min": 20}), ("adx25", {"adx_min": 25})):
                    key = f"ORB_15m_sl{sl_mult}_t{tgt_mult}_{flt}"
                    grid[key] = stats(simulate(df, orb_signals(df, a14, sl_mult, tgt_mult, **kw)), days)
        out[name] = {"ticker": used_tk, "days": days, "bars": len(df), "grid": grid}
        top = sorted([(k, v) for k, v in grid.items() if v["n"] >= 25],
                     key=lambda kv: (-kv[1]["wr"], -kv[1]["avgR"]))[:4]
        print(f"{name} ({used_tk}) {days}d -> {top}")
    json.dump(out, open("backtest_v7_orb4.json", "w"), indent=2, default=str)
    print("saved backtest_v7_orb4.json")

if __name__ == "__main__":
    main()
