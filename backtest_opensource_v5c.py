#!/usr/bin/env python3
"""
backtest_opensource_v5c.py — ORB fine-tune grid (Director: R:R fix nahi,
win-rate ke saath match karo).

Finer ORB grid: sl_mult in (0.4,0.5,0.6,0.75,1.0) x tgt_mult in (1.0,1.25,1.5,1.75,2.0)
plus optional filters:
  - trend filter (ADX>=20 + EMA50 alignment)
  - maxbars 8/16
Reports n, wr, avgR, and expectancy per day for ranking.
"""
import json, statistics

def load_yf(ticker, interval="15m", period="60d"):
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

def simulate(df, sigs, maxbars=16):
    highs = df["high"].tolist(); lows = df["low"].tolist(); closes = df["close"].tolist()
    out = []; used = set()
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
        r = (ex - entry) / risk if side == "long" else (entry - ex) / risk
        out.append({**s, "outcome": outcome, "r": r})
    return out

def stats(tr, days):
    if not tr: return {"n": 0, "wr": 0.0, "avgR": 0.0, "exp_day": 0.0}
    wins = sum(1 for t in tr if t["outcome"] == "tgt")
    avgR = statistics.mean(t["r"] for t in tr)
    return {"n": len(tr), "wr": round(wins / len(tr) * 100, 1),
            "avgR": round(avgR, 3),
            "exp_day": round(avgR * len(tr) / days, 3) if days else 0.0}

def orb(df, a14, sl_mult, tgt_mult, maxbars, buf_pct=0.001, adx_min=None, ema_trend=False):
    closes = df["close"].tolist()
    rows = df.to_dict("records")
    e50 = ema(closes, 50)
    sigs = []
    days = {}
    for i, r in df.iterrows():
        days.setdefault(day_key(r["date"]), []).append(i)
    for d, idxs in days.items():
        if len(idxs) < 4: continue
        first = df.loc[idxs[0]]
        orb_hi, orb_lo = first["high"], first["low"]
        buf = first["close"] * buf_pct
        for i in idxs[1:]:
            r = df.loc[i]
            if a14[i] is None: continue
            if adx_min is not None:
                adx = adx_at(rows, i)
                if adx is None or adx < adx_min: continue
            side = None
            if r["close"] > orb_hi + buf: side = "long"
            elif r["close"] < orb_lo - buf: side = "short"
            if side is None: continue
            if ema_trend:
                if side == "long" and not (r["close"] > e50[i]): continue
                if side == "short" and not (r["close"] < e50[i]): continue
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

def main():
    tickers = {"^NSEI": "NIFTY", "^NSEBANK": "BANKNIFTY", "^BSESN": "SENSEX"}
    out = {}
    for tk, name in tickers.items():
        df = load_yf(tk, "15m", "60d")
        if df is None or len(df) < 100: out[name] = {"error": "no data"}; continue
        days = len(set(day_key(d) for d in df["date"]))
        a14 = atr(df.to_dict("records"), 14)
        grid = {}
        for sl_mult in (0.4, 0.5, 0.6, 0.75, 1.0):
            for tgt_mult in (1.0, 1.25, 1.5, 1.75, 2.0):
                for maxbars in (8, 16):
                    key = f"ORB_sl{sl_mult}_t{tgt_mult}_mb{maxbars}"
                    grid[key] = stats(simulate(df, orb(df, a14, sl_mult, tgt_mult, maxbars), maxbars), days)
        # filtered variants (best sl/tgt combos)
        for sl_mult, tgt_mult in ((0.5, 2.0), (0.5, 1.5), (0.75, 2.0), (1.0, 2.0)):
            key = f"ORB_sl{sl_mult}_t{tgt_mult}_adx20"
            grid[key] = stats(simulate(df, orb(df, a14, sl_mult, tgt_mult, 16, adx_min=20), 16), days)
            key = f"ORB_sl{sl_mult}_t{tgt_mult}_ema50"
            grid[key] = stats(simulate(df, orb(df, a14, sl_mult, tgt_mult, 16, ema_trend=True), 16), days)
        out[name] = {"days": days, "grid": grid}
        top = sorted(grid.items(), key=lambda kv: -kv[1]["avgR"])[:3]
        print(f"{name}: top avgR -> {top}")
    json.dump(out, open("backtest_v5c_orb.json", "w"), indent=2, default=str)
    print("saved backtest_v5c_orb.json")

if __name__ == "__main__":
    main()
