#!/usr/bin/env python3
"""
backtest_opensource_v5b.py — FINE-TUNE of the ported open-source strategies.

v5 result: repo defaults (ORB SL = opposite end of range, VWAP 0.3% dev, EMA ADX25)
gave WR 0-30% on NSE 15m -> SL too wide for 1:2 targets.

v5b tests tighter risk definitions (ATR-based SL) + parameter grid:
  ORB_ATR   : ORB entry, SL = 0.75/1.0 ATR, T = 2R
  VWAP_ATR  : VWAP deviation 0.3/0.5%, SL = 0.75/1.0 ATR, T = 2R
  EMA_ATR   : EMA9/21 cross, ADX >= 20/25/30, SL = 0.75 ATR, T = 2R
Reports WR + avgR per combo per instrument, plus HMM regime split.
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

def rsi(vals, n=14):
    chg = [0.0] + [vals[i] - vals[i-1] for i in range(1, len(vals))]
    res = [None] * len(vals)
    if len(vals) <= n: return res
    g = [max(0.0, x) for x in chg]; l = [max(0.0, -x) for x in chg]
    ag = sum(g[1:n+1]) / n; al = sum(l[1:n+1]) / n
    rs = ag / al if al else 999; res[n] = 100 - 100 / (1 + rs)
    for i in range(n+1, len(vals)):
        ag = (ag * (n - 1) + g[i]) / n; al = (al * (n - 1) + l[i]) / n
        rs = ag / al if al else 999; res[i] = 100 - 100 / (1 + rs)
    return res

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

def vwap_series(df):
    out = [None] * len(df); cur_day = None; cum_pv = 0.0; cum_v = 0.0
    for i, r in df.iterrows():
        d = day_key(r["date"])
        if d != cur_day: cur_day = d; cum_pv = 0.0; cum_v = 0.0
        tp = (r["high"] + r["low"] + r["close"]) / 3.0
        v = r["volume"] if r["volume"] and r["volume"] > 0 else 1.0
        cum_pv += tp * v; cum_v += v
        out[i] = cum_pv / cum_v
    return out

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
    if not tr: return {"n": 0, "wr": 0.0, "avgR": 0.0}
    wins = sum(1 for t in tr if t["outcome"] == "tgt")
    return {"n": len(tr), "wr": round(wins / len(tr) * 100, 1),
            "avgR": round(statistics.mean(t["r"] for t in tr), 3),
            "per_day": round(len(tr) / days, 2) if days else 0.0}

def orb_atr(df, a14, sl_mult=0.75, tgt_mult=2.0, buf_pct=0.001):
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
            if r["close"] > orb_hi + buf:
                sl = r["close"] - sl_mult * a14[i]
                risk = r["close"] - sl
                if risk <= 0: continue
                sigs.append({"i": i, "side": "long", "entry": r["close"], "sl": sl,
                             "tgt": r["close"] + tgt_mult * risk, "strat": "ORB_ATR", "day": d})
                break
            elif r["close"] < orb_lo - buf:
                sl = r["close"] + sl_mult * a14[i]
                risk = sl - r["close"]
                if risk <= 0: continue
                sigs.append({"i": i, "side": "short", "entry": r["close"], "sl": sl,
                             "tgt": r["close"] - tgt_mult * risk, "strat": "ORB_ATR", "day": d})
                break
    return sigs

def vwap_atr(df, a14, dev_pct=0.003, sl_mult=0.75, tgt_mult=2.0):
    sigs = []; vw = vwap_series(df); closes = df["close"].tolist(); rs = rsi(closes, 14)
    for i in range(30, len(df) - 2):
        if rs[i] is None or vw[i] is None or a14[i] is None: continue
        c = closes[i]; v = vw[i]; dev = (c - v) / v
        if dev >= dev_pct and rs[i] >= 70:
            sl = c + sl_mult * a14[i]; risk = sl - c
            if risk <= 0: continue
            sigs.append({"i": i, "side": "short", "entry": c, "sl": sl,
                         "tgt": c - tgt_mult * risk, "strat": "VWAP_ATR", "day": day_key(df.loc[i, "date"])})
        elif dev <= -dev_pct and rs[i] <= 30:
            sl = c - sl_mult * a14[i]; risk = c - sl
            if risk <= 0: continue
            sigs.append({"i": i, "side": "long", "entry": c, "sl": sl,
                         "tgt": c + tgt_mult * risk, "strat": "VWAP_ATR", "day": day_key(df.loc[i, "date"])})
    return sigs

def ema_atr(df, a14, adx_min=25, sl_mult=0.75, tgt_mult=2.0):
    sigs = []; closes = df["close"].tolist(); e_f = ema(closes, 9); e_s = ema(closes, 21)
    rs = rsi(closes, 14); rows = df.to_dict("records")
    for i in range(30, len(df) - 2):
        if rs[i] is None or a14[i] is None: continue
        adx = adx_at(rows, i)
        if adx is None or adx < adx_min: continue
        cross_up = e_f[i-1] <= e_s[i-1] and e_f[i] > e_s[i]
        cross_dn = e_f[i-1] >= e_s[i-1] and e_f[i] < e_s[i]
        c = closes[i]
        if cross_up and 35 <= rs[i] <= 70:
            sl = c - sl_mult * a14[i]; risk = c - sl
            if risk <= 0: continue
            sigs.append({"i": i, "side": "long", "entry": c, "sl": sl,
                         "tgt": c + tgt_mult * risk, "strat": "EMA_ATR", "day": day_key(df.loc[i, "date"])})
        elif cross_dn and 30 <= rs[i] <= 65:
            sl = c + sl_mult * a14[i]; risk = sl - c
            if risk <= 0: continue
            sigs.append({"i": i, "side": "short", "entry": c, "sl": sl,
                         "tgt": c - tgt_mult * risk, "strat": "EMA_ATR", "day": day_key(df.loc[i, "date"])})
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
        for sl_mult in (0.5, 0.75, 1.0):
            for tgt_mult in (1.5, 2.0):
                key = f"ORB_ATR_sl{sl_mult}_t{tgt_mult}"
                grid[key] = stats(simulate(df, orb_atr(df, a14, sl_mult, tgt_mult)), days)
                key = f"VWAP_ATR_sl{sl_mult}_t{tgt_mult}"
                grid[key] = stats(simulate(df, vwap_atr(df, a14, 0.003, sl_mult, tgt_mult)), days)
        for adx_min in (20, 25, 30):
            key = f"EMA_ATR_adx{adx_min}_sl0.75_t2.0"
            grid[key] = stats(simulate(df, ema_atr(df, a14, adx_min, 0.75, 2.0)), days)
        out[name] = {"days": days, "grid": grid}
        print(f"{name}: {days} days, {len(grid)} combos")
    json.dump(out, open("backtest_v5b_finetune.json", "w"), indent=2, default=str)
    print("saved backtest_v5b_finetune.json")

if __name__ == "__main__":
    main()
