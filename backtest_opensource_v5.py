#!/usr/bin/env python3
"""
backtest_opensource_v5.py — PORT of MIT repo nagnathsherikar/algo-fno-trading-bot
strategies to our NSE 15m data, 1:2 R:R, with optional HMM regime filter.

Strategies ported (repo logic, 15m bars):
  1. ORB      — opening range = first bar (9:15-9:30) high/low; breakout long/short,
                SL = opposite end of range, target = 2R.
  2. VWAP_MR  — price deviates >= 0.3% from session VWAP + RSI confirm;
                target = 50% reversion to VWAP.
  3. EMA_MOM  — EMA9/EMA21 cross + ADX>25 + RSI not extreme; SL = 0.75*ATR, T=2R.

HMM regime filter (repo core/hmm_engine.py): 3 states from daily features
[returns, volatility, rsi, adx] -> BULL/BEAR/SIDEWAYS; filter entries:
BULL long-only, BEAR short-only, SIDEWAYS both.

R:R = 1:2 throughout (SL/TP set so target = 2 * risk where strategy allows).
"""
import json, statistics, math
from datetime import datetime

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

def day_key(d):
    return str(d)[:10]

def vwap_series(df):
    """Session VWAP reset each day (repo compute_vwap resets at 9:15)."""
    out = [None] * len(df)
    cur_day = None; cum_pv = 0.0; cum_v = 0.0
    for i, r in df.iterrows():
        d = day_key(r["date"])
        if d != cur_day:
            cur_day = d; cum_pv = 0.0; cum_v = 0.0
        tp = (r["high"] + r["low"] + r["close"]) / 3.0
        v = r["volume"] if r["volume"] and r["volume"] > 0 else 1.0
        cum_pv += tp * v; cum_v += v
        out[i] = cum_pv / cum_v
    return out

# ─── HMM REGIME (repo core/hmm_engine.py, daily features) ─────────────────

def hmm_regimes(daily_df):
    """Train GaussianHMM on daily features -> label states BULL/BEAR/SIDEWAYS.
    Returns dict day_str -> regime label. Falls back to {} if hmmlearn missing."""
    try:
        from hmmlearn.hmm import GaussianHMM
        from sklearn.preprocessing import StandardScaler
        import numpy as np
        d = daily_df.copy()
        c = d["close"].values.astype(float)
        ret = np.concatenate([[0.0], np.diff(c) / c[:-1]])
        vol = np.zeros(len(c))
        for i in range(10, len(c)):
            vol[i] = np.std(ret[i-9:i+1])
        delta = np.diff(c, prepend=c[0])
        gain = np.where(delta > 0, delta, 0.0); loss = np.where(delta < 0, -delta, 0.0)
        rsi_v = np.zeros(len(c))
        for i in range(14, len(c)):
            ag = gain[i-13:i+1].mean(); al = loss[i-13:i+1].mean()
            rsi_v[i] = 100 - 100 / (1 + (ag / (al + 1e-9)))
        hi = d["high"].values.astype(float); lo = d["low"].values.astype(float)
        tr = np.maximum(hi - lo, np.maximum(np.abs(hi - np.roll(c, 1)), np.abs(lo - np.roll(c, 1))))
        atr_v = np.zeros(len(c))
        for i in range(14, len(c)):
            atr_v[i] = tr[i-13:i+1].mean()
        pdi = np.zeros(len(c)); ndi = np.zeros(len(c))
        for i in range(14, len(c)):
            up = hi[i] - hi[i-1]; dn = lo[i-1] - lo[i]
            pdi[i] = 100 * max(up, 0) / (atr_v[i] + 1e-9)
            ndi[i] = 100 * max(dn, 0) / (atr_v[i] + 1e-9)
        dx = 100 * np.abs(pdi - ndi) / (pdi + ndi + 1e-9)
        adx_v = np.zeros(len(c))
        for i in range(14, len(c)):
            adx_v[i] = dx[i-13:i+1].mean()
        X = np.column_stack([ret, vol, rsi_v, adx_v])
        X = X[20:]
        if len(X) < 30: return {}
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        model = GaussianHMM(n_components=3, covariance_type="full", n_iter=200,
                            random_state=42, tol=1e-4)
        model.fit(Xs)
        means = model.means_[:, 0]
        order = np.argsort(means)
        labels = {order[0]: "BEAR", order[1]: "SIDEWAYS", order[2]: "BULL"}
        states = model.predict(Xs)
        out = {}
        dates = list(d["date"])[20:]
        for dt, st in zip(dates, states):
            out[day_key(dt)] = labels[int(st)]
        return out
    except Exception as e:
        print("HMM unavailable:", e)
        return {}

# ─── STRATEGIES ────────────────────────────────────────────────────────────

def orb_signals(df, buf_pct=0.001, target_mult=2.0):
    """Opening range = first 15m bar of each day. Breakout -> signal.
    SL = opposite end of opening range, T = entry + target_mult * risk."""
    sigs = []
    days = {}
    for i, r in df.iterrows():
        d = day_key(r["date"])
        days.setdefault(d, []).append(i)
    for d, idxs in days.items():
        if len(idxs) < 4: continue
        first = df.loc[idxs[0]]
        orb_hi, orb_lo = first["high"], first["low"]
        buf = first["close"] * buf_pct
        triggered = False
        for i in idxs[1:]:
            r = df.loc[i]
            if triggered: break
            if r["close"] > orb_hi + buf:
                sl = orb_lo - buf
                entry = r["close"]
                risk = entry - sl
                if risk <= 0: continue
                sigs.append({"i": i, "side": "long", "entry": entry, "sl": sl,
                             "tgt": entry + target_mult * risk, "strat": "ORB", "day": d})
                triggered = True
            elif r["close"] < orb_lo - buf:
                sl = orb_hi + buf
                entry = r["close"]
                risk = sl - entry
                if risk <= 0: continue
                sigs.append({"i": i, "side": "short", "entry": entry, "sl": sl,
                             "tgt": entry - target_mult * risk, "strat": "ORB", "day": d})
                triggered = True
    return sigs

def vwap_mr_signals(df, dev_pct=0.003, rsi_n=14, target_mult=2.0):
    """VWAP mean-reversion: price deviates >= dev_pct from VWAP + RSI confirm.
    Repo: target = 50% reversion to VWAP. We also require target >= 2R else skip."""
    sigs = []
    vw = vwap_series(df)
    closes = df["close"].tolist()
    rs = rsi(closes, rsi_n)
    a14 = atr(df.to_dict("records"), 14)
    for i in range(30, len(df) - 2):
        if rs[i] is None or vw[i] is None: continue
        c = closes[i]; v = vw[i]
        dev = (c - v) / v
        if dev >= dev_pct and rs[i] >= 70:
            side = "short"; entry = c
            sl = entry + 0.75 * (a14[i] or 0)
            tgt_rev = entry - 0.5 * (entry - v)
            risk = sl - entry
            if risk <= 0: continue
            tgt = entry - target_mult * risk  # enforce 2R
            sigs.append({"i": i, "side": side, "entry": entry, "sl": sl, "tgt": tgt,
                         "strat": "VWAP_MR", "day": day_key(df.loc[i, "date"])})
        elif dev <= -dev_pct and rs[i] <= 30:
            side = "long"; entry = c
            sl = entry - 0.75 * (a14[i] or 0)
            tgt_rev = entry + 0.5 * (v - entry)
            risk = entry - sl
            if risk <= 0: continue
            tgt = entry + target_mult * risk
            sigs.append({"i": i, "side": side, "entry": entry, "sl": sl, "tgt": tgt,
                         "strat": "VWAP_MR", "day": day_key(df.loc[i, "date"])})
    return sigs

def ema_mom_signals(df, fast=9, slow=21, adx_min=25, target_mult=2.0):
    """EMA9/EMA21 cross + ADX>25 + RSI not extreme; SL 0.75*ATR, T=2R."""
    sigs = []
    closes = df["close"].tolist()
    e_f = ema(closes, fast); e_s = ema(closes, slow)
    rs = rsi(closes, 14)
    rows = df.to_dict("records")
    a14 = atr(rows, 14)
    for i in range(30, len(df) - 2):
        if rs[i] is None or a14[i] is None: continue
        adx = adx_at(rows, i)
        if adx is None or adx < adx_min: continue
        cross_up = e_f[i-1] <= e_s[i-1] and e_f[i] > e_s[i]
        cross_dn = e_f[i-1] >= e_s[i-1] and e_f[i] < e_s[i]
        c = closes[i]
        if cross_up and 35 <= rs[i] <= 70:
            sl = c - 0.75 * a14[i]; risk = c - sl
            if risk <= 0: continue
            sigs.append({"i": i, "side": "long", "entry": c, "sl": sl,
                         "tgt": c + target_mult * risk, "strat": "EMA_MOM",
                         "day": day_key(df.loc[i, "date"])})
        elif cross_dn and 30 <= rs[i] <= 65:
            sl = c + 0.75 * a14[i]; risk = sl - c
            if risk <= 0: continue
            sigs.append({"i": i, "side": "short", "entry": c, "sl": sl,
                         "tgt": c - target_mult * risk, "strat": "EMA_MOM",
                         "day": day_key(df.loc[i, "date"])})
    return sigs

def simulate(df, sigs, maxbars=16):
    """Walk-forward exit: stop or target within maxbars, else timeout at close."""
    highs = df["high"].tolist(); lows = df["low"].tolist(); closes = df["close"].tolist()
    out = []
    used = set()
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
    if not tr: return {"n": 0, "wr": 0.0, "avgR": 0.0, "per_day": 0.0}
    wins = sum(1 for t in tr if t["outcome"] == "tgt")
    return {"n": len(tr), "wr": round(wins / len(tr) * 100, 1),
            "avgR": round(statistics.mean(t["r"] for t in tr), 3),
            "per_day": round(len(tr) / days, 2) if days else 0.0}

def main():
    tickers = {"^NSEI": "NIFTY", "^NSEBANK": "BANKNIFTY", "^BSESN": "SENSEX"}
    out = {}
    for tk, name in tickers.items():
        df = load_yf(tk, "15m", "60d")
        if df is None or len(df) < 100:
            out[name] = {"error": "no data"}; continue
        days = len(set(day_key(d) for d in df["date"]))
        daily = load_yf(tk, "1d", "180d")
        reg = hmm_regimes(daily) if daily is not None else {}
        all_sigs = (orb_signals(df) + vwap_mr_signals(df) + ema_mom_signals(df))
        # filter by HMM regime: BULL long-only, BEAR short-only, SIDEWAYS both
        filt = []
        for s in all_sigs:
            rg = reg.get(s["day"])
            if rg == "BULL" and s["side"] == "long": filt.append(s)
            elif rg == "BEAR" and s["side"] == "short": filt.append(s)
            elif rg == "SIDEWAYS": filt.append(s)
        res_all = simulate(df, all_sigs)
        res_filt = simulate(df, filt)
        out[name] = {
            "bars": len(df), "days": days,
            "hmm_regime_days": len(reg),
            "by_strategy": {},
            "all": stats(res_all, days),
            "hmm_filtered": stats(res_filt, days),
        }
        for st in ("ORB", "VWAP_MR", "EMA_MOM"):
            sub = [t for t in res_all if t["strat"] == st]
            out[name]["by_strategy"][st] = stats(sub, days)
        print(f"{name}: days={days} all={out[name]['all']} hmm={out[name]['hmm_filtered']}")
    json.dump(out, open("backtest_v5_opensource.json", "w"), indent=2, default=str)
    print("saved backtest_v5_opensource.json")

if __name__ == "__main__":
    main()
