#!/usr/bin/env python3
"""
backtest_nse_1x2_v2.py — CONFLUENCE-FILTERED 1:2 R:R win-rate backtest.
Goal: push win rate above the ~40% baseline at TRUE 1:2 R:R by adding confluence
filters, so the live signal is STRONGER (Director: 70% WR target, honestly bounded).

Filters added on top of v1 (trend + RSI):
  1. MLZ squeeze   — Bollinger width <= 0.75x its 60-bar mean (momentum launch zone)
  2. ADX >= 20     — trending (no chop)
  3. Weekly trend  — EMA20 > EMA50 on weekly bars (higher-timeframe alignment)
  4. Volume        — current volume >= 1.2x its 20-bar mean (participation)
Each filter is toggled so we can see the marginal effect on WR and expectancy.

Data: GitHub aswinv90/indian-market-historical-data (NIFTY_50 / NIFTY_BANK daily parquet).
Runs on GitHub Actions (free) per the free-resources-first rule.
"""
import json, statistics, os, sys

DATA_DIR = os.environ.get("DATA_DIR", ".")

def load_parquet(name):
    import pandas as pd
    path = os.path.join(DATA_DIR, name + ".parquet")
    if os.path.exists(path):
        df = pd.read_parquet(path)
    else:
        url = "https://raw.githubusercontent.com/aswinv90/indian-market-historical-data/main/data/INDICES/%s.parquet" % name
        df = pd.read_parquet(url)
    df = df.reset_index()
    ren = {}
    for c in df.columns:
        cl = str(c).lower()
        if cl in ("date", "datetime", "timestamp") and c not in ren:
            ren[c] = "date"
        elif cl in ("open", "high", "low", "close", "volume"):
            ren[c] = cl
    df = df.rename(columns=ren)
    if "date" not in df.columns:
        df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"])
    for c in ["open", "high", "low", "close", "volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("date").reset_index(drop=True)
    return df


def ema(vals, n):
    if not vals: return []
    k = 2/(n+1); e = vals[0]; out = [e]
    for v in vals[1:]:
        e = v*k + e*(1-k); out.append(e)
    return out


def rsi(vals, n=14):
    if not vals: return []
    chg = [0.0]
    for i in range(1, len(vals)):
        chg.append(vals[i]-vals[i-1])
    res = [None]*len(vals)
    if len(vals) <= n: return res
    gains = [max(0.0, x) for x in chg]; losses = [max(0.0, -x) for x in chg]
    ag = sum(gains[1:n+1])/n; al = sum(losses[1:n+1])/n
    rs = ag/al if al else 999; res[n] = 100-100/(1+rs)
    for i in range(n+1, len(vals)):
        ag = (ag*(n-1)+gains[i])/n; al = (al*(n-1)+losses[i])/n
        rs = ag/al if al else 999; res[i] = 100-100/(1+rs)
    return res


def atr(rows, n=14):
    if not rows: return []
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


def bollinger_width_at(closes, n=20, k=2, i=None):
    """BB width at bar i (None = last). Returns (width, mean60)."""
    if i is None: i = len(closes)-1
    if i+1 < n: return None, None
    window = closes[i+1-n:i+1]
    m = sum(window)/n
    var = sum((x-m)**2 for x in window)/n
    sd = var**0.5
    w = (2*k*sd/m) if m else 0
    # mean width over last 60 bars up to i
    widths = []
    for j in range(max(n, i-60+1), i+1):
        wj = closes[j+1-n:j+1]
        mj = sum(wj)/n
        vj = sum((x-mj)**2 for x in wj)/n
        sj = vj**0.5
        widths.append((2*k*sj/mj) if mj else 0)
    return w, (sum(widths)/len(widths) if widths else w)


def run_sweep(df, stop_mult, tgt_mult, mode="long", filters=None, maxbars=20):
    """filters = dict of bools: squeeze, adx, weekly_trend, volume."""
    filters = filters or {}
    closes = df["close"].tolist()
    highs = df["high"].tolist(); lows = df["low"].tolist(); opens = df["open"].tolist()
    vols = df["volume"].tolist() if "volume" in df.columns else [0]*len(df)
    e20 = ema(closes, 20); e50 = ema(closes, 50)
    r14 = rsi(closes, 14); a14 = atr(df.to_dict("records"), 14)
    dates = df["date"].tolist()

    # Weekly bars for HTF trend
    wk = df.set_index("date").resample("W").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna().reset_index()
    wk_close = wk["close"].tolist()
    wk_e20 = ema(wk_close, 20); wk_e50 = ema(wk_close, 50)

    # map each daily date -> its weekly bar index (for HTF trend)
    from bisect import bisect_right
    wk_dates = wk["date"].tolist()
    def wk_idx(d):
        return bisect_right(wk_dates, d) - 1

    trades = []
    i = 50
    while i < len(df)-2:
        c = closes[i]; a = a14[i]
        if a is None or a <= 0: i += 1; continue
        # base trend filter
        if mode == "long":
            sig = (c > e20[i]) and (r14[i] is not None and r14[i] > 55) and (e20[i] > e50[i])
        else:
            sig = (c < e20[i]) and (r14[i] is not None and r14[i] < 45) and (e20[i] < e50[i])
        if not sig: i += 1; continue

        # CONFLUENCE FILTERS (each optional)
        ok = True
        if filters.get("squeeze"):
            w, wm = bollinger_width_at(closes, 20, 2, i)
            if w is None or wm is None or not (w <= wm * 0.75):
                ok = False
        if filters.get("adx"):
            # ADX via Wilder on the daily series (simplified DMI)
            adx_val = simple_adx(df, i)
            if adx_val is None or adx_val < 20:
                ok = False
        if filters.get("weekly_trend"):
            wi = wk_idx(dates[i])
            if wi < 20: ok = False
            elif mode == "long" and not (wk_e20[wi] > wk_e50[wi]):
                ok = False
            elif mode == "short" and not (wk_e20[wi] < wk_e50[wi]):
                ok = False
        if filters.get("volume"):
            vnow = vols[i]
            vmean = sum(vols[i-19:i+1])/20 if i >= 19 else 0
            if vnow == 0 or vmean == 0 or not (vnow >= 1.2*vmean):
                ok = False
        if not ok: i += 1; continue

        entry = opens[i+1]
        if mode == "long":
            stop = entry - stop_mult*a; tgt = entry + tgt_mult*a
        else:
            stop = entry + stop_mult*a; tgt = entry - tgt_mult*a
        outcome = None; ex = None; j = i+2
        while j < len(df) and j < i+2+maxbars:
            hi, lo = highs[j], lows[j]
            if mode == "long":
                if lo <= stop: outcome="stop"; ex=stop; break
                if hi >= tgt: outcome="tgt"; ex=tgt; break
            else:
                if hi >= stop: outcome="stop"; ex=stop; break
                if lo <= tgt: outcome="tgt"; ex=tgt; break
            j += 1
        if outcome is None:
            outcome = "timeout"; ex = closes[min(j, len(df)-1)]
        risk = abs(entry-stop)
        r = (ex-entry)/risk if mode == "long" else (entry-ex)/risk
        trades.append({"outcome": outcome, "r": r})
        i = j
    return trades


def simple_adx(df, i, n=14):
    """ADX at bar i via Wilder DMI (compact). Returns float or None."""
    if i < 2*n: return None
    trs = []; pdm = []; ndm = []
    for k in range(max(1, i-2*n+1), i+1):
        h, l, pc = df["high"].iloc[k], df["low"].iloc[k], df["close"].iloc[k-1]
        trs.append(max(h-l, abs(h-pc), abs(l-pc)))
        up = df["high"].iloc[k]-df["high"].iloc[k-1]
        dn = df["low"].iloc[k-1]-df["low"].iloc[k]
        pdm.append(up if up > dn and up > 0 else 0)
        ndm.append(dn if dn > up and dn > 0 else 0)
    # Wilder smooth
    tr14 = sum(trs[:n]); p14 = sum(pdm[:n]); n14 = sum(ndm[:n])
    for k in range(n, len(trs)):
        tr14 = tr14 - tr14/n + trs[k]
        p14 = p14 - p14/n + pdm[k]
        n14 = n14 - n14/n + ndm[k]
    if tr14 == 0: return None
    pdi = 100*p14/tr14; ndi = 100*n14/tr14
    dx = 100*abs(pdi-ndi)/(pdi+ndi) if (pdi+ndi) else 0
    return dx


def stats(tr):
    if not tr: return {"n":0,"wr":0,"avgR":0,"tgt":0,"stop":0,"timeout":0}
    wins = sum(1 for t in tr if t["outcome"]=="tgt")
    stops = sum(1 for t in tr if t["outcome"]=="stop")
    tos = sum(1 for t in tr if t["outcome"]=="timeout")
    avg = statistics.mean(t["r"] for t in tr) if tr else 0
    return {"n":len(tr),"wr":wins/len(tr)*100,"avgR":avg,"tgt":wins,"stop":stops,"timeout":tos}


def main():
    out = {}
    # filter combos: baseline (v1) and each added confluence
    combos = [
        ("baseline", {}),
        ("+squeeze", {"squeeze": True}),
        ("+adx", {"adx": True}),
        ("+weekly", {"weekly_trend": True}),
        ("+volume", {"volume": True}),
        ("+squeeze+adx", {"squeeze": True, "adx": True}),
        ("+all", {"squeeze": True, "adx": True, "weekly_trend": True, "volume": True}),
    ]
    for sym in ["NIFTY_50", "NIFTY_BANK"]:
        df = load_parquet(sym)
        out[sym] = {"bars": len(df), "first": str(df["date"].iloc[0].date()),
                    "last": str(df["date"].iloc[-1].date()), "combos": {}}
        for combo, filters in combos:
            for sm, tm, label in [(0.75,1.5,"0.75ATR/1.5ATR 1:2"), (1.0,2.0,"1.0ATR/2.0ATR 1:2")]:
                for mode in ["long","short"]:
                    tr = run_sweep(df, sm, tm, mode, filters)
                    key = f"{combo} | {label} {'LONG' if mode=='long' else 'SHORT'}"
                    out[sym]["combos"][key] = stats(tr)
    print(json.dumps(out, indent=2, default=str))
    with open("backtest_v2_results.json","w") as f:
        json.dump(out, f, indent=2, default=str)
    print("saved backtest_v2_results.json")


if __name__ == "__main__":
    main()
