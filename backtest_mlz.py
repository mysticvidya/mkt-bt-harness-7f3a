#!/usr/bin/env python3
"""
backtest_mlz.py — Momentum Launch Zone breakout win-rate at 1:2 R:R.
Runs on GitHub Actions (free) using public aswinv90 NIFTY/BANKNIFTY parquet data.

Entry rule (the product):
  - Detect MLZ (BB squeeze + tight Donchian range + trend + trigger at edge).
  - When price BREAKS the zone edge (close beyond zone_upper/lower), enter the
    option side at the next bar open, with a true 1:2 R:R stop/target.
  - Measures win rate, avgR, expectancy vs the plain momentum baseline.

This is the honest calibration for the "momentum launch zone" product the
Director described: find the launch place -> take the trade -> full follow-up.
"""
import json, statistics, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlz


def load_parquet(name, data_dir):
    import pandas as pd
    path = os.path.join(data_dir, name + ".parquet")
    if not os.path.exists(path):
        url = "https://raw.githubusercontent.com/aswinv90/indian-market-historical-data/main/data/INDICES/%s.parquet" % name
        df = pd.read_parquet(url)
    else:
        df = pd.read_parquet(path)
    df = df.reset_index()
    ren = {}
    for c in df.columns:
        cl = str(c).lower()
        if cl in ("date","datetime","timestamp"): ren[c] = "date"
        elif cl in ("open","high","low","close","volume"): ren[c] = cl
    df = df.rename(columns=ren)
    if "date" not in df.columns: df = df.rename(columns={df.columns[0]:"date"})
    df["date"] = pd.to_datetime(df["date"])
    for c in ["open","high","low","close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open","high","low","close"]).sort_values("date").reset_index(drop=True)
    return df


def adx_series(rows, n=14):
    """Wilder ADX from rows (open/high/low/close). Returns list aligned to rows."""
    out = [None]*len(rows)
    if len(rows) <= 2*n: return out
    trs = []; pdm = []; ndm = []
    for i in range(1, len(rows)):
        up = rows[i]["high"] - rows[i-1]["high"]
        dn = rows[i-1]["low"] - rows[i]["low"]
        pdm.append(max(up, 0) if up > dn else 0.0)
        ndm.append(max(dn, 0) if dn > up else 0.0)
        tr = max(rows[i]["high"]-rows[i]["low"], abs(rows[i]["high"]-rows[i-1]["close"]), abs(rows[i]["low"]-rows[i-1]["close"]))
        trs.append(tr)
    atr = sum(trs[:n])/n
    pdi = sum(pdm[:n])/n*100/atr if atr else 0
    ndi = sum(ndm[:n])/n*100/atr if atr else 0
    dx = abs(pdi-ndi)/(pdi+ndi)*100 if (pdi+ndi) else 0
    adx = dx
    out[n] = adx
    for i in range(n+1, len(rows)):
        atr = (atr*(n-1)+trs[i-1])/n
        pdi = (pdi*(n-1)+pdm[i-1])/n*100/atr if atr else 0
        ndi = (ndi*(n-1)+ndm[i-1])/n*100/atr if atr else 0
        dx = abs(pdi-ndi)/(pdi+ndi)*100 if (pdi+ndi) else 0
        adx = (adx*(n-1)+dx)/n
        out[i] = adx
    return out


def run_mlz_backtest(df, stop_mult=1.0, tgt_mult=2.0, look=10):
    """Signal on close of bar i (zone armed), enter at open of bar i+1, 1:2 R:R."""
    rows = df.to_dict("records")
    adxs = adx_series(rows)
    trades = []
    i = 60
    while i < len(rows)-2:
        a = adxs[i]
        if a is None or a < 20:
            i += 1; continue
        z = mlz.detect_zone(rows[:i+1], adx=a, look=look)
        if z.get("setup") in ("none", "armed"):
            # only take an actual trigger/breakout, not merely an armed zone
            i += 1; continue
        trigger = z.get("trigger")
        if trigger == "none":
            # price already broke out (setup=breakout) — direction from zone edge
            last_close = rows[i]["close"]
            trigger = "break_upper" if last_close > z["zone_upper"] else \
                      ("break_lower" if last_close < z["zone_lower"] else "none")
        if trigger == "none":
            i += 1; continue
        entry = rows[i+1]["open"]
        atr_v = mlz.atr(rows[:i+1], 14)[-1]
        if not atr_v: i += 1; continue
        if trigger == "break_upper":
            stop = entry - stop_mult*atr_v; tgt = entry + tgt_mult*atr_v
            side = "LONG"
        else:
            stop = entry + stop_mult*atr_v; tgt = entry - tgt_mult*atr_v
            side = "SHORT"
        outcome = None; ex = None; j = i+2
        while j < len(rows) and j < i+2+20:
            hi, lo = rows[j]["high"], rows[j]["low"]
            if side == "LONG":
                if lo <= stop: outcome="stop"; ex=stop; break
                if hi >= tgt: outcome="tgt"; ex=tgt; break
            else:
                if hi >= stop: outcome="stop"; ex=stop; break
                if lo <= tgt: outcome="tgt"; ex=tgt; break
            j += 1
        if outcome is None:
            outcome = "timeout"; ex = rows[min(j,len(rows)-1)]["close"]
        risk = abs(entry-stop)
        r = (ex-entry)/risk if side=="LONG" else (entry-ex)/risk
        trades.append({"side":side,"outcome":outcome,"r":r,"setup":z["setup"],
                       "adx":a,"range_atr":z.get("range_atr"),"squeeze":z.get("squeeze")})
        i = j
    return trades


def stats(tr):
    if not tr: return {"n":0,"wr":0,"avgR":0,"tgt":0,"stop":0,"timeout":0}
    wins = sum(1 for t in tr if t["outcome"]=="tgt")
    stops = sum(1 for t in tr if t["outcome"]=="stop")
    tos = sum(1 for t in tr if t["outcome"]=="timeout")
    return {"n":len(tr),"wr":wins/len(tr)*100,"avgR":statistics.mean(t["r"] for t in tr),
            "tgt":wins,"stop":stops,"timeout":tos}


def main():
    data_dir = os.environ.get("DATA_DIR", ".")
    out = {}
    for sym in ["NIFTY_50","NIFTY_BANK"]:
        try:
            df = load_parquet(sym, data_dir)
        except Exception as e:
            out[sym] = {"error": str(e)}; continue
        out[sym] = {"bars": len(df), "first": str(df["date"].iloc[0].date()),
                    "last": str(df["date"].iloc[-1].date()), "results": {}}
        for sm, tm in [(1.0,2.0),(0.75,1.5),(0.5,1.0)]:
            for look in [10, 15]:
                tr = run_mlz_backtest(df, sm, tm, look)
                out[sym]["results"]["%sATR/%sATR look%d" % (sm,tm,look)] = stats(tr)
    print(json.dumps(out, indent=2, default=str))
    with open("mlz_backtest_results.json","w") as f:
        json.dump(out, f, indent=2, default=str)
    print("saved mlz_backtest_results.json")


if __name__ == "__main__":
    main()
