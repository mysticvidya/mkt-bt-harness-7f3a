#!/usr/bin/env python3
"""
NSE index 1:2 R:R win-rate backtest (free, honest).
Data: GitHub aswinv90/indian-market-historical-data (NIFTY_50 / NIFTY_BANK daily parquet).
Purpose: calibrate the live option-buying signal to Risk:Reward 1:2 with a target win
rate, and REPORT THE HONEST NUMBER. No cherry-picking.

Runs on the OPEN-OPEN basis: signal on close of bar i, enter at open of bar i+1,
SL/TGT measured in ATR units from entry, resolved bar-by-bar. Counts:
  - win% = fraction where target is hit before stop (for 1:2 R:R)
  - avgR, expectancy, total trades
Sweeps entry filters and R:R variants so the tradeoff is visible.
"""
import json, statistics, urllib.request, os, io

DATA_DIR = os.environ.get("DATA_DIR", ".")
def load_parquet(name):
    # pandas + pyarrow are available on the runner
    import pandas as pd
    path = os.path.join(DATA_DIR, name + ".parquet")
    if not os.path.exists(path):
        url = "https://raw.githubusercontent.com/aswinv90/indian-market-historical-data/main/data/INDICES/%s.parquet" % name
        df = pd.read_parquet(url)
    else:
        df = pd.read_parquet(path)
    df = df.reset_index()
    # standardize case-insensitively
    ren = {}
    for c in df.columns:
        cl = str(c).lower()
        if cl in ("date","datetime","timestamp") and c not in ren:
            ren[c] = "date"
        elif cl in ("open","high","low","close","volume"):
            ren[c] = cl
    df = df.rename(columns=ren)
    if "date" not in df.columns:
        df = df.rename(columns={df.columns[0]:"date"})
    df["date"] = pd.to_datetime(df["date"])
    # numeric coercion
    for c in ["open","high","low","close","volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open","high","low","close"]).sort_values("date").reset_index(drop=True)
    return df

def ema(vals, n):
    k = 2/(n+1); e = vals[0]; out = [e]
    for v in vals[1:]:
        e = v*k + e*(1-k); out.append(e)
    return out

def rsi(vals, n=14):
    out = [0.0]
    for i in range(1, len(vals)):
        out.append(vals[i]-vals[i-1])
    res = [None]*len(vals)
    if len(vals) <= n: return res
    gains = [max(0.0,x) for x in out]; losses = [max(0.0,-x) for x in out]
    ag = sum(gains[1:n+1])/n; al = sum(losses[1:n+1])/n
    rs = ag/al if al else 999; res[n] = 100-100/(1+rs)
    for i in range(n+1, len(vals)):
        ag = (ag*(n-1)+gains[i])/n; al = (al*(n-1)+losses[i])/n
        rs = ag/al if al else 999; res[i] = 100-100/(1+rs)
    return res

def atr(rows, n=14):
    trs = []
    for i in range(len(rows)):
        if i == 0:
            trs.append(rows[i]["high"]-rows[i]["low"]); continue
        h,l,pc = rows[i]["high"], rows[i]["low"], rows[i-1]["close"]
        trs.append(max(h-l, abs(h-pc), abs(l-pc)))
    res = [None]*len(rows)
    if len(rows) <= n: return res
    a = sum(trs[1:n+1])/n; res[n] = a
    for i in range(n+1, len(rows)):
        a = (a*(n-1)+trs[i])/n; res[i] = a
    return res

def run_sweep(df, stop_mult, tgt_mult, mode="long", maxbars=20):
    closes = df["close"].tolist()
    highs = df["high"].tolist(); lows = df["low"].tolist(); opens = df["open"].tolist()
    e20 = ema(closes, 20); e50 = ema(closes, 50)
    r14 = rsi(closes, 14); a14 = atr(df.to_dict("records"), 14)
    trades = []
    i = 50
    while i < len(df)-2:
        c = closes[i]; a = a14[i]
        if a is None or a <= 0: i += 1; continue
        if mode == "long":
            sig = (c > e20[i]) and (r14[i] is not None and r14[i] > 55) and (e20[i] > e50[i])
        else:
            sig = (c < e20[i]) and (r14[i] is not None and r14[i] < 45) and (e20[i] < e50[i])
        if not sig: i += 1; continue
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

def stats(tr):
    if not tr: return {"n":0,"wr":0,"avgR":0,"exp":0,"tgt":0,"stop":0,"timeout":0}
    wins = sum(1 for t in tr if t["outcome"]=="tgt")
    stops = sum(1 for t in tr if t["outcome"]=="stop")
    tos = sum(1 for t in tr if t["outcome"]=="timeout")
    avg = statistics.mean(t["r"] for t in tr) if tr else 0
    return {"n":len(tr),"wr":wins/len(tr)*100,"avgR":avg,"exp":avg,
            "tgt":wins,"stop":stops,"timeout":tos}

def main():
    out = {}
    for sym in ["NIFTY_50", "NIFTY_BANK"]:
        df = load_parquet(sym)
        out[sym] = {"bars": len(df), "first": str(df["date"].iloc[0].date()),
                    "last": str(df["date"].iloc[-1].date()), "results": {}}
        variants = [(0.5,1.0,"0.5ATR/1.0ATR 1:2"), (0.75,1.5,"0.75ATR/1.5ATR 1:2"),
                    (1.0,2.0,"1.0ATR/2.0ATR 1:2"), (1.5,3.0,"1.5ATR/3.0ATR 1:2")]
        for sm, tm, label in variants:
            for mode in ["long","short"]:
                tr = run_sweep(df, sm, tm, mode)
                key = label + (" LONG" if mode=="long" else " SHORT")
                out[sym]["results"][key] = stats(tr)
    print(json.dumps(out, indent=2, default=str))
    with open("backtest_results.json","w") as f:
        json.dump(out, f, indent=2, default=str)
    print("saved backtest_results.json")

if __name__ == "__main__":
    main()
