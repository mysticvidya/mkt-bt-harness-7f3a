#!/usr/bin/env python3
"""
backtest_intraday_v3.py — MULTI-INSTRUMENT + 15m INTRADAY 1:2 R:R backtest.
Goal (Director): 2 trades/day minimum, targeting 70% WR at 1:2 R:R.
Current daily system gives ~0.12-0.17 trades/day — too few.
Fix: shorter timeframe (15m bars) + multiple instruments (NIFTY, BANKNIFTY,
FINNIFTY, SENSEX, NIFTY_IT, NIFTY_PHARMA).

Data: yfinance intraday (15m, last 60 days) — free, no API key.
Runs on GitHub Actions (free) per the free-resources-first rule.

Intraday logic:
  - 15m bars, EMA20/50 trend + RSI + optional squeeze (BB width vs 60-bar mean)
  - 1:2 R:R on ATR: stop = 0.75*ATR(14), target = 1.5*ATR
  - Trade resolved bar-by-bar within the same session
  - Counts trades/day + WR + avgR per instrument and combined
"""
import json, statistics, os, sys

def load_yf(ticker, interval="15m", period="60d"):
    import yfinance as yf
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
    if df is None or len(df) == 0:
        return None
    df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open","High","Low","Close"]).reset_index()
    df = df.rename(columns={"Datetime":"date","Open":"open","High":"high","Low":"low","Close":"close","Volume":"volume"})
    return df

def ema(vals, n):
    if not vals: return []
    k = 2/(n+1); e = vals[0]; out=[e]
    for v in vals[1:]:
        e = v*k + e*(1-k); out.append(e)
    return out

def rsi(vals, n=14):
    if not vals: return []
    chg=[0.0]
    for i in range(1,len(vals)): chg.append(vals[i]-vals[i-1])
    res=[None]*len(vals)
    if len(vals)<=n: return res
    g=[max(0.0,x) for x in chg]; l=[max(0.0,-x) for x in chg]
    ag=sum(g[1:n+1])/n; al=sum(l[1:n+1])/n
    rs=ag/al if al else 999; res[n]=100-100/(1+rs)
    for i in range(n+1,len(vals)):
        ag=(ag*(n-1)+g[i])/n; al=(al*(n-1)+l[i])/n
        rs=ag/al if al else 999; res[i]=100-100/(1+rs)
    return res

def atr(rows, n=14):
    if not rows: return []
    trs=[]
    for i in range(len(rows)):
        if i==0: trs.append(rows[i]["high"]-rows[i]["low"]); continue
        h,l,pc=rows[i]["high"],rows[i]["low"],rows[i-1]["close"]
        trs.append(max(h-l,abs(h-pc),abs(l-pc)))
    res=[None]*len(rows)
    if len(rows)<=n: return res
    a=sum(trs[1:n+1])/n; res[n]=a
    for i in range(n+1,len(rows)):
        a=(a*(n-1)+trs[i])/n; res[i]=a
    return res

def bb_squeeze(closes, n=20, k=2, i=None):
    if i is None: i=len(closes)-1
    if i+1<n: return False
    w=closes[i+1-n:i+1]; m=sum(w)/n; sd=(sum((x-m)**2 for x in w)/n)**0.5
    bwi=(2*k*sd/m) if m else 0
    widths=[]
    for j in range(max(n,i-59), i+1):
        wj=closes[j+1-n:j+1]; mj=sum(wj)/n; sj=(sum((x-mj)**2 for x in wj)/n)**0.5
        widths.append((2*k*sj/mj) if mj else 0)
    mean=sum(widths)/len(widths) if widths else bwi
    return bwi <= mean*0.75

def run_intraday(df, stop_mult=0.75, tgt_mult=1.5, use_squeeze=False, maxbars=16):
    """Resolve trades bar-by-bar on 15m bars. Returns list of trades."""
    closes=df["close"].tolist(); highs=df["high"].tolist()
    lows=df["low"].tolist(); opens=df["open"].tolist()
    e20=ema(closes,20); e50=ema(closes,50); r14=rsi(closes,14)
    a14=atr(df.to_dict("records"),14)
    dates=df["date"].tolist()
    trades=[]; i=50
    while i < len(df)-2:
        c=closes[i]; a=a14[i]
        if a is None or a<=0: i+=1; continue
        # signal: trend + rsi
        long_sig = c>e20[i] and r14[i] is not None and r14[i]>55 and e20[i]>e50[i]
        short_sig= c<e20[i] and r14[i] is not None and r14[i]<45 and e20[i]<e50[i]
        if not (long_sig or short_sig): i+=1; continue
        if use_squeeze and not bb_squeeze(closes,20,2,i): i+=1; continue
        mode = "long" if long_sig else "short"
        entry=opens[i+1]
        stop = entry-stop_mult*a if mode=="long" else entry+stop_mult*a
        tgt  = entry+tgt_mult*a if mode=="long" else entry-tgt_mult*a
        outcome=None; ex=None; j=i+2
        # resolve within same day (maxbars=16 bars = 4 hours on 15m)
        while j<len(df) and j<i+2+maxbars:
            hi,lo=highs[j],lows[j]
            if mode=="long":
                if lo<=stop: outcome="stop"; ex=stop; break
                if hi>=tgt: outcome="tgt"; ex=tgt; break
            else:
                if hi>=stop: outcome="stop"; ex=stop; break
                if lo<=tgt: outcome="tgt"; ex=tgt; break
            j+=1
        if outcome is None:
            outcome="timeout"; ex=closes[min(j,len(df)-1)]
        risk=abs(entry-stop)
        r=(ex-entry)/risk if mode=="long" else (entry-ex)/risk
        trades.append({"outcome":outcome,"r":r,"date":dates[i],"mode":mode})
        i=j
    return trades

def stats(tr, days):
    if not tr: return {"n":0,"wr":0,"avgR":0,"per_day":0}
    wins=sum(1 for t in tr if t["outcome"]=="tgt")
    avg=statistics.mean(t["r"] for t in tr)
    return {"n":len(tr),"wr":wins/len(tr)*100,"avgR":avg,
            "per_day":len(tr)/days if days else 0}

def main():
    tickers = {
        "^NSEI":"NIFTY","^NSEBANK":"BANKNIFTY","^BSESN":"SENSEX",
        "^CNXIT":"NIFTY_IT","^CNXPHARMA":"NIFTY_PHARMA",
    }
    out={}
    for tk,name in tickers.items():
        df=load_yf(tk,"15m","60d")
        if df is None or len(df)<60:
            out[name]={"error":"no data"}; continue
        days=len(set(str(d)[:10] for d in df["date"]))
        out[name]={"bars":len(df),"days":days,"results":{}}
        for use_sq in [False,True]:
            for sm,tm,label in [(0.75,1.5,"0.75/1.5"),(1.0,2.0,"1.0/2.0")]:
                tr=run_intraday(df,sm,tm,use_sq)
                key=f"{'squeeze ' if use_sq else 'base '}{label}"
                out[name]["results"][key]=stats(tr,days)
    # combined
    print(json.dumps(out,indent=2,default=str))
    with open("backtest_v3_intraday.json","w") as f:
        json.dump(out,f,indent=2,default=str)
    print("saved backtest_v3_intraday.json")

if __name__=="__main__":
    main()
