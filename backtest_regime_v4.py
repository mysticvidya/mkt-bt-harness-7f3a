#!/usr/bin/env python3
"""
backtest_regime_v4.py — MULTIPLE SETUPS BY MARKET REGIME (Director rule).
Different market conditions need different setups:
  TREND     (ADX>=25, price above/below EMA50): momentum continuation
  RANGE     (ADX<20, price between BB):        mean-reversion (fade extremes)
  BREAKOUT  (squeeze + price at zone edge):    squeeze breakout
  VOLATILE  (ATR expanding, wide BB):          breakout / momentum
Each regime has its OWN entry logic + 1:2 R:R. The regime detector routes
the signal to the right setup.

Data: yfinance 15m (60d) multi-instrument, same as v3.
"""
import json, statistics, os

def load_yf(ticker, interval="15m", period="60d"):
    import yfinance as yf
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
    if df is None or len(df)==0: return None
    df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open","High","Low","Close"]).reset_index()
    return df.rename(columns={"Datetime":"date","Open":"open","High":"high","Low":"low","Close":"close","Volume":"volume"})

def ema(vals,n):
    k=2/(n+1); e=vals[0]; out=[e]
    for v in vals[1:]: e=v*k+e*(1-k); out.append(e)
    return out

def rsi(vals,n=14):
    chg=[0.0]+[vals[i]-vals[i-1] for i in range(1,len(vals))]
    res=[None]*len(vals)
    if len(vals)<=n: return res
    g=[max(0.0,x) for x in chg]; l=[max(0.0,-x) for x in chg]
    ag=sum(g[1:n+1])/n; al=sum(l[1:n+1])/n
    rs=ag/al if al else 999; res[n]=100-100/(1+rs)
    for i in range(n+1,len(vals)):
        ag=(ag*(n-1)+g[i])/n; al=(al*(n-1)+l[i])/n
        rs=ag/al if al else 999; res[i]=100-100/(1+rs)
    return res

def atr(rows,n=14):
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

def adx_simple(rows, i, n=14):
    """Quick ADX from DMI over last 2n bars."""
    if i<2*n: return None
    trs=[]; pdm=[]; ndm=[]
    for k in range(i-2*n+1, i+1):
        h,l,pc=rows[k]["high"],rows[k]["low"],rows[k-1]["close"]
        trs.append(max(h-l,abs(h-pc),abs(l-pc)))
        up=rows[k]["high"]-rows[k-1]["high"]; dn=rows[k-1]["low"]-rows[k]["low"]
        pdm.append(up if up>dn and up>0 else 0); ndm.append(dn if dn>up and dn>0 else 0)
    tr14=sum(trs[:n]); p14=sum(pdm[:n]); n14=sum(ndm[:n])
    for k in range(n,len(trs)):
        tr14=tr14-tr14/n+trs[k]; p14=p14-p14/n+pdm[k]; n14=n14-n14/n+ndm[k]
    if tr14==0: return None
    pdi=100*p14/tr14; ndi=100*n14/tr14
    return 100*abs(pdi-ndi)/(pdi+ndi) if (pdi+ndi) else 0

def bb(closes,n=20,k=2,i=None):
    if i is None: i=len(closes)-1
    if i+1<n: return None,None,None,None
    w=closes[i+1-n:i+1]; m=sum(w)/n; sd=(sum((x-m)**2 for x in w)/n)**0.5
    up=m+k*sd; lo=m-k*sd; wd=(2*k*sd/m) if m else 0
    return m,up,lo,wd

def regime_at(rows, closes, i, a14):
    """Classify the regime at bar i: TREND|RANGE|BREAKOUT|VOLATILE|NONE."""
    if i<50 or a14[i] is None: return "NONE"
    adx=adx_simple(rows,i)
    m,up,lo,wd=bb(closes,20,2,i)
    if m is None: return "NONE"
    # BB width mean 60
    widths=[]
    for j in range(max(20,i-59),i+1):
        _,_,_,w=bb(closes,20,2,j)
        if w: widths.append(w)
    wm=sum(widths)/len(widths) if widths else wd
    c=closes[i]; e20=ema(closes[:i+1],20)[-1]; e50=ema(closes[:i+1],50)[-1]
    if adx is None: return "NONE"
    if adx>=25 and ((c>e20>e50) or (c<e20<e50)): return "TREND"
    if wd<=wm*0.75: return "BREAKOUT"
    if adx<20 and (c<=up and c>=lo): return "RANGE"
    if wd>wm*1.25: return "VOLATILE"
    return "NONE"

def setup_trade(regime, rows, closes, i, a14):
    """Return (mode, entry_logic_ok) for a given regime at bar i."""
    c=closes[i]; a=a14[i]
    if a is None or a<=0: return None,False
    e20=ema(closes[:i+1],20)[-1]; e50=ema(closes[:i+1],50)[-1]
    r14=rsi(closes[:i+1],14)[-1]
    m,up,lo,wd=bb(closes,20,2,i)
    if regime=="TREND":
        if c>e20 and e20>e50 and r14 and r14>55: return "long",True
        if c<e20 and e20<e50 and r14 and r14<45: return "short",True
    elif regime=="RANGE":
        # mean-reversion: fade extremes
        if c<=lo and r14 and r14<35: return "long",True
        if c>=up and r14 and r14>65: return "short",True
    elif regime=="BREAKOUT":
        # squeeze breakout: price at/near BB edge with momentum
        if c>up and r14 and r14>55: return "long",True
        if c<lo and r14 and r14<45: return "short",True
    elif regime=="VOLATILE":
        # expansion breakout
        if c>up and r14 and r14>60: return "long",True
        if c<lo and r14 and r14<40: return "short",True
    return None,False

def run_regime(df, stop_mult=0.75, tgt_mult=1.5, maxbars=16):
    closes=df["close"].tolist(); highs=df["high"].tolist()
    lows=df["low"].tolist(); opens=df["open"].tolist()
    rows=df.to_dict("records")
    a14=atr(rows,14)
    trades=[]; i=50
    while i<len(df)-2:
        reg=regime_at(rows,closes,i,a14)
        mode,ok=setup_trade(reg,rows,closes,i,a14)
        if not ok: i+=1; continue
        entry=opens[i+1]; a=a14[i]
        stop=entry-stop_mult*a if mode=="long" else entry+stop_mult*a
        tgt=entry+tgt_mult*a if mode=="long" else entry-tgt_mult*a
        outcome=None; ex=None; j=i+2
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
        trades.append({"outcome":outcome,"r":r,"regime":reg,"mode":mode})
        i=j
    return trades

def stats(tr,days):
    if not tr: return {"n":0,"wr":0,"avgR":0,"per_day":0}
    wins=sum(1 for t in tr if t["outcome"]=="tgt")
    return {"n":len(tr),"wr":wins/len(tr)*100,"avgR":statistics.mean(t["r"] for t in tr),
            "per_day":len(tr)/days if days else 0}

def main():
    tickers={"^NSEI":"NIFTY","^NSEBANK":"BANKNIFTY","^BSESN":"SENSEX"}
    out={}
    all_trades=[]
    for tk,name in tickers.items():
        df=load_yf(tk,"15m","60d")
        if df is None or len(df)<60: out[name]={"error":"no data"}; continue
        days=len(set(str(d)[:10] for d in df["date"]))
        tr=run_regime(df)
        out[name]={"bars":len(df),"days":days,"result":stats(tr,days),
                   "by_regime":{}}
        for reg in set(t["regime"] for t in tr):
            sub=[t for t in tr if t["regime"]==reg]
            out[name]["by_regime"][reg]=stats(sub,days)
        all_trades.extend(tr)
    # combined across instruments
    days_comb=max(out[n].get("days",0) for n in out if "days" in out[n]) if out else 1
    out["COMBINED"]={"n":len(all_trades),
                     "wr":(sum(1 for t in all_trades if t["outcome"]=="tgt")/len(all_trades)*100) if all_trades else 0,
                     "avgR":statistics.mean(t["r"] for t in all_trades) if all_trades else 0,
                     "per_day":len(all_trades)/days_comb if days_comb else 0}
    print(json.dumps(out,indent=2,default=str))
    json.dump(out,open("backtest_v4_regime.json","w"),indent=2,default=str)
    print("saved backtest_v4_regime.json")

if __name__=="__main__":
    main()
