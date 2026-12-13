
import time, json
from datetime import datetime, timezone
import requests, numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="MIRA AI V5",page_icon="🧠",layout="wide")
st.title("🧠 MIRA AI V5")
st.caption("Free-first Binary Trading Intelligence • Real-market data • Explainable signals")
st.warning("Research/demo only. No guaranteed profit, Quotex login, OTC feed or automatic orders.")

BIN="https://data-api.binance.vision/api/v3/klines"
TD="https://api.twelvedata.com/time_series"
COINS=["BTCUSDT","ETHUSDT","BNBUSDT","SOLUSDT","XRPUSDT","DOGEUSDT","ADAUSDT","LINKUSDT","AVAXUSDT","TRXUSDT","LTCUSDT","DOTUSDT"]
FX=["EUR/USD","GBP/USD","USD/JPY","AUD/USD","USD/CHF","USD/CAD","NZD/USD","XAU/USD","XAG/USD"]
TFS={"1 minute":"1min","5 minutes":"5min","15 minutes":"15min","30 minutes":"30min","1 hour":"1h","4 hours":"4h","1 day":"1day"}
BIV={"1min":"1m","5min":"5m","15min":"15m","30min":"30m","1h":"1h","4h":"4h","1day":"1d"}

def request(url,params):
    r=requests.get(url,params=params,timeout=18); r.raise_for_status(); j=r.json()
    if isinstance(j,dict) and ("code" in j or j.get("status")=="error"): raise ValueError(j.get("message") or j.get("msg") or str(j))
    return j

@st.cache_data(ttl=15)
def binance(sym,iv):
    rows=request(BIN,{"symbol":sym,"interval":BIV[iv],"limit":500})
    now=int(time.time()*1000); rows=[x for x in rows if int(x[6])<now]
    d=pd.DataFrame(rows,columns=["ts","open","high","low","close","volume","end","qv","n","tb","tq","x"])
    d["time"]=pd.to_datetime(d.ts,unit="ms",utc=True)
    for c in ["open","high","low","close","volume"]: d[c]=pd.to_numeric(d[c],errors="coerce")
    return d[["time","open","high","low","close","volume"]].dropna().sort_values("time").reset_index(drop=True)

@st.cache_data(ttl=60)
def twelvedata(sym,iv,key):
    if not key: raise ValueError("Forex/Gold/Silver-এর জন্য Twelve Data API key লাগবে।")
    j=request(TD,{"symbol":sym,"interval":iv,"outputsize":500,"apikey":key,"timezone":"UTC"})
    if "values" not in j: raise ValueError(j.get("message","No data"))
    d=pd.DataFrame(j["values"]); d["time"]=pd.to_datetime(d.datetime,utc=True)
    for c in ["open","high","low","close"]: d[c]=pd.to_numeric(d[c],errors="coerce")
    d["volume"]=pd.to_numeric(d["volume"],errors="coerce") if "volume" in d else np.nan
    return d[["time","open","high","low","close","volume"]].dropna(subset=["open","high","low","close"]).sort_values("time").reset_index(drop=True)

def enrich(d):
    d=d.copy()
    for n in [9,21,50,200]: d[f"ema{n}"]=d.close.ewm(span=n,adjust=False).mean()
    ch=d.close.diff(); gain=ch.clip(lower=0).ewm(alpha=1/14,adjust=False).mean(); loss=(-ch.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    d["rsi"]=100-100/(1+gain/loss.replace(0,np.nan))
    e12=d.close.ewm(span=12,adjust=False).mean(); e26=d.close.ewm(span=26,adjust=False).mean()
    d["macd"]=e12-e26; d["macds"]=d.macd.ewm(span=9,adjust=False).mean()
    prev=d.close.shift(); tr=pd.concat([d.high-d.low,(d.high-prev).abs(),(d.low-prev).abs()],axis=1).max(axis=1)
    d["atr"]=tr.ewm(alpha=1/14,adjust=False).mean()
    up=d.high.diff(); dn=-d.low.diff()
    p=up.where((up>dn)&(up>0),0).ewm(alpha=1/14,adjust=False).mean()
    m=dn.where((dn>up)&(dn>0),0).ewm(alpha=1/14,adjust=False).mean()
    pdi=100*p/d.atr.replace(0,np.nan); mdi=100*m/d.atr.replace(0,np.nan)
    dx=100*(pdi-mdi).abs()/(pdi+mdi).replace(0,np.nan)
    d["adx"]=dx.ewm(alpha=1/14,adjust=False).mean(); d["pdi"]=pdi; d["mdi"]=mdi
    d["support"]=d.low.shift().rolling(40).min(); d["resistance"]=d.high.shift().rolling(40).max()
    d["bbmid"]=d.close.rolling(20).mean(); sd=d.close.rolling(20).std()
    d["bbup"]=d.bbmid+2*sd; d["bbdn"]=d.bbmid-2*sd
    return d

def signal(d):
    if len(d)<210: return dict(side="NO TRADE",bull=0,bear=0,why=["EMA 200-এর জন্য ২১০টি candle প্রয়োজন।"],entry=None,sl=None,tp=None)
    x=d.iloc[-1]; bull=bear=0; why=[]
    if x.close>x.ema21>x.ema50>x.ema200: bull+=3; why.append("EMA trend bullish")
    elif x.close<x.ema21<x.ema50<x.ema200: bear+=3; why.append("EMA trend bearish")
    if 52<=x.rsi<=68: bull+=1; why.append("RSI bullish momentum")
    elif 32<=x.rsi<=48: bear+=1; why.append("RSI bearish momentum")
    if x.macd>x.macds: bull+=1; why.append("MACD bullish")
    elif x.macd<x.macds: bear+=1; why.append("MACD bearish")
    if pd.notna(x.adx) and x.adx>=18:
        if x.pdi>x.mdi: bull+=1; why.append("ADX +DI confirmation")
        elif x.mdi>x.pdi: bear+=1; why.append("ADX -DI confirmation")
    if x.close>x.open and (x.close-x.open)/(x.high-x.low+1e-12)>.6: bull+=1; why.append("Strong bullish candle")
    if x.close<x.open and (x.open-x.close)/(x.high-x.low+1e-12)>.6: bear+=1; why.append("Strong bearish candle")
    if pd.notna(x.support) and x.low<=x.support*1.001 and x.close>x.open: bull+=1; why.append("Support rejection")
    if pd.notna(x.resistance) and x.high>=x.resistance*.999 and x.close<x.open: bear+=1; why.append("Resistance rejection")
    blockers=[]
    if pd.isna(x.adx) or x.adx<16: blockers.append("Trend weak")
    if pd.isna(x.atr) or x.atr<=0: blockers.append("ATR unavailable")
    elif x.atr/x.close>.025: blockers.append("Volatility too high")
    if pd.notna(x.rsi) and (x.rsi>78 or x.rsi<22): blockers.append("Extreme RSI")
    side="CALL" if bull>=6 and bull-bear>=3 else "PUT" if bear>=6 and bear-bull>=3 else "NO TRADE"
    if blockers: side="NO TRADE"; why+=blockers
    en=float(x.close) if side!="NO TRADE" else None; atr=float(x.atr) if pd.notna(x.atr) else None
    sl=(en-1.4*atr if side=="CALL" else en+1.4*atr) if en and atr else None
    tp=(en+2*atr if side=="CALL" else en-2*atr) if en and atr else None
    return dict(side=side,bull=bull,bear=bear,why=why,entry=en,sl=sl,tp=tp)

with st.sidebar:
    family=st.selectbox("Market family",["Crypto","Forex / Gold / Silver"])
    symbols=COINS if family=="Crypto" else FX
    sym=st.selectbox("Market",symbols)
    watch=st.multiselect("Scanner watchlist",symbols,default=symbols[:5])
    key=st.text_input("Twelve Data API key (FX/Metals)",type="password") if family!="Crypto" else ""
    tf=st.selectbox("Timeframe",list(TFS),index=1); iv=TFS[tf]
    refresh=st.toggle("Auto refresh",True); secs=st.select_slider("Refresh interval",options=[30,60,90,120],value=60)
    if st.button("Refresh now"): st.cache_data.clear(); st.rerun()
if refresh:
    from streamlit_autorefresh import st_autorefresh
    st_autorefresh(interval=secs*1000,key="mira5")
def load(s,interval):
    return enrich(binance(s,interval) if family=="Crypto" else twelvedata(s,interval,key))
try: d=load(sym,iv); a=signal(d); last=d.iloc[-1]
except Exception as e: st.error(f"Market data error: {e}"); st.stop()
st.caption(f"{sym} • {tf} • Last completed candle {last.time} UTC • {family}")
m=st.columns(5); m[0].metric("Price",f"{last.close:.8g}"); m[1].metric("RSI",f"{last.rsi:.1f}"); m[2].metric("ADX",f"{last.adx:.1f}"); m[3].metric("ATR",f"{last.atr:.6g}"); m[4].metric("Signal",a["side"])
l,r=st.columns([1.6,1])
with l:
    v=d.tail(180); fig=go.Figure(go.Candlestick(x=v.time,open=v.open,high=v.high,low=v.low,close=v.close))
    for c in ["ema9","ema21","ema50","ema200"]: fig.add_trace(go.Scatter(x=v.time,y=v[c],name=c.upper()))
    fig.update_layout(height=560,xaxis_rangeslider_visible=False); st.plotly_chart(fig,use_container_width=True)
with r:
    st.subheader("🎯 Entry Intelligence")
    st.success("CALL candidate") if a["side"]=="CALL" else st.error("PUT candidate") if a["side"]=="PUT" else st.info("NO TRADE — wait")
    st.write(f'Bull points: {a["bull"]} • Bear points: {a["bear"]}')
    for w in a["why"]: st.write("• "+w)
    for label,k in [("Entry reference","entry"),("Stop reference","sl"),("Target reference","tp")]:
        val=a[k]; st.write(f"{label}: `{val:.8g}`" if val is not None else f"{label}: —")
    st.caption("Score is not win probability. Levels are reference only, not broker execution prices.")
    st.write(f'Support {last.support:.8g} • Resistance {last.resistance:.8g}')
    tv=("BINANCE:"+sym) if family=="Crypto" else "OANDA:"+sym.replace("/","_")
    st.link_button("TradingView chart",f"https://www.tradingview.com/chart/?symbol={tv}")

st.divider(); st.subheader("🌐 Market scanner")
st.caption("Watchlist-এর প্রতিটি market স্ক্যান হবে; provider rate limits প্রযোজ্য।")
if st.button("Scan watchlist"):
    rows=[]; errs=[]
    for s in watch:
        try:
            z=load(s,iv); q=signal(z); rows.append({"Market":s,"Signal":q["side"],"Bull":q["bull"],"Bear":q["bear"],"RSI":round(float(z.iloc[-1].rsi),1)})
        except Exception as e: errs.append(f"{s}: {e}")
    st.session_state["scan"]=rows; st.session_state["scanerr"]=errs
if st.session_state.get("scan"): st.dataframe(pd.DataFrame(st.session_state["scan"]),use_container_width=True,hide_index=True)
for e in st.session_state.get("scanerr",[]): st.warning(e)

st.divider(); st.subheader("🧭 Multi-timeframe confirmation")
if st.button("Check 5m / 15m / 1h"):
    rows=[]; errs=[]
    for label,ziv in [("5m","5min"),("15m","15min"),("1h","1h")]:
        try: q=signal(load(sym,ziv)); rows.append({"Timeframe":label,"Signal":q["side"]})
        except Exception as e: errs.append(str(e))
    st.session_state["mtf"]=rows; st.session_state["mtferr"]=errs
if st.session_state.get("mtf"): st.dataframe(pd.DataFrame(st.session_state["mtf"]),use_container_width=True,hide_index=True)
for e in st.session_state.get("mtferr",[]): st.warning(e)

st.divider(); st.subheader("🔊 বাংলা Voice Assistant")
if a["side"]=="NO TRADE": speech=f"{sym} মার্কেটে এখন NO TRADE। পর্যাপ্ত confirmation নেই। অপেক্ষা করাই ভালো।"
else: speech=f"{sym} মার্কেটে সম্ভাব্য {a['side']} setup। Entry reference {a['entry']:.8g}, Stop reference {a['sl']:.8g}। এটি নিশ্চিত লাভ নয়।"
st.write(speech)
if st.button("🔈 Signal শুনুন"):
    import streamlit.components.v1 as components
    components.html(f"<script>let u=new SpeechSynthesisUtterance({json.dumps(speech,ensure_ascii=False)});u.lang='bn-BD';u.rate=.9;speechSynthesis.cancel();speechSynthesis.speak(u);</script>",height=35)

st.divider(); st.subheader("🧪 Paper trading journal")
if "journal" not in st.session_state: st.session_state.journal=[]
with st.form("paper"):
    side=st.selectbox("Direction",["CALL","PUT"]); stake=st.number_input("Virtual stake ($)",min_value=1.,value=5.); payout=st.number_input("Assumed payout %",min_value=1,max_value=100,value=80); result=st.selectbox("Manual result",["WIN","LOSS","DRAW"]); ok=st.form_submit_button("Save demo result")
    if ok:
        pnl=stake*payout/100 if result=="WIN" else -stake if result=="LOSS" else 0
        st.session_state.journal.append({"UTC":datetime.now(timezone.utc).isoformat(),"Market":sym,"Side":side,"Result":result,"Demo P/L":pnl})
if st.session_state.journal:
    j=pd.DataFrame(st.session_state.journal); st.metric("Demo P/L",f'${j["Demo P/L"].sum():.2f}'); st.dataframe(j,use_container_width=True,hide_index=True); st.download_button("Download CSV",j.to_csv(index=False).encode(),"mira_v5_journal.csv")

st.divider()
st.markdown("""
**বাস্তব সীমাবদ্ধতা**
- Binance public REST polling; tick-by-tick WebSocket নয়।
- Forex/Gold/Silver-এ Twelve Data key ও supported plan লাগতে পারে; free tier rate-limited।
- OTC নেই। Quotex-এর নিজস্ব quote, payout, spread ও expiry settlement আলাদা।
- বর্তমান signal engine explainable rule-based; trained ML model নয়।
- 1m/2m expiry-এর জন্য আলাদা historical backtest ছাড়া real-money ব্যবহার কোরো না।
- কোনো broker password, OTP, cookie বা recovery code দেবে না।
""")
st.caption("MIRA AI V5 • Free-first • Demo-first • No automated execution")
