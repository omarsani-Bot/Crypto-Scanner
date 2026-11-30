# ===== Crypto Scanner - Clean Pro Version =====
import os, sys, subprocess
def _bash(c):
    print(f"$ {c}"); subprocess.run(c, shell=True)
if os.environ.get("STREAMLIT_RUN") != "1":
    _bash(f"{sys.executable} -m pip install -q streamlit pandas plotly ccxt numpy")
    os.environ["STREAMLIT_RUN"] = "1"
    _bash(f"{sys.executable} -m streamlit run app.py --server.port 5000 --server.address 0.0.0.0")
    sys.exit(0)

import time
from datetime import datetime, timezone
import numpy as np, pandas as pd
import plotly.graph_objects as go
import streamlit as st, ccxt

st.set_page_config(page_title="ক্রিপ্টো স্ক্যানার", page_icon="📈", layout="wide")
st.title("📈 ক্রিপ্টো স্ক্যানার")
st.caption("SMC + Price Action · Premium/Discount · Mitigation · MTF")

@st.cache_resource
def get_ex():
    return ccxt.kucoin({"enableRateLimit": True, "options": {"defaultType": "spot"}})
ex = get_ex()

if "signals" not in st.session_state: st.session_state.signals=[]
if "last_scan" not in st.session_state: st.session_state.last_scan="এখনো Scan হয়নি"

# --- Grade System - Real Trader Style ---
def grade_from_score(score_100):
    s = score_100 / 10  # 0-10
    if s >= 9: return "A+", "Strong", "🟢"
    if s >= 8: return "A", "Very Good", "🟢"
    if s >= 6: return "B", "Good", "🟡"
    if s >= 4: return "C", "Weak", "🟠"
    return "D", "Avoid", "🔴"

@st.cache_data(ttl=25, show_spinner=False)
def fetch_df(sym, tf, limit=300):
    try:
        rows = ex.fetch_ohlcv(sym, timeframe=tf, limit=limit)
        if not rows: return None
        df = pd.DataFrame(rows, columns=["ts","open","high","low","close","volume"])
        df["ts"]=pd.to_datetime(df["ts"], unit="ms", utc=True)
        return df
    except Exception: return None

@st.cache_data(ttl=60, show_spinner=False)
def top_coins(n=100):
    try:
        tks = ex.fetch_tickers(); rows=[]
        for s,t in tks.items():
            if s.endswith("/USDT") and t.get("quoteVolume"):
                if any(x in s for x in ["UP/USDT","DOWN/USDT","BULL","BEAR","USDC","TUSD","DAI","FDUSD"]): continue
                rows.append((s, float(t["quoteVolume"])))
        rows.sort(key=lambda x: x[1], reverse=True)
        return [r[0] for r in rows[:n]]
    except Exception:
        return ["BTC/USDT","ETH/USDT","SOL/USDT","XRP/USDT","DOGE/USDT","ADA/USDT","AVAX/USDT","LINK/USDT","DOT/USDT","NEAR/USDT","LTC/USDT","ATOM/USDT","APT/USDT","ARB/USDT","OP/USDT","INJ/USDT","SUI/USDT","TAO/USDT","PEPE/USDT","SHIB/USDT"]

def add_ind(df):
    d=df.copy()
    d["ema20"]=d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"]=d["close"].ewm(span=50, adjust=False).mean()
    d["ema200"]=d["close"].ewm(span=200, adjust=False).mean()
    delta=d["close"].diff(); gain=delta.where(delta>0,0).rolling(14).mean(); loss=(-delta.where(delta<0,0)).rolling(14).mean()
    rs=gain/loss.replace(0,np.nan); d["rsi"]=100-(100/(1+rs))
    prev=d["close"].shift(1)
    tr=pd.concat([d["high"]-d["low"], (d["high"]-prev).abs(), (d["low"]-prev).abs()], axis=1).max(axis=1)
    d["atr"]=tr.rolling(14).mean(); d["vol_sma"]=d["volume"].rolling(20).mean()
    return d

def htf_bias(df):
    if df is None or len(df)<60: return "UNKNOWN",0
    d=add_ind(df); r=d.iloc[-2]
    if pd.isna(r["ema50"]) or pd.isna(r["ema200"]): return "UNKNOWN",0
    if r["close"]>r["ema20"]>r["ema50"] and r["close"]>r["ema200"]: return "BULLISH",15
    if r["close"]<r["ema20"]<r["ema50"] and r["close"]<r["ema200"]: return "BEARISH",-15
    if r["close"]>r["ema50"]: return "MILD BULL",5
    return "MILD BEAR",-5

def analyze(sym, entry_tf):
    try:
        dfs={tf: fetch_df(sym, tf, 300) for tf in ["5m","15m","1h","4h","1d"]}
        df_e=dfs.get(entry_tf)
        if df_e is None or len(df_e)<100:
            return {"symbol":sym,"score100":0,"score10":0.0,"grade":"D","label":"Avoid","emoji":"🔴","entry":0,"sl":0,"tp1":0,"tp2":0,"rsi":0,"vol":0,"pattern":"No Data","structure":"-","pd":"-","htf":"-","reasons":["Data নেই"],"df":df_e}
        d=add_ind(df_e); row=d.iloc[-2]; prev=d.iloc[-3]
        look=d.iloc[-52:-2]
        dh, dl=float(look["high"].max()), float(look["low"].min()); eq=(dh+dl)/2
        in_discount=float(row["close"])<=eq
        pd_zone="Discount" if in_discount else "Premium"
        fib=(float(row["close"])-dl)/max(dh-dl,1e-12)
        bos=float(row["close"])>float(d["high"].iloc[-22:-2].max())
        choch=float(row["low"])>float(d["low"].iloc[-32:-12].min()) and bos
        swept=float(row["low"])<float(look["low"].min()) and float(row["close"])>float(look["low"].min())
        recent=d.iloc[-12:-2]
        disp=recent[(recent["close"]>recent["open"]) & ((recent["close"]-recent["open"])>recent["atr"]*0.4)]
        ob, fvg, mitigation=None, None, False
        if not disp.empty:
            z=disp.iloc[-1]; ob=(float(z["open"]), float(z["close"]))
            mitigation=float(row["low"])<=float(z["close"]) and float(row["close"])>float(z["open"])
            if len(d)>=5:
                c1,c3=d.iloc[-5],d.iloc[-3]
                if float(c3["low"])>float(c1["high"]): fvg=(float(c1["high"]), float(c3["low"]))
        body=abs(float(row["close"])-float(row["open"])); rng=max(float(row["high"])-float(row["low"]),1e-12)
        lw=min(float(row["open"]),float(row["close"]))-float(row["low"]); uw=float(row["high"])-max(float(row["open"]),float(row["close"]))
        engulf=float(prev["close"])<float(prev["open"]) and float(row["close"])>float(row["open"]) and float(row["open"])<=float(prev["close"]) and float(row["close"])>=float(prev["open"])
        hammer=lw>=2*max(body,1e-12) and uw<=rng*0.25 and float(row["close"])>float(row["open"])
        pattern="Engulfing" if engulf else "Hammer" if hammer else "Pin Bar" if lw>=rng*0.6 else "None"
        vol=float(row["volume"]/row["vol_sma"]) if not pd.isna(row["vol_sma"]) and row["vol_sma"]>0 else 0
        b1d,s1d=htf_bias(dfs["1d"]); b4h,s4h=htf_bias(dfs["4h"]); b1h,s1h=htf_bias(dfs["1h"])
        htf=s1d+s4h+s1h
        checks={"BOS":bos,"CHoCH":choch,"Discount":in_discount,"Sweep":swept,"Mitigation":mitigation,"FVG":fvg is not None,"Volume":vol>=1.0,"Pattern":pattern!="None","EMA Trend":float(row["close"])>float(row["ema20"]),"RSI":35<=float(row["rsi"])<=68,"EMA200":float(row["close"])>float(row["ema200"]),"HTF":htf>=20}
        weights={"BOS":15,"CHoCH":10,"Discount":10,"Sweep":8,"Mitigation":12,"FVG":7,"Volume":10,"Pattern":5,"EMA Trend":5,"RSI":5,"EMA200":5,"HTF":8}
        score100=min(100,int(sum(weights[k] for k,v in checks.items() if v)+max(0,htf//2)))
        score10=round(score100/10,1)
        g, lab, em = grade_from_score(score100)
        entry=float(row["close"]); atr=float(row["atr"]) if not pd.isna(row["atr"]) else entry*0.01
        sl=entry-1.5*atr; tp1=entry+2*atr; tp2=entry+3*atr
        return {"symbol":sym,"score100":score100,"score10":score10,"grade":g,"label":lab,"emoji":em,"entry":entry,"sl":sl,"tp1":tp1,"tp2":tp2,"rsi":float(row["rsi"]) if not pd.isna(row["rsi"]) else 0,"vol":round(vol,2),"pattern":pattern,"structure":"BOS" if bos else "CHoCH" if choch else "No Break","pd":pd_zone,"fib":round(fib,2),"sweep":swept,"mitigation":mitigation,"ob":ob,"fvg":fvg,"eq":eq,"dh":dh,"dl":dl,"htf":f"1D:{b1d} / 4h:{b4h} / 1h:{b1h}","reasons":[k for k,v in checks.items() if v],"df":df_e}
    except Exception as e:
        return {"symbol":sym,"score100":0,"score10":0.0,"grade":"D","label":"Avoid","emoji":"🔴","entry":0,"sl":0,"tp1":0,"tp2":0,"rsi":0,"vol":0,"pattern":"Error","structure":"-","pd":"-","htf":"-","reasons":[str(e)[:50]],"df":None}

# ---------- UI - শুধু যা দরকার ----------
c1, c2 = st.columns([1,1])
with c1:
    entry_tf = st.selectbox("Timeframe", ["5m","15m","1h","4h","1d"], index=1)
with c2:
    coin_count = st.select_slider("কয়টি Coin?", options=[10,20,50,100], value=20)

if st.button("🔎 SCAN", type="primary", use_container_width=True):
    syms = top_coins(100)[:int(coin_count)]
    found=[]
    from concurrent.futures import ThreadPoolExecutor, as_completed
    bar=st.progress(0); status=st.empty()
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs={pool.submit(analyze, s, entry_tf): s for s in syms}
        done=0
        for fut in as_completed(futs):
            sym=futs[fut]; done+=1; bar.progress(done/len(syms)); status.text(f"Scanning {done}/{len(syms)} - {sym}")
            try: found.append(fut.result())
            except Exception: pass
    status.empty(); bar.empty()
    found=sorted(found, key=lambda x: x["score100"], reverse=True)
    st.session_state.signals=found
    st.session_state.last_scan=datetime.now(timezone.utc).strftime("%H:%M:%S UTC")

st.caption(f"Last Scan: {st.session_state.last_scan} · TF: {entry_tf}")

# ---------- 20 Coin Scan List - Ranking ----------
sigs = st.session_state.signals
if not sigs:
    st.info("SCAN চাপো। ২০ কয়েনের র‍্যাংকিং লিস্ট আসবে।")
else:
    # Rank Table - Real Trader Style
    st.subheader(f"🏆 Top {len(sigs)} - Ranking")
    table = pd.DataFrame([{
        "Rank": f"#{i+1}",
        "Coin": s["symbol"].replace("/USDT",""),
        "Score": f"{s['score10']}/10",
        "Grade": s["grade"],
        "Rating": s["label"],
        "Structure": s["structure"],
        "P/D": s["pd"],
        "RSI": f"{s['rsi']:.0f}",
        "Vol": f"{s['vol']}x",
        "Entry": f"{s['entry']:.6g}",
        "SL": f"{s['sl']:.6g}",
        "TP": f"{s['tp2']:.6g}",
    } for i,s in enumerate(sigs)])
    st.dataframe(table, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("📋 Detail - Coin-এ ক্লিক করো")
    for i, s in enumerate(sigs):
        with st.expander(f"#{i+1} {s['symbol'].replace('/USDT','')}  ·  {s['score10']}/10  ·  {s['grade']} {s['label']}  {s['emoji']}", expanded=(i==0)):
            m1,m2,m3,m4 = st.columns(4)
            m1.metric("Entry", f"{s['entry']:.6g}")
            m2.metric("SL", f"{s['sl']:.6g}")
            m3.metric("TP1", f"{s['tp1']:.6g}")
            m4.metric("TP2", f"{s['tp2']:.6g}")
            st.write(f"**HTF:** {s['htf']} · **Pattern:** {s['pattern']} · **Sweep:** {'✅' if s['sweep'] else '❌'} · **Mitigation:** {'✅' if s['mitigation'] else '❌'} · **Fib:** {s['fib']}")
            st.write(f"**Confirmations:** {', '.join(s['reasons']) if s['reasons'] else 'নেই'}")
            df=s.get("df")
            if df is not None and not df.empty and s["entry"]>0:
                fig=go.Figure([go.Candlestick(x=df["ts"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name=s["symbol"])])
                for y,lbl in [(s["entry"],"Entry"),(s["sl"],"SL"),(s["tp1"],"TP1"),(s["tp2"],"TP2")]:
                    fig.add_hline(y=y, line_dash="dash", annotation_text=lbl)
                if s.get("ob"): fig.add_hrect(y0=s["ob"][0], y1=s["ob"][1], opacity=0.18, annotation_text="OB", line_width=0)
                if s.get("fvg"): fig.add_hrect(y0=s["fvg"][0], y1=s["fvg"][1], opacity=0.18, annotation_text="FVG", line_width=0)
                fig.add_hline(y=s["eq"], line_dash="dot", annotation_text="EQ 50%")
                fig.update_layout(height=320, xaxis_rangeslider_visible=False, margin=dict(l=0,r=0,t=10,b=0))
                st.plotly_chart(fig, use_container_width=True)
            if s["score10"] < 6:
                st.warning("⚠️ B-এর নিচে - এখন Trade নিও না, Watchlist-এ রাখো।")
