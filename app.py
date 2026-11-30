# ===== ULTIMATE FIXED app.py - Paste + Run - No websocket Error =====
import os, sys, subprocess
def _bash(c):
    print(f"$ {c}")
    subprocess.run(c, shell=True)

if os.environ.get("STREAMLIT_RUN") != "1":
    _bash(f"{sys.executable} -m pip install -q streamlit pandas plotly ccxt numpy websocket-client")
    os.environ["STREAMLIT_RUN"] = "1"
    _bash(f"{sys.executable} -m streamlit run app.py --server.port 5000 --server.address 0.0.0.0")
    sys.exit(0)

# ================= APP =================
import time, json, threading
import numpy as np, pandas as pd
import plotly.graph_objects as go
import streamlit as st, ccxt

# --- FIX: websocket Optional - না থাকলেও Error আসবে না ---
try:
    import websocket
    HAS_WS = True
except Exception:
    HAS_WS = False
    websocket = None

st.set_page_config(page_title="ULTIMATE SMC Scanner", page_icon="📈", layout="wide")
st.title("📈 KuCoin Spot · PA + SMC · MTF · Backtest · Auto Scan · SL/TP · WebSocket Live")
st.caption("Premium/Discount · Mitigation · BOS/CHoCH · OB · FVG · Liquidity Sweep · Volume Filter · Candle Pattern · WebSocket Streaming")

@st.cache_resource
def get_ex():
    return ccxt.kucoin({"enableRateLimit": True, "options": {"defaultType": "spot"}})
ex = get_ex()

MIN_SCORE = 70
MIN_VOL = 1.30
FEE = 0.10
SLIPPAGE = 0.05
ENTRY_TFS = ["5m","15m","1h","4h","1d"]

for k, v in [("signals",[]),("rejected",[]),("backtest_res",None),("live_prices",{}),("live_log",[]),("worker_on",False),("last_scan","Never"),("positions",[])]:
    if k not in st.session_state: st.session_state[k]=v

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
def top100():
    try:
        tks = ex.fetch_tickers(); rows=[]
        for s,t in tks.items():
            if s.endswith("/USDT") and t.get("quoteVolume"):
                if any(x in s for x in ["UP/USDT","DOWN/USDT","BULL","BEAR","USDC","TUSD","DAI","FDUSD"]): continue
                rows.append((s, float(t["quoteVolume"])))
        rows.sort(key=lambda x: x[1], reverse=True)
        return [r[0] for r in rows[:100]]
    except Exception:
        return ["BTC/USDT","ETH/USDT","SOL/USDT","XRP/USDT","DOGE/USDT","ADA/USDT","AVAX/USDT","LINK/USDT","DOT/USDT","NEAR/USDT"]

def add_ind(df):
    d=df.copy()
    d["ema20"]=d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"]=d["close"].ewm(span=50, adjust=False).mean()
    d["ema200"]=d["close"].ewm(span=200, adjust=False).mean()
    delta=d["close"].diff(); gain=delta.where(delta>0,0).rolling(14).mean(); loss=(-delta.where(delta<0,0)).rolling(14).mean()
    rs=gain/loss.replace(0,np.nan); d["rsi"]=100-(100/(1+rs))
    prev=d["close"].shift(1)
    tr=pd.concat([d["high"]-d["low"], (d["high"]-prev).abs(), (d["low"]-prev).abs()], axis=1).max(axis=1)
    d["atr"]=tr.rolling(14).mean(); d["vol_sma"]=d["volume"].rolling(20).mean(); d["vol_sma50"]=d["volume"].rolling(50).mean()
    return d

def htf_bias(df):
    if df is None or len(df)<60: return "UNKNOWN",0
    d=add_ind(df); r=d.iloc[-2]
    if pd.isna(r["ema50"]) or pd.isna(r["ema200"]): return "UNKNOWN",0
    if r["close"]>r["ema20"]>r["ema50"] and r["close"]>r["ema200"]: return "BULLISH",15
    if r["close"]<r["ema20"]<r["ema50"] and r["close"]<r["ema200"]: return "BEARISH",-15
    if r["close"]>r["ema50"]: return "MILD BULL",5
    return "MILD BEAR",-5

def detect_pa_smc(df):
    d=add_ind(df)
    if len(d)<100: return None
    row=d.iloc[-2]; prev=d.iloc[-3]
    if pd.isna(row["atr"]) or pd.isna(row["vol_sma"]) or pd.isna(row["rsi"]): return None
    look=d.iloc[-52:-2]
    dh, dl=float(look["high"].max()), float(look["low"].min()); eq=(dh+dl)/2
    in_discount=float(row["close"])<=eq
    pd_zone="Discount ✅" if in_discount else "Premium ❌"
    fib_pos=(float(row["close"])-dl)/max(dh-dl,1e-12)
    prior_high=float(d["high"].iloc[-22:-2].max())
    bos=float(row["close"])>prior_high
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
    morning_star=False
    if len(d)>=4:
        c1,c2,c3=d.iloc[-4],d.iloc[-3],d.iloc[-2]
        morning_star=float(c1["close"])<float(c1["open"])
