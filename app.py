# ===== BASH + PYTHON একসাথে - শুধু app.py তে Paste করো আর Run চাপো =====
import os, sys, subprocess

# --- BASH PART (Python দিয়ে চালানো) ---
# Replit-এ Run চাপলে এটা নিজে নিজে Package Install + Streamlit চালু করবে
def _bash(cmd):
    print(f"$ {cmd}")
    subprocess.run(cmd, shell=True)

if os.environ.get("STREAMLIT_RUN") != "1":
    # 1. Package Install (Bash)
    _bash(f"{sys.executable} -m pip install -q streamlit pandas plotly ccxt")
    # 2. Streamlit দিয়ে নিজেকে আবার চালাও
    os.environ["STREAMLIT_RUN"] = "1"
    _bash(f"{sys.executable} -m streamlit run app.py --server.port 5000 --server.address 0.0.0.0")
    sys.exit(0)

# ===== এর নিচ থেকে আসল APP CODE =====
import time
import sqlite3
from datetime import datetime, timezone
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ccxt

st.set_page_config(page_title="KuCoin Scanner", page_icon="📈", layout="wide")
st.title("KuCoin Spot · Live Scanner")
st.caption("Bash + Code একসাথে - শুধু Run চাপলেই চলবে")

@st.cache_resource
def get_exchange():
    return ccxt.kucoin({"enableRateLimit": True})

ex = get_exchange()
DB = "paper.db"

def db():
    con = sqlite3.connect(DB, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    con = db()
    con.execute("CREATE TABLE IF NOT EXISTS trades(symbol TEXT, entry REAL, sl REAL, tp REAL, status TEXT, time TEXT)")
    con.commit()
    con.close()
init_db()

@st.cache_data(ttl=30, show_spinner=False)
def get_candles(symbol, tf, limit=150):
    try:
        rows = ex.fetch_ohlcv(symbol, timeframe=tf, limit=limit)
        df = pd.DataFrame(rows, columns=["timestamp","open","high","low","close","volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        return df
    except Exception:
        return pd.DataFrame()

def get_top_symbols(n=20):
    try:
        tickers = ex.fetch_tickers()
        rows = []
        for sym, t in tickers.items():
            if sym.endswith("/USDT") and t.get("quoteVolume"):
                rows.append((sym, t["quoteVolume"]))
        rows.sort(key=lambda x: x[1], reverse=True)
        return [r[0] for r in rows[:n]]
    except Exception:
        return ["BTC/USDT","ETH/USDT","SOL/USDT","XRP/USDT","DOGE/USDT"]

def check_signal(df):
    if df is None or len(df) < 60:
        return None
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    prev = d["close"].shift(1)
    tr = pd.concat([d["high"]-d["low"], (d["high"]-prev).abs(), (d["low"]-prev).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d["vol_sma"] = d["volume"].rolling(20).mean()
    row = d.iloc[-2]
    if pd.isna(row["atr"]) or pd.isna(row["vol_sma"]):
        return None
    lookback = d.iloc[-52:-2]
    mid = (lookback["high"].max() + lookback["low"].min()) / 2
    in_discount = row["close"] <= mid
    prior_high = d["high"].iloc[-22:-2].max()
    breakout = row["close"] > prior_high
    vol_ok = row["volume"] > row["vol_sma"]
    ema_ok = row["close"] > row["ema20"]
    body = abs(row["close"]-row["open"])
    lower_wick = min(row["open"], row["close"]) - row["low"]
    hammer = lower_wick >= 2*max(body, 1e-9) and row["close"] > row["open"]
    score = sum([breakout, in_discount, vol_ok, ema_ok, hammer])
    if score < 3:
        return None
    entry = float(row["close"])
    atr = float(row["atr"])
    return {"entry": entry, "sl": entry - 1.5*atr, "tp": entry + 3*atr, "score": int(score*20), "reason": f"Breakout:{breakout} Discount:{in_discount} Vol:{vol_ok} EMA:{ema_ok} Hammer:{hammer}"}

with st.sidebar:
    st.header("Settings")
    tf = st.selectbox("Timeframe", ["5m","15m","1h"], index=1)
    coin_count = st.select_slider("Top Coins", options=[5,10,20], value=10)
    min_score = st.slider("Min Score", 50, 95, 60)
    scan_now = st.button("🔎 Scan Now", type="primary", use_container_width=True)

if "signals" not in st.session_state:
    st.session_state.signals = []
if "last_scan" not in st.session_state:
    st.session_state.last_scan = "Never"

if scan_now:
    symbols = get_top_symbols(coin_count)
    found = []
    bar = st.progress(0)
    status = st.empty()
    for i, sym in enumerate(symbols):
        status.text(f"Scanning {sym}... {i+1}/{len(symbols)}")
        df = get_candles(sym, tf, 150)
        sig = check_signal(df)
        if sig and sig["score"] >= min_score:
            sig["symbol"] = sym
            sig["tf"] = tf
            found.append(sig)
        bar.progress((i+1)/len(symbols))
    status.empty()
    bar.empty()
    st.session_state.signals = found
    st.session_state.last_scan = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    st.success(f"Scan Done! {len(found)} Signal পাওয়া গেছে")

st.caption(f"Last Scan: {st.session_state.last_scan}")
st.subheader("Live BUY Signals")
sigs = st.session_state.signals
if not sigs:
    st.info("এখনো কোনো Signal নেই। বাম পাশ থেকে Scan Now চাপো।")
else:
    for sig in sorted(sigs, key=lambda x: x["score"], reverse=True):
        with st.expander(f"{sig['symbol']} · Score {sig['score']}/100", expanded=True):
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("Entry", f"{sig['entry']:.6g}")
            c2.metric("SL", f"{sig['sl']:.6g}")
            c3.metric("TP", f"{sig['tp']:.6g}")
            c4.metric("Score", sig["score"])
            st.write(sig["reason"])
            df = get_candles(sig["symbol"], tf, 100)
            if not df.empty:
                fig = go.Figure([go.Candlestick(x=df["timestamp"], open=df["open"], high=df["high"], low=df["low"], close=df["close"])])
                for y, lbl in [(sig["entry"],"Entry"), (sig["sl"],"SL"), (sig["tp"],"TP")]:
                    fig.add_hline(y=y, line_dash="dash", annotation_text=lbl)
                fig.update_layout(height=350, xaxis_rangeslider_visible=False)
                st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Paper Trades (DB)")
con = db()
rows = con.execute("SELECT * FROM trades ORDER BY rowid DESC LIMIT 20").fetchall()
con.close()
if rows:
    st.dataframe(pd.DataFrame([dict(r) for r in rows]), use_container_width=True)
else:
    st.caption("এখনো কোনো Paper Trade নেই।")
