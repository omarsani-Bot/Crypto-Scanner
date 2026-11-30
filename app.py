# ===== FINAL app.py - Paste + Run =====
import os, sys, subprocess
def _bash(cmd):
    print(f"$ {cmd}")
    subprocess.run(cmd, shell=True)

if os.environ.get("STREAMLIT_RUN") != "1":
    _bash(f"{sys.executable} -m pip install -q streamlit pandas plotly ccxt")
    os.environ["STREAMLIT_RUN"] = "1"
    _bash(f"{sys.executable} -m streamlit run app.py --server.port 5000 --server.address 0.0.0.0")
    sys.exit(0)

# ================= APP START =================
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ccxt
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

st.set_page_config(page_title="PA + SMC Live Scanner", page_icon="📈", layout="wide")

# ---------- AUTO SETTINGS (HIDDEN - তোমার কিছু করা লাগবে না) ----------
ENTRY_TF = "15m"
TREND_TF_1 = "1h"
TREND_TF_2 = "4h"
MIN_SCORE = 70
MIN_VOL_RATIO = 1.20
MAX_SPREAD_PCT = 0.30
LOOKBACK = 50

st.title("📈 Price Action + SMC Live Scanner")
st.caption("Live KuCoin Spot · BOS / CHoCH · Order Block · FVG · Liquidity Sweep · Discount Zone · Volume + Candle Pattern · No Paper Trade · No Telegram")

@st.cache_resource
def get_exchange():
    return ccxt.kucoin({"enableRateLimit": True, "options": {"defaultType": "spot"}})
ex = get_exchange()

# ---------- DATA ----------
@st.cache_data(ttl=25, show_spinner=False)
def fetch_df(symbol, tf, limit=200):
    try:
        rows = ex.fetch_ohlcv(symbol, timeframe=tf, limit=limit)
        if not rows:
            return None
        df = pd.DataFrame(rows, columns=["ts","open","high","low","close","volume"])
        df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
        return df
    except Exception:
        return None

@st.cache_data(ttl=60, show_spinner=False)
def get_top_100():
    try:
        tickers = ex.fetch_tickers()
        rows = []
        for sym, t in tickers.items():
            if sym.endswith("/USDT") and t.get("quoteVolume") and t.get("last"):
                # Stablecoin / Leveraged / Fan Token বাদ
                if any(x in sym for x in ["UP/USDT","DOWN/USDT","BULL","BEAR","USD3","USDC","TUSD","DAI","FDUSD"]):
                    continue
                rows.append((sym, float(t["quoteVolume"])))
        rows.sort(key=lambda x: x[1], reverse=True)
        return [r[0] for r in rows[:100]]
    except Exception:
        return ["BTC/USDT","ETH/USDT","SOL/USDT","XRP/USDT","DOGE/USDT","ADA/USDT","AVAX/USDT","LINK/USDT","MATIC/USDT","DOT/USDT"]

def add_ind(df):
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    # RSI 14
    delta = d["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi"] = 100 - (100 / (1 + rs))
    # ATR 14
    prev = d["close"].shift(1)
    tr = pd.concat([d["high"]-d["low"], (d["high"]-prev).abs(), (d["low"]-prev).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d["vol_sma"] = d["volume"].rolling(20).mean()
    return d

def trend_state(df):
    if df is None or len(df) < 60:
        return "UNKNOWN", False
    d = add_ind(df)
    r = d.iloc[-2]
    if pd.isna(r["ema50"]):
        return "UNKNOWN", False
    bull = r["close"] > r["ema20"] > r["ema50"]
    bear = r["close"] < r["ema20"] < r["ema50"]
    if bull:
        return "BULLISH", True
    if bear:
        return "BEARISH", False
    return "RANGE", False

def detect_smc(df):
    """PA + SMC Engine - Entry TF এর উপর"""
    d = add_ind(df)
    if len(d) < 80:
        return None
    # Completed Candle ব্যবহার - Forming Candle নয়
    row = d.iloc[-2]
    prev = d.iloc[-3]
    if pd.isna(row["atr"]) or pd.isna(row["vol_sma"]) or pd.isna(row["rsi"]):
        return None

    look = d.iloc[-52:-2]
    dealing_high = float(look["high"].max())
    dealing_low = float(look["low"].min())
    eq = (dealing_high + dealing_low) / 2
    in_discount = float(row["close"]) <= eq
    premium = not in_discount

    # --- Structure: BOS / CHoCH ---
    prior_high = float(d["high"].iloc[-22:-2].max())
    prior_low = float(d["low"].iloc[-22:-2].min())
    bos = float(row["close"]) > prior_high
    choch = False
    # CHoCH: আগে Lower Low বানিয়ে এখন Higher High ভাঙা
    if len(d) > 30:
        prev_low = float(d["low"].iloc[-32:-12].min())
        choch = float(row["low"]) > prev_low and bos

    # --- Liquidity Sweep ---
    sweep_low = float(look["low"].min())
    swept = float(row["low"]) < sweep_low and float(row["close"]) > sweep_low

    # --- Displacement + Order Block / FVG ---
    recent = d.iloc[-12:-2]
    disp = recent[(recent["close"] > recent["open"]) & ((recent["close"]-recent["open"]) > recent["atr"]*0.4)]
    ob = None
    fvg = None
    mitigation = False
    if not disp.empty:
        z = disp.iloc[-1]
        ob = (float(z["open"]), float(z["close"]))
        mitigation = float(row["low"]) <= float(z["close"]) and float(row["close"]) > float(z["open"])
        # FVG: 3 Candle Gap
        if len(d) >= 5:
            c1 = d.iloc[-5]; c3 = d.iloc[-3]
            if float(c3["low"]) > float(c1["high"]):
                fvg = (float(c1["high"]), float(c3["low"]))

    # --- Candle Pattern ---
    body = abs(float(row["close"])-float(row["open"]))
    rng = max(float(row["high"])-float(row["low"]), 1e-12)
    lower_wick = min(float(row["open"]), float(row["close"])) - float(row["low"])
    upper_wick = float(row["high"]) - max(float(row["open"]), float(row["close"]))
    engulfing = (float(prev["close"]) < float(prev["open"]) and float(row["close"]) > float(row["open"]) and float(row["open"]) <= float(prev["close"]) and float(row["close"]) >= float(prev["open"]))
    hammer = lower_wick >= 2*max(body, 1e-12) and upper_wick <= rng*0.25 and float(row["close"]) > float(row["open"])
    pinbar = lower_wick >= rng*0.6
    pattern = "Bullish Engulfing" if engulfing else "Hammer" if hammer else "Pin Bar" if pinbar else "None"

    # --- Volume ---
    vol_ratio = float(row["volume"] / row["vol_sma"]) if row["vol_sma"] > 0 else 0
    vol_ok = vol_ratio >= MIN_VOL_RATIO

    # --- Scoring (100) ---
    checks = {
        "BOS / Breakout": bos,
        "CHoCH": choch,
        "Discount Zone": in_discount,
        "Liquidity Sweep + Reclaim": swept,
        "OB Mitigation": mitigation,
        "FVG Present": fvg is not None,
        "Volume Confirm": vol_ok,
        "Candle Pattern": pattern != "None",
        "EMA Trend": float(row["close"]) > float(row["ema20"]),
        "RSI Healthy (35-68)": 35 <= float(row["rsi"]) <= 68,
    }
    # Weight: BOS + Discount + Mitigation বেশি গুরুত্বপূর্ণ
    weights = {"BOS / Breakout": 18, "CHoCH": 12, "Discount Zone": 12, "Liquidity Sweep + Reclaim": 10, "OB Mitigation": 12, "FVG Present": 8, "Volume Confirm": 10, "Candle Pattern": 6, "EMA Trend": 6, "RSI Healthy (35-68)": 6}
    score = sum(weights[k] for k, v in checks.items() if v)
    # Over-extended হলে বাদ
    if float(row["close"]) > float(row["ema20"]) + 3*float(row["atr"]):
        return None

    entry = float(row["close"])
    atr = float(row["atr"])
    return {
        "entry": entry, "sl": entry - 1.5*atr, "tp1": entry + 2*atr, "tp2": entry + 3*atr,
        "atr": atr, "score": int(score), "rsi": float(row["rsi"]),
        "vol_ratio": round(vol_ratio, 2), "pattern": pattern,
        "structure": "BOS" if bos else "CHoCH" if choch else "No Break",
        "pd_zone": "Discount" if in_discount else "Premium",
        "sweep": swept, "mitigation": mitigation,
        "ob": ob, "fvg": fvg, "eq": eq,
        "range_high": dealing_high, "range_low": dealing_low,
        "checks": checks, "reasons": [k for k, v in checks.items() if v]
    }

def scan_one(sym, btc_bull):
    try:
        # Spread Check - Ticker থেকে
        try:
            t = ex.fetch_ticker(sym)
            bid, ask = t.get("bid"), t.get("ask")
            if bid and ask and bid > 0:
                spread = (ask-bid)/bid*100
                if spread > MAX_SPREAD_PCT:
                    return None, f"Spread {spread:.3f}% বেশি"
            else:
                spread = 0
        except Exception:
            spread = 0
        df_e = fetch_df(sym, ENTRY_TF, 200)
        if df_e is None:
            return None, "No Data"
        # MTF Filter: BTC 1h/4h Bearish হলে Altcoin BUY দুর্বল - BTC Bullish না হলে Score কমবে
        # কিন্তু BTC নিজে হলে এই Filter লাগবে না
        sig = detect_smc(df_e)
        if not sig:
            return None, "Setup মিলেনি"
        if not btc_bull and sym != "BTC/USDT":
            sig["score"] -= 10
        if sig["score"] < MIN_SCORE:
            return None, f"Score {sig['score']} < {MIN_SCORE}"
        sig["symbol"] = sym
        sig["spread"] = round(float(spread), 3)
        sig["df"] = df_e
        return sig, "OK"
    except Exception as e:
        return None, str(e)[:100]

# ---------- UI - শুধু ২টা কন্ট্রোল ----------
if "signals" not in st.session_state:
    st.session_state.signals = []
    st.session_state.rejected = []
    st.session_state.last_scan = "এখনো Scan হয়নি"
    st.session_state.btc_trend = "UNKNOWN"

c_top1, c_top2 = st.columns([1, 1.2])
with c_top1:
    coin_count = st.select_slider("কয়টি Coin Scan করবো?", options=[5, 10, 20, 50, 100], value=20)
with c_top2:
    st.write("")
    st.write("")
    scan_now = st.button("🔎 SCAN NOW - Live Signal খুঁজো", type="primary", use_container_width=True)

st.caption(f"Last Scan: {st.session_state.last_scan} · BTC 1h/4h Trend: {st.session_state.btc_trend} · Entry TF: {ENTRY_TF} · Auto Min Score: {MIN_SCORE}")

if scan_now:
    all_syms = get_top_100()[:int(coin_count)]
    # BTC Trend আগে
    try:
        btc_1h = fetch_df("BTC/USDT", TREND_TF_1, 100)
        btc_4h = fetch_df("BTC/USDT", TREND_TF_2, 100)
        _, b1 = trend_state(btc_1h)
        _, b2 = trend_state(btc_4h)
        btc_bull = b1 and b2
        st.session_state.btc_trend = "BULLISH ✅" if btc_bull else "NOT BULLISH ⚠️"
    except Exception:
        btc_bull = True
        st.session_state.btc_trend = "UNKNOWN"

    found, rejected = [], []
    bar = st.progress(0)
    status = st.empty()
    # 100 Coin দ্রুত Scan এর জন্য Parallel Thread
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(scan_one, s, btc_bull): s for s in all_syms}
        done = 0
        for fut in as_completed(futures):
            sym = futures[fut]
            done += 1
            bar.progress(done / len(all_syms))
            status.text(f"Scanning {done}/{len(all_syms)} - {sym}...")
            try:
                sig, reason = fut.result()
                if sig:
                    found.append(sig)
                else:
                    rejected.append({"Coin": sym, "কারণ": reason})
            except Exception as e:
                rejected.append({"Coin": sym, "কারণ": str(e)[:80]})
    status.empty()
    bar.empty()
    st.session_state.signals = found
    st.session_state.rejected = rejected
    st.session_state.last_scan = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    if found:
        st.success(f"✅ {len(found)} টা Real BUY Signal পাওয়া গেছে!")
    else:
        st.warning("⚠️ এই মুহূর্তে কোনো Strong Setup নেই। ভালো Setup এর জন্য অপেক্ষা করাই Discipline।")

# ---------- RESULTS ----------
st.subheader(f"🔥 Live BUY Signals ({len(st.session_state.signals)})")
sigs = sorted(st.session_state.signals, key=lambda x: x["score"], reverse=True)
if not sigs:
    st.info("এখনো Scan করো নাই, অথবা Market-এ এখন কোনো Strong PA + SMC Setup নেই। Scan Now চাপো।")
else:
    for sig in sigs:
        with st.expander(f"{sig['symbol']} · {sig['structure']} · {sig['pd_zone']} · Score {sig['score']}/100", expanded=True):
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Entry", f"{sig['entry']:.6g}")
            m2.metric("Stop Loss", f"{sig['sl']:.6g}")
            m3.metric("TP1 (2R)", f"{sig['tp1']:.6g}")
            m4.metric("TP2 (3R)", f"{sig['tp2']:.6g}")
            m5.metric("Vol / RSI / Spread", f"{sig['vol_ratio']}x / {sig['rsi']:.0f} / {sig['spread']}%")
            st.write(f"**Structure:** {sig['structure']} · **P/D:** {sig['pd_zone']} · **Mitigation:** {'✅ Yes' if sig['mitigation'] else '❌ No'} · **Sweep:** {'✅ Yes' if sig['sweep'] else '❌ No'} · **Pattern:** {sig['pattern']}")
            st.write(f"**Range:** {sig['range_low']:.6g} - {sig['range_high']:.6g} · **EQ (50%):** {sig['eq']:.6g} · **Bull OB:** {sig['ob']} · **Bull FVG:** {sig['fvg']}")
            st.write(f"**Confirmations:** {', '.join(sig['reasons'])}")
            df = sig.get("df")
            if df is not None and not df.empty:
                fig = go.Figure([go.Candlestick(x=df["ts"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name=sig["symbol"])])
                for y, lbl in [(sig["entry"],"Entry"), (sig["sl"],"SL"), (sig["tp1"],"TP1"), (sig["tp2"],"TP2")]:
                    fig.add_hline(y=y, line_dash="dash", annotation_text=lbl)
                if sig.get("ob"):
                    fig.add_hrect(y0=sig["ob"][0], y1=sig["ob"][1], opacity=0.15, annotation_text="Bull OB", line_width=0)
                if sig.get("fvg"):
                    fig.add_hrect(y0=sig["fvg"][0], y1=sig["fvg"][1], opacity=0.15, annotation_text="Bull FVG", line_width=0)
                fig.add_hline(y=sig["eq"], line_dash="dot", annotation_text="EQ 50%")
                fig.update_layout(height=380, xaxis_rangeslider_visible=False, margin=dict(l=0, r=0, t=10, b=0))
                st.plotly_chart(fig, use_container_width=True)

if st.session_state.get("rejected"):
    with st.expander(f"Filtered / Skip করা Coin ({len(st.session_state.rejected)})"):
        st.dataframe(pd.DataFrame(st.session_state.rejected), use_container_width=True, hide_index=True)

st.caption("Disclaimer: এটা Educational Scanner। Signal মানেই Profit না। নিজের Risk Management ছাড়া Real টাকা দিয়ে Trade করো না।")
