# ===== FINAL PRO app.py - Paste + Run =====
import os, sys, subprocess
def _bash(cmd):
    print(f"$ {cmd}")
    subprocess.run(cmd, shell=True)
if os.environ.get("STREAMLIT_RUN") != "1":
    _bash(f"{sys.executable} -m pip install -q streamlit pandas plotly ccxt numpy")
    os.environ["STREAMLIT_RUN"] = "1"
    _bash(f"{sys.executable} -m streamlit run app.py --server.port 5000 --server.address 0.0.0.0")
    sys.exit(0)

# ================= APP =================
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ccxt
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

st.set_page_config(page_title="PRO SMC Scanner - Real Money Setup", page_icon="📈", layout="wide")
st.title("📈 PRO SMC + Price Action - Real Money Setup")
st.caption("5m / 15m / 1h / 4h / 1d - Multi-Timeframe Confluence · SMC · Risk Management · Fee + Slippage সহ")

@st.cache_resource
def get_exchange():
    return ccxt.kucoin({"enableRateLimit": True, "options": {"defaultType": "spot"}})
ex = get_exchange()

# ---------- PRO SETTINGS (AUTO) ----------
MIN_SCORE_PRO = 75  # Real টাকার জন্য High Bar
FEE_PCT = 0.10      # KuCoin Spot Fee ~0.1%
SLIPPAGE_PCT = 0.05 # Slippage ধরে নেওয়া
RISK_REWARD_MIN = 2.0
MIN_VOL_RATIO = 1.30
MAX_SPREAD = 0.20   # %

@st.cache_data(ttl=25, show_spinner=False)
def fetch_df(symbol, tf, limit=300):
    try:
        rows = ex.fetch_ohlcv(symbol, timeframe=tf, limit=limit)
        if not rows: return None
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
                if any(x in sym for x in ["UP/USDT","DOWN/USDT","BULL","BEAR","USDC","TUSD","DAI","FDUSD","USD3"]):
                    continue
                rows.append((sym, float(t["quoteVolume"])))
        rows.sort(key=lambda x: x[1], reverse=True)
        return [r[0] for r in rows[:100]]
    except Exception:
        return ["BTC/USDT","ETH/USDT","SOL/USDT","XRP/USDT","DOGE/USDT","ADA/USDT","AVAX/USDT","LINK/USDT","DOT/USDT","MATIC/USDT"]

def add_ind(df):
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    d["ema200"] = d["close"].ewm(span=200, adjust=False).mean()
    delta = d["close"].diff()
    gain = delta.where(delta>0,0).rolling(14).mean()
    loss = (-delta.where(delta<0,0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi"] = 100 - (100/(1+rs))
    prev = d["close"].shift(1)
    tr = pd.concat([d["high"]-d["low"], (d["high"]-prev).abs(), (d["low"]-prev).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d["vol_sma"] = d["volume"].rolling(20).mean()
    d["vol_sma50"] = d["volume"].rolling(50).mean()
    return d

def htf_bias(df):
    if df is None or len(df) < 60: return "UNKNOWN", 0
    d = add_ind(df); r = d.iloc[-2]
    if pd.isna(r["ema50"]) or pd.isna(r["ema200"]): return "UNKNOWN", 0
    if r["close"] > r["ema20"] > r["ema50"] and r["close"] > r["ema200"]: return "BULLISH", 15
    if r["close"] < r["ema20"] < r["ema50"] and r["close"] < r["ema200"]: return "BEARISH", -15
    if r["close"] > r["ema50"]: return "MILD BULL", 5
    return "MILD BEAR", -5

def analyze(sym, entry_tf, account_usdt, risk_pct):
    try:
        # 1. Spread Check
        try:
            t = ex.fetch_ticker(sym)
            bid, ask = t.get("bid"), t.get("ask")
            if bid and ask and bid>0:
                spread = (ask-bid)/bid*100
                if spread > MAX_SPREAD: return None, f"Spread {spread:.2f}% বেশি - Fee খেয়ে ফেলবে"
            else: spread = 0
        except Exception: spread = 0

        # 2. সব TF ডাটা
        dfs = {}
        for tf in ["5m","15m","1h","4h","1d"]:
            dfs[tf] = fetch_df(sym, tf, 300)
        df_e = dfs.get(entry_tf)
        if df_e is None or len(df_e) < 100: return None, "Data কম"

        d = add_ind(df_e)
        row = d.iloc[-2]; prev = d.iloc[-3]
        if pd.isna(row["atr"]) or pd.isna(row["vol_sma"]): return None, "Indicator তৈরি হয়নি"

        # 3. HTF Bias - 1d সবচেয়ে ভারী, তারপর 4h, 1h
        bias_1d, s_1d = htf_bias(dfs["1d"])
        bias_4h, s_4h = htf_bias(dfs["4h"])
        bias_1h, s_1h = htf_bias(dfs["1h"])
        htf_score = s_1d + s_4h + s_1h  # -35 থেকে +35
        # 1d Bearish হলে Real টাকায় BUY নেওয়া মানা
        if bias_1d == "BEARISH" and sym != "BTC/USDT":
            return None, f"1D Bearish ({bias_1d}) - Real টাকায় BUY নেওয়া Risky"

        # 4. SMC - Entry TF
        look = d.iloc[-52:-2]
        dh, dl = float(look["high"].max()), float(look["low"].min())
        eq = (dh+dl)/2
        in_discount = float(row["close"]) <= eq
        prior_high = float(d["high"].iloc[-22:-2].max())
        prior_low = float(d["low"].iloc[-22:-2].min())
        bos = float(row["close"]) > prior_high
        # CHoCH
        choch = float(row["low"]) > float(d["low"].iloc[-32:-12].min()) and bos
        # Liquidity Sweep
        swept = float(row["low"]) < float(look["low"].min()) and float(row["close"]) > float(look["low"].min())
        # Displacement + OB + FVG
        recent = d.iloc[-12:-2]
        disp = recent[(recent["close"]>recent["open"]) & ((recent["close"]-recent["open"]) > recent["atr"]*0.4)]
        ob, fvg, mitigation = None, None, False
        if not disp.empty:
            z = disp.iloc[-1]
            ob = (float(z["open"]), float(z["close"]))
            mitigation = float(row["low"]) <= float(z["close"]) and float(row["close"]) > float(z["open"])
            if len(d) >= 5:
                c1, c3 = d.iloc[-5], d.iloc[-3]
                if float(c3["low"]) > float(c1["high"]): fvg = (float(c1["high"]), float(c3["low"]))
        # Candle Pattern
        body = abs(float(row["close"])-float(row["open"]))
        rng = max(float(row["high"])-float(row["low"]), 1e-12)
        lw = min(float(row["open"]), float(row["close"])) - float(row["low"])
        uw = float(row["high"]) - max(float(row["open"]), float(row["close"]))
        engulf = float(prev["close"]) < float(prev["open"]) and float(row["close"]) > float(row["open"]) and float(row["open"]) <= float(prev["close"]) and float(row["close"]) >= float(prev["open"])
        hammer = lw >= 2*max(body,1e-12) and uw <= rng*0.25 and float(row["close"]) > float(row["open"])
        pattern = "Engulfing" if engulf else "Hammer" if hammer else "Pin Bar" if lw >= rng*0.6 else "None"
        vol_ratio = float(row["volume"]/row["vol_sma"]) if row["vol_sma"]>0 else 0
        vol_ok = vol_ratio >= MIN_VOL_RATIO

        # 5. Scoring - PRO Weight
        checks = {
            "BOS Breakout": bos, "CHoCH": choch, "Discount Zone": in_discount,
            "Liquidity Sweep": swept, "OB Mitigation": mitigation, "FVG": fvg is not None,
            "Volume": vol_ok, "Pattern": pattern!="None", "EMA Trend": float(row["close"])>float(row["ema20"]),
            "RSI 35-68": 35 <= float(row["rsi"]) <= 68, "Above EMA200": float(row["close"])>float(row["ema200"]),
            "HTF Confluence (1h+4h+1d Bull)": htf_score >= 20,
        }
        weights = {"BOS Breakout":15, "CHoCH":10, "Discount Zone":10, "Liquidity Sweep":8, "OB Mitigation":12, "FVG":7, "Volume":10, "Pattern":5, "EMA Trend":5, "RSI 35-68":5, "Above EMA200":5, "HTF Confluence (1h+4h+1d Bull)":8}
        score = sum(weights[k] for k,v in checks.items() if v)
        # HTF Score যোগ
        score += max(0, htf_score//2)  # +0 থেকে +17
        score = min(100, score)

        if score < MIN_SCORE_PRO: return None, f"Score {score} < {MIN_SCORE_PRO} - PRO Bar পূরণ হয়নি"
        if float(row["close"]) > float(row["ema20"]) + 3*float(row["atr"]): return None, "Over-Extended"

        # 6. Real Money Trade Plan - Fee + Slippage সহ
        entry_raw = float(row["close"]); atr = float(row["atr"])
        # Slippage ধরে Entry একটু উপরে
        entry = entry_raw * (1 + SLIPPAGE_PCT/100)
        sl = entry - 1.5*atr
        tp1 = entry + 2*atr
        tp2 = entry + 3*atr
        # Fee বাদ দিয়ে আসল R:R
        gross_rr = (tp2-entry)/(entry-sl)
        net_rr = gross_rr - (FEE_PCT*2/100)/((entry-sl)/entry)  # Approx
        if net_rr < RISK_REWARD_MIN: return None, f"Net R:R {net_rr:.2f} < {RISK_REWARD_MIN} - Fee খেয়ে ফেলবে"
        # Position Size - Risk Based
        risk_usdt = account_usdt * (risk_pct/100)
        risk_per_coin = entry - sl
        qty = risk_usdt / max(risk_per_coin, 1e-12) if risk_per_coin>0 else 0
        cost = qty * entry
        if cost > account_usdt*0.95: qty = (account_usdt*0.95)/entry; cost = qty*entry
        loss_if_sl = (entry-sl)*qty
        profit_if_tp2 = (tp2-entry)*qty
        fee_cost = cost * (FEE_PCT/100)*2  # Buy + Sell

        return {
            "symbol": sym, "tf": entry_tf, "entry": entry, "entry_raw": entry_raw,
            "sl": sl, "tp1": tp1, "tp2": tp2, "atr": atr, "score": int(score),
            "rsi": float(row["rsi"]), "vol_ratio": round(vol_ratio,2), "spread": round(float(spread),3),
            "pattern": pattern, "structure": "BOS" if bos else "CHoCH" if choch else "No Break",
            "pd": "Discount" if in_discount else "Premium", "sweep": swept, "mitigation": mitigation,
            "ob": ob, "fvg": fvg, "eq": eq, "dh": dh, "dl": dl, "htf": f"1D:{bias_1d} / 4h:{bias_4h} / 1h:{bias_1h}",
            "htf_score": htf_score, "rr": round(net_rr,2), "qty": qty, "cost": cost,
            "risk_usdt": risk_usdt, "loss_if_sl": loss_if_sl, "profit_if_tp2": profit_if_tp2, "fee_cost": fee_cost,
            "reasons": [k for k,v in checks.items() if v], "df": df_e
        }, "OK"
    except Exception as e:
        return None, str(e)[:120]

# ---------- UI - শুধু যা দরকার ----------
if "signals" not in st.session_state:
    st.session_state.signals=[]; st.session_state.rejected=[]; st.session_state.last_scan="এখনো Scan হয়নি"

# Timeframe + Coin + Risk - Real টাকার জন্য এই ৩টা লাগবেই
c1, c2, c3 = st.columns([1,1,1])
with c1:
    entry_tf = st.selectbox("Entry Timeframe", ["5m","15m","1h","4h","1d"], index=1, help="5m=Scalp, 15m=Intraday, 1h=Swing, 4h/1d=Position")
with c2:
    coin_count = st.select_slider("কয়টি Coin Scan করবো?", options=[5,10,20,50,100], value=20)
with c3:
    account = st.number_input("তোমার Capital (USDT)", min_value=10, value=1000, step=100)
    risk_pct = st.slider("Per Trade Risk %", 0.5, 2.0, 1.0, step=0.5)

scan_now = st.button("🔎 SCAN NOW - PRO Signal খুঁজো", type="primary", use_container_width=True)
st.caption(f"Last Scan: {st.session_state.last_scan} · Auto Min Score: {MIN_SCORE_PRO} · Auto Min R:R: {RISK_REWARD_MIN} · Fee: {FEE_PCT}% + Slippage: {SLIPPAGE_PCT}% ধরা আছে")

if scan_now:
    all_syms = get_top_100()[:int(coin_count)]
    found, rejected = [], []
    bar = st.progress(0); status = st.empty()
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = {pool.submit(analyze, s, entry_tf, float(account), float(risk_pct)): s for s in all_syms}
        done=0
        for fut in as_completed(futs):
            sym=futs[fut]; done+=1; bar.progress(done/len(all_syms)); status.text(f"Scanning {done}/{len(all_syms)} - {sym}...")
            try:
                sig, reason = fut.result()
                if sig: found.append(sig)
                else: rejected.append({"Coin": sym, "কারণ": reason})
            except Exception as e: rejected.append({"Coin": sym, "কারণ": str(e)[:80]})
    status.empty(); bar.empty()
    st.session_state.signals=found; st.session_state.rejected=rejected
    st.session_state.last_scan = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    if found: st.success(f"✅ {len(found)} টা PRO Signal পাওয়া গেছে!")
    else: st.warning("⚠️ PRO Filter-এ এখন কোনো Coin পাস করেনি। এটাই Real Trading - বেশিরভাগ সময় No Trade-ই Best Trade।")

# ---------- RESULTS ----------
st.subheader(f"🔥 PRO BUY Signals ({len(st.session_state.signals)})")
sigs = sorted(st.session_state.signals, key=lambda x: x["score"], reverse=True)
if not sigs:
    st.info("Scan করো। Signal না আসলে বুঝবা Market এখন Real টাকার জন্য Safe না।")
else:
    for sig in sigs:
        with st.expander(f"{sig['symbol']} · {sig['tf']} · {sig['structure']} · {sig['pd']} · Score {sig['score']}/100 · Net R:R {sig['rr']}", expanded=True):
            m1,m2,m3,m4,m5 = st.columns(5)
            m1.metric("Entry (Slippage সহ)", f"{sig['entry']:.6g}")
            m2.metric("Stop Loss", f"{sig['sl']:.6g}")
            m3.metric("TP1 (2R)", f"{sig['tp1']:.6g}")
            m4.metric("TP2 (3R)", f"{sig['tp2']:.6g}")
            m5.metric("Net R:R / Vol / RSI", f"{sig['rr']} / {sig['vol_ratio']}x / {sig['rsi']:.0f}")
            st.info(f"💰 **Trade Plan (Capital {account} USDT, Risk {risk_pct}%):** Qty: **{sig['qty']:.4f} {sig['symbol'].split('/')[0]}** · Cost: **{sig['cost']:.2f} USDT** · SL হলে Loss: **-{sig['loss_if_sl']:.2f} USDT** · TP2 হলে Profit: **+{sig['profit_if_tp2']:.2f} USDT** · Fee (Buy+Sell): ~{sig['fee_cost']:.2f} USDT · Spread: {sig['spread']}%")
            st.write(f"**HTF:** {sig['htf']} · **Structure:** {sig['structure']} · **Pattern:** {sig['pattern']} · **Sweep:** {'✅' if sig['sweep'] else '❌'} · **OB Mitigation:** {'✅' if sig['mitigation'] else '❌'}")
            st.write(f"**Range:** {sig['dl']:.6g} - {sig['dh']:.6g} · **EQ 50%:** {sig['eq']:.6g} · **OB:** {sig['ob']} · **FVG:** {sig['fvg']}")
            st.write(f"**Confirmations:** {', '.join(sig['reasons'])}")
            df = sig.get("df")
            if df is not None and not df.empty:
                fig = go.Figure([go.Candlestick(x=df["ts"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name=sig["symbol"])])
                for y,lbl in [(sig["entry"],"Entry"), (sig["sl"],"SL"), (sig["tp1"],"TP1"), (sig["tp2"],"TP2")]:
                    fig.add_hline(y=y, line_dash="dash", annotation_text=lbl)
                if sig.get("ob"): fig.add_hrect(y0=sig["ob"][0], y1=sig["ob"][1], opacity=0.18, annotation_text="Bull OB", line_width=0)
                if sig.get("fvg"): fig.add_hrect(y0=sig["fvg"][0], y1=sig["fvg"][1], opacity=0.18, annotation_text="Bull FVG", line_width=0)
                fig.add_hline(y=sig["eq"], line_dash="dot", annotation_text="EQ 50%")
                fig.update_layout(height=400, xaxis_rangeslider_visible=False, margin=dict(l=0,r=0,t=10,b=0))
                st.plotly_chart(fig, use_container_width=True)
            st.warning("⚠️ Real টাকায় ঢোকার আগে ১টা Candle Close হতে দাও। Entry Price Confirm না হলে Trade নিও না।")

if st.session_state.get("rejected"):
    with st.expander(f"Filtered / Skip করা Coin ({len(st.session_state.rejected)})"):
        st.dataframe(pd.DataFrame(st.session_state.rejected), use_container_width=True, hide_index=True)

st.caption("⚠️ Disclaimer: এটা Signal, Guarantee না। Real টাকায় Trade করার আগে Demo-তে ১০০টা Signal Test করো। কখনোই Capital-এর ১-২%-এর বেশি এক Trade-এ Risk নিও না।")
