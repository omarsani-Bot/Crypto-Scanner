# ===== Crypto Scanner - Semi-Auto v7.1 - FIXED No Signal =====
import os, sys, subprocess
def _bash(c):
    print(f"$ {c}"); subprocess.run(c, shell=True)
if os.environ.get("STREAMLIT_RUN") != "1":
    _bash(f"{sys.executable} -m pip install -q streamlit pandas plotly ccxt numpy websocket-client")
    os.environ["STREAMLIT_RUN"] = "1"
    _bash(f"{sys.executable} -m streamlit run app.py --server.port 5000 --server.address 0.0.0.0")
    sys.exit(0)

import time, json, threading
from datetime import datetime, timezone, date
import numpy as np, pandas as pd
import plotly.graph_objects as go
import streamlit as st, ccxt

st.set_page_config(page_title="Crypto Scanner", page_icon="📈", layout="wide")
st.title("📈 Crypto Scanner")
st.caption("Binance Live · Semi-Auto · Fixed - Signal না আসলে Debug দেখাবে")

mode = st.sidebar.selectbox("Mode", ["📝 Paper - Fake Money Test", "🔴 Real - Binance Live"], index=0)
api_key=""; api_secret=""
if mode.startswith("🔴"):
    api_key = st.sidebar.text_input("Binance API Key", type="password")
    api_secret = st.sidebar.text_input("Binance Secret", type="password")
    testnet = st.sidebar.checkbox("Use Testnet", value=True)
else:
    testnet=True

@st.cache_resource
def get_ex(_mode, _key, _sec, _test):
    if _mode.startswith("🔴") and _key:
        ex = ccxt.binance({"apiKey": _key, "secret": _sec, "enableRateLimit": True, "options": {"defaultType": "spot"}})
        if _test: ex.set_sandbox_mode(True)
        return ex
    return ccxt.binance({"enableRateLimit": True, "options": {"defaultType": "spot"}})
ex = get_ex(mode, api_key, api_secret, testnet)

if "signals" not in st.session_state: st.session_state.signals=[]
if "all_coins" not in st.session_state: st.session_state.all_coins=[]
if "debug" not in st.session_state: st.session_state.debug=[]
if "last_scan" not in st.session_state: st.session_state.last_scan="Not scanned"
if "daily_losses" not in st.session_state: st.session_state.daily_losses=0
if "daily_wins" not in st.session_state: st.session_state.daily_wins=0
if "daily_date" not in st.session_state: st.session_state.daily_date=str(date.today())
if "trade_log" not in st.session_state: st.session_state.trade_log=[]
if "open_positions" not in st.session_state: st.session_state.open_positions=[]
if "paper_balance" not in st.session_state: st.session_state.paper_balance=1000.0
if st.session_state.daily_date != str(date.today()):
    st.session_state.daily_losses=0; st.session_state.daily_wins=0; st.session_state.daily_date=str(date.today()); st.session_state.trade_log=[]

MAX_LOSS=2; BLOCKED = st.session_state.daily_losses >= MAX_LOSS

def grade(s100):
    s=s100/10
    if s>=9: return "A+", "Strong", "🟢"
    if s>=8: return "A", "Very Good", "🟢"
    if s>=7: return "B", "Good", "🟡"
    if s>=6: return "C", "Watch", "🟠"
    return "D", "Avoid", "🔴"

@st.cache_data(ttl=20, show_spinner=False)
def fetch_df(sym, tf, limit=300):
    try:
        rows=ex.fetch_ohlcv(sym, timeframe=tf, limit=limit)
        if not rows: return None
        df=pd.DataFrame(rows, columns=["ts","open","high","low","close","volume"])
        df["ts"]=pd.to_datetime(df["ts"], unit="ms", utc=True); return df
    except Exception as e: return None

@st.cache_data(ttl=60, show_spinner=False)
def top_coins(n=100):
    try:
        tks=ex.fetch_tickers(); rows=[]
        for s,t in tks.items():
            if s.endswith("/USDT") and t.get("quoteVolume"):
                if any(x in s for x in ["UP/USDT","DOWN/USDT","BULL","BEAR","USDC","TUSD","DAI","FDUSD","EUR","GBP"]): continue
                rows.append((s, float(t["quoteVolume"])))
        rows.sort(key=lambda x: x[1], reverse=True); return [r[0] for r in rows[:n]]
    except Exception as e:
        st.error(f"Binance থেকে Coin List আসেনি: {e}")
        return ["BTC/USDT","ETH/USDT","SOL/USDT","XRP/USDT","DOGE/USDT","ADA/USDT","AVAX/USDT","LINK/USDT","DOT/USDT","NEAR/USDT","LTC/USDT","ATOM/USDT","APT/USDT","ARB/USDT","OP/USDT","INJ/USDT","SUI/USDT","TAO/USDT","PEPE/USDT","SHIB/USDT"]

def add_ind(df):
    d=df.copy()
    d["ema20"]=d["close"].ewm(span=20, adjust=False).mean(); d["ema50"]=d["close"].ewm(span=50, adjust=False).mean(); d["ema200"]=d["close"].ewm(span=200, adjust=False).mean()
    delta=d["close"].diff(); gain=delta.where(delta>0,0).rolling(14).mean(); loss=(-delta.where(delta<0,0)).rolling(14).mean()
    rs=gain/loss.replace(0,np.nan); d["rsi"]=100-(100/(1+rs))
    prev=d["close"].shift(1); tr=pd.concat([d["high"]-d["low"], (d["high"]-prev).abs(), (d["low"]-prev).abs()], axis=1).max(axis=1)
    d["atr"]=tr.rolling(14).mean(); d["vol_sma"]=d["volume"].rolling(20).mean(); return d

def htf_bias(df):
    if df is None or len(df)<60: return "UNKNOWN",0
    d=add_ind(df); r=d.iloc[-2]
    if pd.isna(r["ema50"]) or pd.isna(r["ema200"]): return "UNKNOWN",0
    if r["close"]>r["ema20"]>r["ema50"] and r["close"]>r["ema200"]: return "BULLISH",15
    if r["close"]<r["ema20"]<r["ema50"] and r["close"]<r["ema200"]: return "BEARISH",-15
    if r["close"]>r["ema50"]: return "MILD BULL",5
    return "MILD BEAR",-5

def get_funding(sym):
    try: return float(ex.fetch_funding_rate(sym).get("fundingRate",0))
    except Exception: return 0

def analyze_debug(sym, tf, capital, risk_pct, btc_bearish):
    # এই Function-এ কোনো Block নেই, সব Coin-এর Result + কেনো বাদ গেলো দেখাবে
    try:
        dfs={t: fetch_df(sym, t, 300) for t in ["15m","1h","4h","1d"]}
        df_e=dfs.get(tf) if tf in dfs else fetch_df(sym, tf, 300)
        if df_e is None or len(df_e)<100:
            return {"symbol":sym,"score100":0,"score10":0,"grade":"D","label":"No Data","emoji":"🔴","entry":0,"sl":0,"tp1":0,"tp2":0,"rsi":0,"vol":0,"funding":0,"pattern":"-","structure":"-","pd":"-","fib":0,"sweep":False,"mitigation":False,"retest":False,"ob":None,"fvg":None,"eq":0,"htf":"-","reasons":[],"passed":0,"missing":[],"df":df_e,"qty":0,"cost":0,"risk_usdt":0,"loss_if_sl":0,"profit_if_tp2":0,"pure":False}, "No Data"
        d=add_ind(df_e); row=d.iloc[-2]; prev=d.iloc[-3]
        look=d.iloc[-52:-2]; dh, dl=float(look["high"].max()), float(look["low"].min()); eq=(dh+dl)/2
        in_discount=float(row["close"])<=eq; fib=(float(row["close"])-dl)/max(dh-dl,1e-12)
        bos=float(row["close"])>float(d["high"].iloc[-22:-2].max()); choch=float(row["low"])>float(d["low"].iloc[-32:-12].min()) and bos
        swept=float(row["low"])<float(look["low"].min()) and float(row["close"])>float(look["low"].min())
        recent=d.iloc[-12:-2]; disp=recent[(recent["close"]>recent["open"]) & ((recent["close"]-recent["open"])>recent["atr"]*0.4)]
        ob, fvg, mitigation, retest = None, None, False, False
        if not disp.empty:
            z=disp.iloc[-1]; ob=(float(z["open"]), float(z["close"]))
            mitigation=float(row["low"])<=float(z["close"]) and float(row["close"])>float(z["open"])
            retest=float(prev["low"])<=float(z["close"]) and float(prev["close"])>float(z["open"]) and float(row["close"])>float(prev["close"])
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
        htf_all=(b1d in ["BULLISH","MILD BULL"]) and (b4h in ["BULLISH","MILD BULL"]) and (b1h in ["BULLISH","MILD BULL"])
        funding=get_funding(sym); funding_ok=abs(funding)<0.0005
        conds={"BOS/CHoCH": bos or choch,"Discount": in_discount and fib<=0.50,"OB Retest": retest,"FVG/Sweep": (fvg is not None) or swept,"Volume 1.5x": vol>=1.5,"HTF 3/3": htf_all,"Funding": funding_ok,"RSI 40-65": 40<=float(row["rsi"])<=65,"EMA200": float(row["close"])>float(row["ema200"]),"Candle": pattern!="None"}
        passed=sum(conds.values())
        missing=[k for k,v in conds.items() if not v]
        score100=min(100, 60+passed*3+min(10,int(vol*2))) if passed>=5 else int(passed*7)
        # Ultra Pure = 9/10 + 80+, কিন্তু এখন Pure না হলেও List-এ দেখাবো
        is_pure = (passed>=9 and score100>=80 and not (btc_bearish and sym!="BTC/USDT"))
        score10=round(score100/10,1); g, lab, em = grade(score100)
        entry=float(row["close"]); atr=float(row["atr"]) if not pd.isna(row["atr"]) else entry*0.01
        sl=entry-1.5*atr; tp1=entry+2*atr; tp2=entry+3*atr
        risk_usdt=capital*(risk_pct/100); qty=risk_usdt/max(entry-sl,1e-12); cost=qty*entry
        if cost>capital*0.95: qty=(capital*0.95)/entry; cost=qty*entry
        res={"symbol":sym,"score100":score100,"score10":score10,"grade":g,"label":lab,"emoji":em,"entry":entry,"sl":sl,"tp1":tp1,"tp2":tp2,"rsi":float(row["rsi"]) if not pd.isna(row["rsi"]) else 0,"vol":round(vol,2),"funding":funding,"pattern":pattern,"structure":"BOS" if bos else "CHoCH" if choch else "No Break","pd":"Discount" if in_discount else "Premium","fib":round(fib,2),"sweep":swept,"mitigation":mitigation,"retest":retest,"ob":ob,"fvg":fvg,"eq":eq,"htf":f"1D:{b1d} / 4h:{b4h} / 1h:{b1h}","reasons":[k for k,v in conds.items() if v],"passed":passed,"missing":missing,"df":df_e,"qty":qty,"cost":cost,"risk_usdt":risk_usdt,"loss_if_sl":(entry-sl)*qty,"profit_if_tp2":(tp2-entry)*qty,"pure":is_pure}
        debug_msg = "✅ PURE" if is_pure else f"❌ বাদ - {passed}/10 - Missing: {', '.join(missing) if missing else 'Score কম'}"
        if btc_bearish and sym!="BTC/USDT": debug_msg += " + BTC Bearish"
        return res, debug_msg
    except Exception as e:
        return {"symbol":sym,"score100":0,"score10":0,"grade":"D","label":"Error","emoji":"🔴","entry":0,"sl":0,"tp1":0,"tp2":0,"rsi":0,"vol":0,"funding":0,"pattern":"-","structure":"-","pd":"-","fib":0,"sweep":False,"mitigation":False,"retest":False,"ob":None,"fvg":None,"eq":0,"htf":"-","reasons":[],"passed":0,"missing":[str(e)[:40]],"df":None,"qty":0,"cost":0,"risk_usdt":0,"loss_if_sl":0,"profit_if_tp2":0,"pure":False}, f"Error: {e}"

def execute_buy(s):
    if mode.startswith("📝"):
        if st.session_state.paper_balance < s["cost"]: return None, "Paper Balance কম"
        st.session_state.paper_balance -= s["cost"]
        pos={"symbol":s["symbol"],"entry":s["entry"],"qty":s["qty"],"sl":s["sl"],"tp1":s["tp1"],"tp2":s["tp2"],"cost":s["cost"],"time":datetime.now(timezone.utc).strftime("%H:%M"),"mode":"Paper","tp1_done":False,"status":"OPEN"}
        st.session_state.open_positions.append(pos); return pos, "Paper Buy Done"
    else:
        try:
            order=ex.create_market_buy_order(s["symbol"], s["qty"])
            try: ex.create_order(s["symbol"], "OCO", "sell", s["qty"], s["tp1"], params={"stopPrice": s["sl"], "stopLimitPrice": s["sl"]*0.999})
            except Exception as e: st.warning(f"Buy হয়েছে, SL/TP নিজে বসাও: {e}")
            pos={"symbol":s["symbol"],"entry":s["entry"],"qty":s["qty"],"sl":s["sl"],"tp1":s["tp1"],"tp2":s["tp2"],"cost":s["cost"],"time":datetime.now(timezone.utc).strftime("%H:%M"),"mode":"Real","tp1_done":False,"status":"OPEN","order_id": order.get("id")}
            st.session_state.open_positions.append(pos); return pos, f"Real Buy Done {order.get('id')}"
        except Exception as e: return None, f"Buy Failed: {e}"

# ---------- UI ----------
btc_df=fetch_df("BTC/USDT","1d",300)
btc_bias,_=htf_bias(btc_df) if btc_df is not None else ("UNKNOWN",0)
btc_bearish=btc_bias=="BEARISH"
h_now=datetime.now(timezone.utc).hour
session_name = "London/NY ✅" if 7<=h_now<17 else "Asian/Late NY - Signal কম আসতে পারে, কিন্তু Block না"

# Open Positions
st.subheader(f"💼 Open Positions")
if mode.startswith("📝"): st.metric("Paper Balance", f"{st.session_state.paper_balance:.2f} USDT (শুরু 1000)")
if st.session_state.open_positions:
    st.dataframe(pd.DataFrame([{"Coin":p["symbol"],"Entry":p["entry"],"Qty":p["qty"],"SL":p["sl"],"TP1":p["tp1"],"TP2":p["tp2"],"Status":p["status"]} for p in st.session_state.open_positions]), use_container_width=True, hide_index=True)

d1,d2,d3,d4=st.columns(4)
d1.metric("BTC 1D", btc_bias); d2.metric("Session", session_name); d3.metric("Today Loss", f"{st.session_state.daily_losses} / {MAX_LOSS}"); d4.metric("Status", "🛑 STOP" if BLOCKED else "✅ Allowed")
if BLOCKED: st.error("🛑 DAILY 2 LOSS - আজ আর BUY না। Reset করতে নিচে Reset চাপো।")
if st.button("🔄 Reset Daily Loss (Test এর জন্য)"):
    st.session_state.daily_losses=0; st.session_state.daily_wins=0; st.rerun()
if btc_bearish: st.warning("⚠️ BTC BEARISH - Altcoin Pure হবে না, কিন্তু List-এ দেখাবে।")

c1,c2,c3,c4=st.columns([1,1,1,1])
with c1: entry_tf=st.selectbox("Timeframe", ["5m","15m","1h","4h","1d"], index=1)
with c2: coin_count=st.select_slider("Coins", options=[10,20,50,100], value=20)
with c3: capital=st.number_input("Capital USDT", min_value=10, value=1000, step=100)
with c4: risk_pct=st.slider("Risk %", 0.5, 2.0, 1.0, step=0.5)
show_all=st.checkbox("👁️ Show All Coins - Pure না হলেও সব দেখাও", value=True)
show_debug=st.checkbox("🔍 Debug দেখাও - কেনো বাদ গেলো", value=True)
st.info(f"💰 Capital {capital} · Risk {risk_pct}% = {capital*(risk_pct/100):.2f} USDT / Trade")

if st.button("🔎 SCAN - সব Coin দেখাও", type="primary", use_container_width=True):
    syms=top_coins(100)[:int(coin_count)]
    st.write(f"Scanning {len(syms)} Coins: {', '.join([s.replace('/USDT','') for s in syms[:10]])} ...")
    found=[]; allr=[]; debugs=[]
    from concurrent.futures import ThreadPoolExecutor, as_completed
    bar=st.progress(0); status=st.empty()
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs={pool.submit(analyze_debug, s, entry_tf, float(capital), float(risk_pct), btc_bearish): s for s in syms}
        done=0
        for fut in as_completed(futs):
            sym=futs[fut]; done+=1; bar.progress(done/len(syms)); status.text(f"Scanning {done}/{len(syms)} - {sym}")
            try:
                r, dbg = fut.result()
                allr.append(r); debugs.append(f"{sym}: {dbg}")
                if r["pure"]: found.append(r)
            except Exception as e: debugs.append(f"{sym}: Error {e}")
    status.empty(); bar.empty()
    allr=sorted(allr, key=lambda x: x["score100"], reverse=True)
    found=sorted(found, key=lambda x: x["score100"], reverse=True)
    st.session_state.all_coins=allr; st.session_state.signals=found; st.session_state.debug=debugs
    st.session_state.last_scan=datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    st.success(f"Scan শেষ! Total {len(allr)} টা Coin Check হয়েছে। Pure: {len(found)} টা")

st.caption(f"Last Scan: {st.session_state.last_scan} · TF: {entry_tf}")

# Debug
if show_debug and st.session_state.debug:
    with st.expander("🔍 Debug - কেনো Signal আসেনি / আসছে", expanded=False):
        for d in st.session_state.debug: st.write(d)

# Pure Signals
sigs=st.session_state.signals
if sigs:
    st.success(f"🔥 Pure Signals: {len(sigs)} টা")
else:
    if st.session_state.all_coins:
        st.warning("⚠️ এবারও Pure Signal আসেনি - কারণ মার্কেটে এখন Pure Setup নেই। নিচে All Coins দেখো, কোনটা 7/10-এর কাছে আছে।")

# All Coins List - এবার খালি থাকবে না
if st.session_state.all_coins:
    st.subheader(f"📋 All Coins Ranking - {len(st.session_state.all_coins)} টা (এটাই তোমার List)")
    table=pd.DataFrame([{
        "Rank": f"#{i+1}", "Coin": s["symbol"].replace("/USDT",""), "Score": f"{s['score10']}/10", "Grade": s["grade"],
        "Pure?": "✅ PURE" if s["pure"] else "❌", "Confirm": f"{s['passed']}/10", "Missing": ", ".join(s.get("missing",[])[:3]),
        "Vol": f"{s['vol']}x", "RSI": f"{s['rsi']:.0f}", "Entry": f"{s['entry']:.6g}", "Qty": f"{s['qty']:.4f}", "SL Loss": f"-{s['loss_if_sl']:.2f}", "TP Profit": f"+{s['profit_if_tp2']:.2f}",
    } for i,s in enumerate(st.session_state.all_coins)])
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.divider()
    # Detail - Top 5 দেখাও, যাতে BUY করা যায়
    show_list = st.session_state.all_coins[:10] if show_all else sigs
    st.subheader("📋 Detail - Top 10")
    for i,s in enumerate(show_list):
        with st.expander(f"#{i+1} {s['symbol'].replace('/USDT','')} · {s['score10']}/10 · {s['grade']} {s['label']} {s['emoji']} · {'✅ PURE' if s['pure'] else '⚠️ Not Pure'}", expanded=(i==0)):
            m1,m2,m3,m4=st.columns(4)
            m1.metric("Entry", f"{s['entry']:.6g}"); m2.metric("SL", f"{s['sl']:.6g}"); m3.metric("TP1", f"{s['tp1']:.6g}"); m4.metric("TP2", f"{s['tp2']:.6g}")
            st.success(f"💰 Qty: {s['qty']:.4f} · Cost: {s['cost']:.2f} · Risk: {s['risk_usdt']:.2f} · SL: -{s['loss_if_sl']:.2f} · TP2: +{s['profit_if_tp2']:.2f}")
            st.write(f"**HTF:** {s['htf']} · **Pattern:** {s['pattern']} · **Retest:** {'✅' if s['retest'] else '❌'} · **Funding:** {s['funding']*100:.3f}%")
            st.write(f"**✅ Passed {s['passed']}/10:** {', '.join(s['reasons']) if s['reasons'] else 'নেই'}")
            st.write(f"**❌ Missing:** {', '.join(s.get('missing',[])) if s.get('missing') else 'নেই'}")
            if not s["pure"]:
                st.warning("⚠️ এটা Pure না, তাই BUY চাপলে Risk বেশি। Pure হলে BUY করো, না হলে Watch করো।")
            confirm=st.checkbox(f"Confirm BUY - {s['symbol']}", key=f"confirm_{i}_{s['symbol']}")
            if st.button(f"🟢 BUY {s['symbol']}", key=f"buy_{i}_{s['symbol']}", type="primary", use_container_width=True, disabled=not confirm or BLOCKED):
                pos, msg = execute_buy(s)
                if pos: st.success(f"✅ {msg}")
                else: st.error(msg)
                st.rerun()
            df=s.get("df")
            if df is not None and not df.empty and s["entry"]>0:
                fig=go.Figure([go.Candlestick(x=df["ts"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name=s["symbol"])])
                for y,lbl in [(s["entry"],"Entry"),(s["sl"],"SL"),(s["tp1"],"TP1"),(s["tp2"],"TP2")]:
                    fig.add_hline(y=y, line_dash="dash", annotation_text=lbl)
                if s.get("ob"): fig.add_hrect(y0=s["ob"][0], y1=s["ob"][1], opacity=0.18, annotation_text="OB", line_width=0)
                fig.update_layout(height=320, xaxis_rangeslider_visible=False, margin=dict(l=0,r=0,t=10,b=0))
                st.plotly_chart(fig, use_container_width=True)
else:
    st.info("SCAN চাপো। এবার List খালি থাকবে না - ২০টা Coin-এর Ranking আসবেই।")

st.caption("⚠️ Fixed Version - Session Block তুলে দেওয়া হয়েছে। Signal না আসলে Debug দেখো।")
