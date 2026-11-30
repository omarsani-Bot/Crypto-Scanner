# ===== Crypto Scanner - Semi-Auto v7 =====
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
st.caption("Binance Live · Ultra Pure · Semi-Auto - You Approve, App Executes")

# ---------- BINANCE CONNECTION ----------
# Paper Mode-এ API লাগে না। Real Mode-এ লাগবে।
mode = st.sidebar.selectbox("Mode", ["📝 Paper - Fake Money Test", "🔴 Real - Binance Live (API Needed)"], index=0)
api_key = ""; api_secret = ""
if mode.startswith("🔴"):
    st.sidebar.warning("⚠️ Real Mode - Withdrawal OFF রাখবা, IP Restrict করবা।")
    api_key = st.sidebar.text_input("Binance API Key", type="password")
    api_secret = st.sidebar.text_input("Binance Secret", type="password")
    testnet = st.sidebar.checkbox("Use Binance Testnet (আগে Test করো)", value=True)
    if not api_key or not api_secret:
        st.sidebar.error("API Key / Secret দাও")
else:
    testnet = True
    st.sidebar.info("Paper Mode - Real টাকা কাটবে না। Fake 1000 USDT দিয়ে Test হবে।")

@st.cache_resource
def get_ex(_mode, _key, _sec, _test):
    if _mode.startswith("🔴") and _key:
        ex = ccxt.binance({"apiKey": _key, "secret": _sec, "enableRateLimit": True, "options": {"defaultType": "spot"}})
        if _test: ex.set_sandbox_mode(True)
        return ex
    return ccxt.binance({"enableRateLimit": True, "options": {"defaultType": "spot"}})
ex = get_ex(mode, api_key, api_secret, testnet)

if "signals" not in st.session_state: st.session_state.signals=[]
if "last_scan" not in st.session_state: st.session_state.last_scan="Not scanned"
if "live_prices" not in st.session_state: st.session_state.live_prices={}
if "daily_losses" not in st.session_state: st.session_state.daily_losses=0
if "daily_wins" not in st.session_state: st.session_state.daily_wins=0
if "daily_date" not in st.session_state: st.session_state.daily_date=str(date.today())
if "trade_log" not in st.session_state: st.session_state.trade_log=[]
if "open_positions" not in st.session_state: st.session_state.open_positions=[]
if "paper_balance" not in st.session_state: st.session_state.paper_balance=1000.0
if st.session_state.daily_date != str(date.today()):
    st.session_state.daily_losses=0; st.session_state.daily_wins=0; st.session_state.daily_date=str(date.today()); st.session_state.trade_log=[]

MAX_LOSS=2
BLOCKED = st.session_state.daily_losses >= MAX_LOSS

def grade(s100):
    s=s100/10
    if s>=9: return "A+", "Strong", "🟢"
    if s>=8: return "A", "Very Good", "🟢"
    if s>=7: return "B", "Good", "🟡"
    return "C", "Weak", "🟠"

# ---------- LIVE WS ----------
try: import websocket; HAS_WS=True
except Exception: HAS_WS=False
def binance_ws(symbols):
    if not HAS_WS: return
    streams="/".join([s.replace("/","").lower()+"@ticker" for s in symbols])
    url=f"wss://stream.binance.com:9443/stream?streams={streams}"
    def on_msg(ws, msg):
        try:
            m=json.loads(msg); d=m.get("data",{}); sym=d.get("s","")
            if sym: st.session_state.live_prices[sym.replace("USDT","")+"/USDT"]=float(d.get("c",0))
        except Exception: pass
    try:
        ws=websocket.WebSocketApp(url, on_message=on_msg); ws.run_forever(ping_interval=20)
    except Exception: pass
def start_live(symbols):
    if st.session_state.get("ws_on"): return
    st.session_state.ws_on=True
    threading.Thread(target=binance_ws, args=(symbols,), daemon=True).start()

@st.cache_data(ttl=20, show_spinner=False)
def fetch_df(sym, tf, limit=300):
    try:
        rows=ex.fetch_ohlcv(sym, timeframe=tf, limit=limit)
        if not rows: return None
        df=pd.DataFrame(rows, columns=["ts","open","high","low","close","volume"])
        df["ts"]=pd.to_datetime(df["ts"], unit="ms", utc=True); return df
    except Exception: return None
@st.cache_data(ttl=60, show_spinner=False)
def top_coins(n=100):
    try:
        tks=ex.fetch_tickers(); rows=[]
        for s,t in tks.items():
            if s.endswith("/USDT") and t.get("quoteVolume"):
                if any(x in s for x in ["UP/USDT","DOWN/USDT","BULL","BEAR","USDC","TUSD","DAI","FDUSD","EUR","GBP"]): continue
                rows.append((s, float(t["quoteVolume"])))
        rows.sort(key=lambda x: x[1], reverse=True); return [r[0] for r in rows[:n]]
    except Exception: return ["BTC/USDT","ETH/USDT","SOL/USDT","XRP/USDT","DOGE/USDT","ADA/USDT","AVAX/USDT","LINK/USDT","DOT/USDT","NEAR/USDT","LTC/USDT","ATOM/USDT","APT/USDT","ARB/USDT","OP/USDT","INJ/USDT","SUI/USDT","TAO/USDT","PEPE/USDT","SHIB/USDT"]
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
def get_session():
    h=datetime.now(timezone.utc).hour
    if 7 <= h < 17: return "London / NY ✅", True
    if 0 <= h < 7: return "Asian ❌", False
    return "Late NY ❌", False

def analyze_ultra(sym, tf, capital, risk_pct, btc_bearish, news_block, session_ok):
    if btc_bearish and sym!="BTC/USDT": return None
    if news_block or not session_ok: return None
    try:
        dfs={t: fetch_df(sym, t, 300) for t in ["15m","1h","4h","1d"]}
        df_e=dfs.get(tf) if tf in dfs else fetch_df(sym, tf, 300)
        if df_e is None or len(df_e)<100: return None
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
        if passed<9: return None
        score100=min(100, 60+passed*3+min(10,int(vol*2)))
        if score100<80: return None
        score10=round(score100/10,1); g, lab, em = grade(score100)
        entry=float(row["close"]); atr=float(row["atr"]) if not pd.isna(row["atr"]) else entry*0.01
        sl=entry-1.5*atr; tp1=entry+2*atr; tp2=entry+3*atr
        risk_usdt=capital*(risk_pct/100); qty=risk_usdt/max(entry-sl,1e-12); cost=qty*entry
        if cost>capital*0.95: qty=(capital*0.95)/entry; cost=qty*entry
        return {"symbol":sym,"score100":score100,"score10":score10,"grade":g,"label":lab,"emoji":em,"entry":entry,"sl":sl,"tp1":tp1,"tp2":tp2,"rsi":float(row["rsi"]) if not pd.isna(row["rsi"]) else 0,"vol":round(vol,2),"funding":funding,"pattern":pattern,"structure":"BOS" if bos else "CHoCH","pd":"Discount","fib":round(fib,2),"sweep":swept,"mitigation":mitigation,"retest":retest,"ob":ob,"fvg":fvg,"eq":eq,"htf":f"1D:{b1d} / 4h:{b4h} / 1h:{b1h}","reasons":[k for k,v in conds.items() if v],"passed":passed,"df":df_e,"qty":qty,"cost":cost,"risk_usdt":risk_usdt,"loss_if_sl":(entry-sl)*qty,"profit_if_tp2":(tp2-entry)*qty}
    except Exception: return None

# ---------- SEMI-AUTO EXECUTION ----------
def execute_buy(s, capital, risk_pct):
    # Returns position dict
    if mode.startswith("📝"):
        # Paper - Real টাকা কাটে না
        if st.session_state.paper_balance < s["cost"]:
            return None, "Paper Balance কম"
        st.session_state.paper_balance -= s["cost"]
        pos={"symbol":s["symbol"],"entry":s["entry"],"qty":s["qty"],"sl":s["sl"],"tp1":s["tp1"],"tp2":s["tp2"],"cost":s["cost"],"time":datetime.now(timezone.utc).strftime("%H:%M"),"mode":"Paper","tp1_done":False,"breakeven":False,"status":"OPEN"}
        st.session_state.open_positions.append(pos)
        return pos, "Paper Buy Done"
    else:
        # Real Binance
        try:
            # Market Buy
            order = ex.create_market_buy_order(s["symbol"], s["qty"])
            # OCO - SL + TP একসাথে (Binance Spot OCO)
            try:
                ex.create_order(s["symbol"], "OCO", "sell", s["qty"], s["tp1"], params={"stopPrice": s["sl"], "stopLimitPrice": s["sl"]*0.999})
            except Exception as e:
                st.warning(f"Buy হয়েছে কিন্তু Auto SL/TP বসেনি, নিজে বসাও: {e}")
            pos={"symbol":s["symbol"],"entry":s["entry"],"qty":s["qty"],"sl":s["sl"],"tp1":s["tp1"],"tp2":s["tp2"],"cost":s["cost"],"time":datetime.now(timezone.utc).strftime("%H:%M"),"mode":"Real","tp1_done":False,"breakeven":False,"status":"OPEN","order_id": order.get("id")}
            st.session_state.open_positions.append(pos)
            return pos, f"Real Buy Done - Order {order.get('id')}"
        except Exception as e:
            return None, f"Real Buy Failed: {e}"

def check_positions():
    # Live Price দিয়ে SL/TP Check - Paper-এ Auto Exit, Real-এ Alert
    for pos in st.session_state.open_positions:
        if pos["status"]!="OPEN": continue
        try: live=float(ex.fetch_ticker(pos["symbol"])["last"])
        except Exception: live=pos["entry"]
        pos["live"]=live
        pos["pnl"]=(live-pos["entry"])*pos["qty"]
        # TP1 Hit -> 50% Sell + Breakeven (Paper-এ Auto, Real-এ শুধু দেখায়)
        if not pos["tp1_done"] and live>=pos["tp1"]:
            pos["tp1_done"]=True; pos["breakeven"]=True; pos["sl"]=pos["entry"]
            if pos["mode"]=="Paper":
                profit=(pos["tp1"]-pos["entry"])*(pos["qty"]*0.5)
                st.session_state.paper_balance += pos["qty"]*0.5*pos["tp1"]
                pos["qty"]=pos["qty"]*0.5
                st.success(f"🎯 TP1 Hit {pos['symbol']} - 50% Profit Booked, SL -> Breakeven")
        # SL Hit
        if live<=pos["sl"]:
            pos["status"]="CLOSED SL"
            if pos["mode"]=="Paper": st.session_state.paper_balance += pos["qty"]*live
            st.session_state.daily_losses+=1
        # TP2 Hit
        if live>=pos["tp2"]:
            pos["status"]="CLOSED TP2"
            if pos["mode"]=="Paper": st.session_state.paper_balance += pos["qty"]*live
            st.session_state.daily_wins+=1

# ---------- UI ----------
btc_df=fetch_df("BTC/USDT","1d",300)
btc_bias,_=htf_bias(btc_df) if btc_df is not None else ("UNKNOWN",0)
btc_bearish=btc_bias=="BEARISH"
session_name, session_ok=get_session()

# Open Positions - Semi-Auto Manager
check_positions()
st.subheader(f"💼 Open Positions ({len([p for p in st.session_state.open_positions if p['status']=='OPEN'])} টা)")
if mode.startswith("📝"): st.metric("Paper Balance", f"{st.session_state.paper_balance:.2f} USDT (শুরু 1000)")
if st.session_state.open_positions:
    open_df=pd.DataFrame([{"Coin":p["symbol"],"Entry":f"{p['entry']:.6g}","Live":f"{p.get('live',p['entry']):.6g}","Qty":f"{p['qty']:.4f}","SL":f"{p['sl']:.6g}","TP1":f"{p['tp1']:.6g}","TP2":f"{p['tp2']:.6g}","PnL":f"{p.get('pnl',0):+.2f}","Status":p["status"],"TP1": "✅ Done" if p["tp1_done"] else "⏳ Waiting"} for p in st.session_state.open_positions])
    st.dataframe(open_df, use_container_width=True, hide_index=True)
    for idx,p in enumerate(st.session_state.open_positions):
        if p["status"]=="OPEN":
            c1,c2=st.columns(2)
            with c1:
                if st.button(f"🔴 Close Now - {p['symbol']}", key=f"close_{idx}"):
                    if p["mode"]=="Paper":
                        try: live=float(ex.fetch_ticker(p["symbol"])["last"])
                        except Exception: live=p["entry"]
                        st.session_state.paper_balance += p["qty"]*live
                        if live>p["entry"]: st.session_state.daily_wins+=1
                        else: st.session_state.daily_losses+=1
                    p["status"]="CLOSED Manual"; st.rerun()
else:
    st.caption("কোনো Open Position নেই। নিচের Signal-এ BUY চাপলে এখানে আসবে।")

d1,d2,d3,d4=st.columns(4)
d1.metric("BTC 1D", btc_bias); d2.metric("Session", session_name); d3.metric("Today Loss", f"{st.session_state.daily_losses} / {MAX_LOSS}"); d4.metric("Status", "🛑 STOP" if BLOCKED else "✅ Allowed")
if BLOCKED: st.error("🛑 DAILY 2 LOSS - আজ আর BUY না।")
if btc_bearish: st.warning("⚠️ BTC BEARISH - Altcoin Blocked")
if not session_ok: st.warning(f"⚠️ {session_name}")

c1,c2,c3,c4=st.columns([1,1,1,1])
with c1: entry_tf=st.selectbox("Timeframe", ["5m","15m","1h","4h","1d"], index=1)
with c2: coin_count=st.select_slider("Coins", options=[10,20,50,100], value=20)
with c3: capital=st.number_input("Capital USDT", min_value=10, value=1000, step=100)
with c4: risk_pct=st.slider("Risk %", 0.5, 2.0, 1.0, step=0.5)
news_block=st.checkbox("🚨 News Day - Block", value=False)
st.info(f"💰 Capital {capital} · Risk {risk_pct}% = **{capital*(risk_pct/100):.2f} USDT** / Trade · Semi-Auto - তুমি BUY চাপবা, অ্যাপ বাকিটা করবে")

if BLOCKED:
    st.button("🔎 SCAN ULTRA PURE", type="primary", use_container_width=True, disabled=True)
else:
    if st.button("🔎 SCAN ULTRA PURE", type="primary", use_container_width=True):
        syms=top_coins(100)[:int(coin_count)]; found=[]
        from concurrent.futures import ThreadPoolExecutor, as_completed
        bar=st.progress(0); status=st.empty()
        with ThreadPoolExecutor(max_workers=10) as pool:
            futs={pool.submit(analyze_ultra, s, entry_tf, float(capital), float(risk_pct), btc_bearish, news_block, session_ok): s for s in syms}
            done=0
            for fut in as_completed(futs):
                sym=futs[fut]; done+=1; bar.progress(done/len(syms)); status.text(f"Scanning {done}/{len(syms)} - {sym}")
                try:
                    r=fut.result()
                    if r: found.append(r)
                except Exception: pass
        status.empty(); bar.empty()
        found=sorted(found, key=lambda x: x["score100"], reverse=True)
        st.session_state.signals=found; st.session_state.last_scan=datetime.now(timezone.utc).strftime("%H:%M:%S UTC")

st.caption(f"Last Scan: {st.session_state.last_scan} · Mode: {mode}")
sigs=st.session_state.signals
if not sigs:
    st.info("SCAN চাপো। Signal না আসলে No Trade - এটাই ভালো।")
else:
    st.success(f"🔥 Ultra Pure: {len(sigs)} টা")
    table=pd.DataFrame([{"Rank": f"#{i+1}", "Coin": s["symbol"].replace("/USDT",""), "Score": f"{s['score10']}/10", "Grade": s["grade"], "Confirm": f"{s['passed']}/10", "Vol": f"{s['vol']}x", "Entry": f"{s['entry']:.6g}", "Qty": f"{s['qty']:.4f}", "SL Loss": f"-{s['loss_if_sl']:.2f}", "TP Profit": f"+{s['profit_if_tp2']:.2f}"} for i,s in enumerate(sigs)])
    st.dataframe(table, use_container_width=True, hide_index=True)
    for i,s in enumerate(sigs):
        with st.expander(f"#{i+1} {s['symbol'].replace('/USDT','')} · {s['score10']}/10 · {s['grade']} {s['label']} {s['emoji']}", expanded=(i==0)):
            m1,m2,m3,m4=st.columns(4)
            m1.metric("Entry", f"{s['entry']:.6g}"); m2.metric("SL", f"{s['sl']:.6g}"); m3.metric("TP1", f"{s['tp1']:.6g}"); m4.metric("TP2", f"{s['tp2']:.6g}")
            st.success(f"💰 Qty: **{s['qty']:.4f}** · Cost: {s['cost']:.2f} · Risk: {s['risk_usdt']:.2f} · SL: -{s['loss_if_sl']:.2f} · TP2: +{s['profit_if_tp2']:.2f}")
            st.write(f"**HTF:** {s['htf']} · **Pattern:** {s['pattern']} · **Retest:** {'✅' if s['retest'] else '❌'} · **Funding:** {s['funding']*100:.3f}%")
            st.write(f"**✅ {s['passed']}/10:** {', '.join(s['reasons'])}")
            # ===== SEMI-AUTO BUY BUTTON =====
            st.warning("⚠️ BUY চাপার আগে Candle Close দেখে নাও। BUY চাপলেই Order যাবে।")
            confirm = st.checkbox(f"আমি Confirm করছি - {s['symbol']} BUY করবো", key=f"confirm_{i}_{s['symbol']}")
            if st.button(f"🟢 BUY {s['symbol']} - Semi-Auto", key=f"buy_{i}_{s['symbol']}", type="primary", use_container_width=True, disabled=not confirm or BLOCKED):
                pos, msg = execute_buy(s, float(capital), float(risk_pct))
                if pos: st.success(f"✅ {msg} - Entry {pos['entry']:.6g} · Qty {pos['qty']:.4f} · SL {pos['sl']:.6g} · TP1 {pos['tp1']:.6g} · TP2 {pos['tp2']:.6g}")
                else: st.error(msg)
                st.rerun()
            st.caption("BUY-এর পর: TP1 হিট হলে 50% Auto Profit + SL -> Breakeven। SL/TP হিট হলে Auto Close।")
            df=s.get("df")
            if df is not None and not df.empty:
                fig=go.Figure([go.Candlestick(x=df["ts"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name=s["symbol"])])
                for y,lbl in [(s["entry"],"Entry"),(s["sl"],"SL"),(s["tp1"],"TP1"),(s["tp2"],"TP2")]:
                    fig.add_hline(y=y, line_dash="dash", annotation_text=lbl)
                if s.get("ob"): fig.add_hrect(y0=s["ob"][0], y1=s["ob"][1], opacity=0.18, annotation_text="OB", line_width=0)
                fig.update_layout(height=320, xaxis_rangeslider_visible=False, margin=dict(l=0,r=0,t=10,b=0))
                st.plotly_chart(fig, use_container_width=True)
    if st.session_state.trade_log:
        st.dataframe(pd.DataFrame(st.session_state.trade_log), use_container_width=True, hide_index=True)

st.caption("⚠️ Semi-Auto - তুমি Approve করবা, অ্যাপ Execute করবে। Real Mode-এ Testnet দিয়ে আগে Test করো। 1% Risk Only.")
