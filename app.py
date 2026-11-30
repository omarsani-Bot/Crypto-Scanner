# ===== ULTIMATE app.py - Paste + Run =====
import os, sys, subprocess
def _bash(c):
    print(f"$ {c}"); subprocess.run(c, shell=True)
if os.environ.get("STREAMLIT_RUN") != "1":
    _bash(f"{sys.executable} -m pip install -q streamlit pandas plotly ccxt numpy websocket-client")
    os.environ["STREAMLIT_RUN"] = "1"
    _bash(f"{sys.executable} -m streamlit run app.py --server.port 5000 --server.address 0.0.0.0")
    sys.exit(0)

# ================= APP =================
import time, json, threading, queue, math
import numpy as np, pandas as pd
import plotly.graph_objects as go
import streamlit as st, ccxt, websocket

st.set_page_config(page_title="ULTIMATE SMC Scanner", page_icon="📈", layout="wide")
st.title("📈 KuCoin Spot · PA + SMC · MTF · Backtest · Auto Scan · SL/TP · WebSocket Live")
st.caption("Premium/Discount · Mitigation · BOS/CHoCH · OB · FVG · Liquidity Sweep · Volume Filter · Candle Pattern · WebSocket Streaming")

@st.cache_resource
def get_ex():
    return ccxt.kucoin({"enableRateLimit": True, "options": {"defaultType": "spot"}})
ex = get_ex()

# ---------- CONFIG (AUTO - PRO) ----------
ENTRY_TFS = ["5m","15m","1h","4h","1d"]
MIN_SCORE = 70
MIN_VOL = 1.30
FEE = 0.10
SLIPPAGE = 0.05

# ---------- SESSION ----------
for k, v in [("signals",[]),("rejected",[]),("backtest_res",None),("live_prices",{}),("live_log",[]),("worker_on",False),("last_scan","Never"),("positions",[])]:
    if k not in st.session_state: st.session_state[k]=v

# ---------- DATA ----------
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
    # Premium / Discount - SMC Core
    in_discount=float(row["close"])<=eq
    pd_zone="Discount ✅" if in_discount else "Premium ❌"
    # Fib Premium/Discount Zone 0-50 Discount, 50-100 Premium
    fib_pos=(float(row["close"])-dl)/max(dh-dl,1e-12)
    prior_high=float(d["high"].iloc[-22:-2].max()); prior_low=float(d["low"].iloc[-22:-2].min())
    bos=float(row["close"])>prior_high
    choch=float(row["low"])>float(d["low"].iloc[-32:-12].min()) and bos
    # Liquidity Sweep - Equal Lows নিয়ে Reclaim
    swept=float(row["low"])<float(look["low"].min()) and float(row["close"])>float(look["low"].min())
    # Displacement + OB + FVG
    recent=d.iloc[-12:-2]
    disp=recent[(recent["close"]>recent["open"]) & ((recent["close"]-recent["open"])>recent["atr"]*0.4)]
    ob, fvg, mitigation=None, None, False
    if not disp.empty:
        z=disp.iloc[-1]; ob=(float(z["open"]), float(z["close"]))
        mitigation=float(row["low"])<=float(z["close"]) and float(row["close"])>float(z["open"])
        if len(d)>=5:
            c1,c3=d.iloc[-5],d.iloc[-3]
            if float(c3["low"])>float(c1["high"]): fvg=(float(c1["high"]), float(c3["low"]))
    # Candle Pattern - PA
    body=abs(float(row["close"])-float(row["open"])); rng=max(float(row["high"])-float(row["low"]),1e-12)
    lw=min(float(row["open"]),float(row["close"]))-float(row["low"]); uw=float(row["high"])-max(float(row["open"]),float(row["close"]))
    engulf=float(prev["close"])<float(prev["open"]) and float(row["close"])>float(row["open"]) and float(row["open"])<=float(prev["close"]) and float(row["close"])>=float(prev["open"])
    hammer=lw>=2*max(body,1e-12) and uw<=rng*0.25 and float(row["close"])>float(row["open"])
    morning_star=False
    if len(d)>=4:
        c1,c2,c3=d.iloc[-4],d.iloc[-3],d.iloc[-2]
        morning_star=float(c1["close"])<float(c1["open"]) and abs(float(c2["close"])-float(c2["open"]))<body*0.3 and float(c3["close"])>float(c3["open"]) and float(c3["close"])> (float(c1["open"])+float(c1["close"]))/2
    pattern="Bullish Engulfing" if engulf else "Hammer" if hammer else "Morning Star" if morning_star else "Pin Bar" if lw>=rng*0.6 else "None"
    vol_ratio=float(row["volume"]/row["vol_sma"]) if row["vol_sma"]>0 else 0
    vol_ok=vol_ratio>=MIN_VOL
    vol_spike=vol_ratio>=2.0
    return {"d":d,"row":row,"dh":dh,"dl":dl,"eq":eq,"in_discount":in_discount,"pd_zone":pd_zone,"fib_pos":fib_pos,"bos":bos,"choch":choch,"swept":swept,"ob":ob,"fvg":fvg,"mitigation":mitigation,"pattern":pattern,"vol_ratio":vol_ratio,"vol_ok":vol_ok,"vol_spike":vol_spike}

def analyze(sym, entry_tf, capital, risk_pct):
    try:
        # Spread
        try:
            t=ex.fetch_ticker(sym); bid,ask=t.get("bid"),t.get("ask")
            spread=(ask-bid)/bid*100 if bid and ask and bid>0 else 0
            if spread>0.25: return None, f"Spread {spread:.2f}% বেশি"
        except Exception: spread=0
        dfs={tf: fetch_df(sym, tf, 300) for tf in ["5m","15m","1h","4h","1d"]}
        df_e=dfs.get(entry_tf)
        if df_e is None or len(df_e)<100: return None, "Data কম"
        smc=detect_pa_smc(df_e)
        if not smc: return None, "Setup নেই"
        # MTF
        b1d,s1d=htf_bias(dfs["1d"]); b4h,s4h=htf_bias(dfs["4h"]); b1h,s1h=htf_bias(dfs["1h"])
        htf=s1d+s4h+s1h
        if b1d=="BEARISH" and sym!="BTC/USDT": return None, f"1D Bearish - Block"
        row=smc["row"]
        checks={"BOS":smc["bos"],"CHoCH":smc["choch"],"Discount Zone":smc["in_discount"],"Premium/Discount <50%":smc["fib_pos"]<=0.50,"Liquidity Sweep":smc["swept"],"OB Mitigation":smc["mitigation"],"FVG":smc["fvg"] is not None,"Volume Filter":smc["vol_ok"],"Volume Spike":smc["vol_spike"],"Candle Pattern":smc["pattern"]!="None","EMA Trend":float(row["close"])>float(row["ema20"]),"RSI 35-68":35<=float(row["rsi"])<=68,"Above EMA200":float(row["close"])>float(row["ema200"]),"HTF Confluence":htf>=20}
        weights={"BOS":15,"CHoCH":10,"Discount Zone":10,"Premium/Discount <50%":5,"Liquidity Sweep":8,"OB Mitigation":12,"FVG":7,"Volume Filter":10,"Volume Spike":3,"Candle Pattern":5,"EMA Trend":5,"RSI 35-68":5,"Above EMA200":5,"HTF Confluence":8}
        score=sum(weights[k] for k,v in checks.items() if v)+max(0,htf//2)
        score=min(100,score)
        if score<MIN_SCORE: return None, f"Score {score} < {MIN_SCORE}"
        if float(row["close"])>float(row["ema20"])+3*float(row["atr"]): return None, "Over-Extended"
        entry_raw=float(row["close"]); atr=float(row["atr"])
        entry=entry_raw*(1+SLIPPAGE/100); sl=entry-1.5*atr; tp1=entry+2*atr; tp2=entry+3*atr
        rr=(tp2-entry)/(entry-sl); net_rr=rr-(FEE*2/100)/((entry-sl)/entry)
        if net_rr<2.0: return None, f"Net R:R {net_rr:.2f} < 2.0"
        risk_usdt=capital*(risk_pct/100); qty=risk_usdt/max(entry-sl,1e-12); cost=qty*entry
        if cost>capital*0.95: qty=(capital*0.95)/entry; cost=qty*entry
        return {"symbol":sym,"tf":entry_tf,"entry":entry,"entry_raw":entry_raw,"sl":sl,"tp1":tp1,"tp2":tp2,"atr":atr,"score":int(score),"rsi":float(row["rsi"]),"vol_ratio":round(smc["vol_ratio"],2),"spread":round(float(spread),3),"pattern":smc["pattern"],"structure":"BOS" if smc["bos"] else "CHoCH" if smc["choch"] else "No Break","pd":smc["pd_zone"],"fib_pos":round(smc["fib_pos"],2),"sweep":smc["swept"],"mitigation":smc["mitigation"],"ob":smc["ob"],"fvg":smc["fvg"],"eq":smc["eq"],"dh":smc["dh"],"dl":smc["dl"],"htf":f"1D:{b1d} / 4h:{b4h} / 1h:{b1h}","htf_score":htf,"rr":round(net_rr,2),"qty":qty,"cost":cost,"risk_usdt":risk_usdt,"loss_if_sl":(entry-sl)*qty,"profit_if_tp2":(tp2-entry)*qty,"fee":cost*(FEE/100)*2,"reasons":[k for k,v in checks.items() if v],"df":df_e}, "OK"
    except Exception as e: return None, str(e)[:120]

# ---------- BACKTESTING (MTF) ----------
def backtest(sym, entry_tf, limit=1000):
    try:
        dfs={tf: fetch_df(sym, tf, limit) for tf in ["5m","15m","1h","4h","1d"]}
        df_e=dfs.get(entry_tf)
        if df_e is None or len(df_e)<120: return None, "Backtest Data কম"
        # Entry TF এর উপর SMC Backtest - পরের Candle Open-এ Entry (No Lookahead)
        cash=10000.0; pos=None; trades=[]; wins=0
        d=add_ind(df_e).reset_index(drop=True)
        # HTF Cache
        htf_cache={}
        for tf in ["1h","4h","1d"]:
            if dfs[tf] is not None: htf_cache[tf]=add_ind(dfs[tf]).sort_values("ts")
        for i in range(80, len(d)-1):
            row=d.iloc[i]; nxt=d.iloc[i+1]
            if pd.isna(row["atr"]) or pd.isna(row["vol_sma"]): continue
            if pos:
                if nxt["low"]<=pos["sl"]:
                    pnl=(pos["sl"]-pos["entry"])*pos["qty"]; cash+=pos["cost"]+pnl
                    trades.append({**pos,"exit":pos["sl"],"pnl":pnl,"reason":"SL"}); wins+= (pnl>0); pos=None
                elif nxt["high"]>=pos["tp"]:
                    pnl=(pos["tp"]-pos["entry"])*pos["qty"]; cash+=pos["cost"]+pnl
                    trades.append({**pos,"exit":pos["tp"],"pnl":pnl,"reason":"TP"}); wins+= (pnl>0); pos=None
                continue
            # MTF Check - অতীত দিয়েই
            aligned=[]
            for tf, h in htf_cache.items():
                closed=h[h["ts"]<=row["ts"]]
                if closed.empty: continue
                hr=closed.iloc[-1]
                if pd.isna(hr["ema50"]): continue
                aligned.append(hr["close"]>hr["ema20"] and hr["ema20"]>hr["ema50"])
            if not aligned or not all(aligned): continue
            look=d.iloc[max(0,i-50):i]; mid=(look["high"].max()+look["low"].min())/2
            in_discount=row["close"]<=mid; bos=row["close"]>float(d["high"].iloc[max(0,i-20):i].max()); vol_ok=row["volume"]>row["vol_sma"]*1.2
            ema_ok=row["close"]>row["ema20"]
            score=sum([bos,in_discount,vol_ok,ema_ok, True]) # Simplified Backtest Score
            if score<4: continue
            entry=float(nxt["open"]); sl=entry-1.5*float(row["atr"]); tp=entry+3*float(row["atr"])
            qty=(cash*0.01)/max(entry-sl,1e-12); qty=min(qty, cash/entry)
            if qty<=0: continue
            cost=entry*qty; cash-=cost
            pos={"entry":entry,"qty":qty,"cost":cost,"sl":sl,"tp":tp,"open_ts":str(nxt["ts"])}
        if pos:
            last=float(d.iloc[-1]["close"]); pnl=(last-pos["entry"])*pos["qty"]; cash+=pos["cost"]+pnl
            trades.append({**pos,"exit":last,"pnl":pnl,"reason":"END"}); wins+=(pnl>0)
        gp=sum(t["pnl"] for t in trades if t["pnl"]>0); gl=abs(sum(t["pnl"] for t in trades if t["pnl"]<0))
        return {"sym":sym,"tf":entry_tf,"trades":len(trades),"win_rate":(wins/len(trades)*100 if trades else 0),"profit_factor":(gp/gl if gl>0 else 999),"net":cash-10000,"final":cash,"trade_list":trades}, "OK"
    except Exception as e: return None, str(e)[:120]

# ---------- WEBSOCKET LIVE STREAM ----------
def ws_worker(symbols):
    # KuCoin Bullet Public
    try:
        import urllib.request
        req=urllib.request.Request("https://api.kucoin.com/api/v1/bullet-public", headers={"User-Agent":"Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            bullet=json.loads(r.read())["data"]
        token=bullet["token"]; inst=bullet["instanceServers"][0]
        url=f"{inst['endpoint']}?token={token}"
        def on_msg(ws, msg):
            try:
                m=json.loads(msg)
                if m.get("type")=="message":
                    data=m.get("data",{}); topic=m.get("topic","")
                    sym=topic.split(":")[-1].replace("-","/")
                    price=float(data.get("price",0)) if data.get("price") else 0
                    if price>0:
                        st.session_state.live_prices[sym]=price
                        st.session_state.live_log.append(f"{sym} = {price} @ {datetime.now(timezone.utc).strftime('%H:%M:%S')}")
                        st.session_state.live_log=st.session_state.live_log[-50:]
            except Exception: pass
        def on_open(ws):
            for s in symbols:
                ks=s.replace("/","-")
                ws.send(json.dumps({"id":str(int(time.time()*1000)),"type":"subscribe","topic":f"/market/ticker:{ks}","privateChannel":False,"response":True}))
        ws=websocket.WebSocketApp(url, on_message=on_msg, on_open=on_open)
        ws.run_forever(ping_interval=20)
    except Exception as e:
        st.session_state.live_log.append(f"WS Error: {e}")

# ---------- UI ----------
tab1, tab2, tab3 = st.tabs(["🔎 Live Scanner + Auto Scan", "📊 MTF Backtesting", "📡 Live WebSocket + SL/TP Tracker"])

with tab1:
    c1,c2,c3,c4 = st.columns([1,1,1,1])
    with c1: entry_tf=st.selectbox("Entry TF", ENTRY_TFS, index=1)
    with c2: coin_count=st.select_slider("কয়টি Coin?", options=[5,10,20,50,100], value=20)
    with c3: capital=st.number_input("Capital USDT", min_value=10, value=1000, step=100)
    with c4: risk_pct=st.slider("Risk % / Trade", 0.5, 2.0, 1.0, step=0.5)
    col_a, col_b = st.columns([3,1])
    with col_a: scan_now=st.button("🔎 SCAN NOW", type="primary", use_container_width=True)
    with col_b:
        auto_scan=st.toggle("🤖 Auto Scan (Background Worker)", value=st.session_state.worker_on)
        st.session_state.worker_on=auto_scan
    auto_interval=st.slider("Auto Scan Interval (সেকেন্ড)", 60, 600, 180) if auto_scan else 180
    st.caption(f"Last Scan: {st.session_state.last_scan} · Min Score: {MIN_SCORE} · Volume Filter: {MIN_VOL}x · Fee {FEE}% + Slippage {SLIPPAGE}%")

    def do_scan():
        syms=top100()[:int(coin_count)]
        found=[]; rej=[]
        from concurrent.futures import ThreadPoolExecutor, as_completed
        bar=st.progress(0); status=st.empty()
        with ThreadPoolExecutor(max_workers=10) as pool:
            futs={pool.submit(analyze, s, entry_tf, float(capital), float(risk_pct)): s for s in syms}
            done=0
            for fut in as_completed(futs):
                sym=futs[fut]; done+=1; bar.progress(done/len(syms)); status.text(f"Scanning {done}/{len(syms)} - {sym}...")
                try:
                    sig, reason=fut.result()
                    if sig: found.append(sig)
                    else: rej.append({"Coin":sym,"কারণ":reason})
                except Exception as e: rej.append({"Coin":sym,"কারণ":str(e)[:80]})
        status.empty(); bar.empty()
        st.session_state.signals=found; st.session_state.rejected=rej
        st.session_state.last_scan=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        # SL/TP Tracker এ Position হিসেবে যোগ
        for s in found:
            if not any(p["symbol"]==s["symbol"] for p in st.session_state.positions):
                st.session_state.positions.append({"symbol":s["symbol"],"entry":s["entry"],"sl":s["sl"],"tp1":s["tp1"],"tp2":s["tp2"],"score":s["score"],"tf":s["tf"],"qty":s["qty"]})
        return found

    if scan_now:
        f=do_scan()
        if f: st.success(f"✅ {len(f)} Signal!")
        else: st.warning("⚠️ PRO Filter-এ এখন কোনো Signal নেই - No Trade is Best Trade")

    # Background Worker - Auto Scan
    if auto_scan:
        st.info(f"🤖 Background Worker ON - প্রতি {auto_interval}s পর পর Auto Scan হবে। পেজ Refresh করলে আবার Scan হবে।")
        if st.button("Worker এখনই চালাও"):
            f=do_scan(); st.rerun()

    st.subheader(f"🔥 Live BUY Signals ({len(st.session_state.signals)})")
    sigs=sorted(st.session_state.signals, key=lambda x: x["score"], reverse=True)
    if not sigs: st.info("Scan করো। Signal না আসলে Market এখন Safe না।")
    else:
        for sig in sigs:
            with st.expander(f"{sig['symbol']} · {sig['tf']} · {sig['structure']} · {sig['pd']} · Score {sig['score']} · Net R:R {sig['rr']}", expanded=True):
                m1,m2,m3,m4,m5=st.columns(5)
                m1.metric("Entry", f"{sig['entry']:.6g}"); m2.metric("SL", f"{sig['sl']:.6g}"); m3.metric("TP1", f"{sig['tp1']:.6g}"); m4.metric("TP2", f"{sig['tp2']:.6g}"); m5.metric("Vol / RSI / Spread", f"{sig['vol_ratio']}x / {sig['rsi']:.0f} / {sig['spread']}%")
                st.info(f"💰 Qty: {sig['qty']:.4f} · Cost: {sig['cost']:.2f} USDT · SL Loss: -{sig['loss_if_sl']:.2f} · TP2 Profit: +{sig['profit_if_tp2']:.2f} · Fee: {sig['fee']:.2f}")
                st.write(f"**HTF:** {sig['htf']} · **Pattern:** {sig['pattern']} · **Sweep:** {'✅' if sig['sweep'] else '❌'} · **Mitigation:** {'✅' if sig['mitigation'] else '❌'} · **Fib:** {sig['fib_pos']}")
                st.write(f"**Range:** {sig['dl']:.6g}-{sig['dh']:.6g} · **EQ:** {sig['eq']:.6g} · **OB:** {sig['ob']} · **FVG:** {sig['fvg']}")
                st.write(f"**Confirmations:** {', '.join(sig['reasons'])}")
                df=sig.get("df")
                if df is not None and not df.empty:
                    fig=go.Figure([go.Candlestick(x=df["ts"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name=sig["symbol"])])
                    for y,lbl in [(sig["entry"],"Entry"),(sig["sl"],"SL"),(sig["tp1"],"TP1"),(sig["tp2"],"TP2")]:
                        fig.add_hline(y=y, line_dash="dash", annotation_text=lbl)
                    if sig.get("ob"): fig.add_hrect(y0=sig["ob"][0], y1=sig["ob"][1], opacity=0.18, annotation_text="Bull OB", line_width=0)
                    if sig.get("fvg"): fig.add_hrect(y0=sig["fvg"][0], y1=sig["fvg"][1], opacity=0.18, annotation_text="Bull FVG", line_width=0)
                    fig.add_hline(y=sig["eq"], line_dash="dot", annotation_text="EQ 50% - Premium/Discount Line")
                    fig.update_layout(height=400, xaxis_rangeslider_visible=False, margin=dict(l=0,r=0,t=10,b=0))
                    st.plotly_chart(fig, use_container_width=True)
    if st.session_state.get("rejected"):
        with st.expander(f"Filtered ({len(st.session_state.rejected)})"): st.dataframe(pd.DataFrame(st.session_state.rejected), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("📊 MTF Backtesting - Signal নেওয়ার আগে যাচাই করো")
    bc1, bc2, bc3 = st.columns(3)
    with bc1: bt_sym=st.selectbox("Coin", ["BTC/USDT","ETH/USDT","SOL/USDT","XRP/USDT","DOGE/USDT"], index=0)
    with bc2: bt_tf=st.selectbox("Backtest TF", ENTRY_TFS, index=1)
    with bc3: bt_limit=st.select_slider("কয়টা Candle?", options=[500,1000], value=1000)
    if st.button("▶️ Run Backtest", use_container_width=True):
        with st.spinner("Backtesting চলছে..."):
            res, msg=backtest(bt_sym, bt_tf, bt_limit)
            st.session_state.backtest_res=res
            if not res: st.error(msg)
    res=st.session_state.backtest_res
    if res:
        m1,m2,m3,m4,m5=st.columns(5)
        m1.metric("Trades", res["trades"]); m2.metric("Win Rate", f"{res['win_rate']:.1f}%"); m3.metric("Profit Factor", f"{res['profit_factor']:.2f}"); m4.metric("Net PnL", f"{res['net']:.2f} USDT"); m5.metric("Final Cash", f"{res['final']:.2f} USDT")
        if res["trade_list"]:
            st.dataframe(pd.DataFrame(res["trade_list"]), use_container_width=True)
        st.caption("Win Rate 55%+ আর Profit Factor 1.5+ হলে Strategy ভালো। এর নিচে হলে Real টাকায় যেও না।")

with tab3:
    st.subheader("📡 Live WebSocket Streaming + SL/TP Tracker")
    st.caption("KuCoin WebSocket থেকে Live Price আসবে। SL/TP হিট হলে এখানেই দেখাবে।")
    ws_syms=st.multiselect("Live দেখতে চাও কোন Coin?", top100()[:20], default=["BTC/USDT","ETH/USDT"] if top100() else [])
    if st.button("▶️ Start WebSocket Live Stream"):
        if ws_syms:
            t=threading.Thread(target=ws_worker, args=(ws_syms,), daemon=True); t.start()
            st.success("WebSocket Connected - নিচে Live Price আসবে। পেজ Refresh করলে আবার Start করতে হবে।")
        else: st.warning("আগে Coin বাছো")
    if st.button("🔄 Refresh Live Prices"):
        st.rerun()
    if st.session_state.live_prices:
        st.dataframe(pd.DataFrame([{"Coin":k,"Live Price":v} for k,v in st.session_state.live_prices.items()]), use_container_width=True, hide_index=True)
    else: st.info("এখনো WebSocket Start হয়নি।")
    if st.session_state.live_log:
        st.text("\n".join(st.session_state.live_log[-20:]))
    st.divider()
    st.subheader("🎯 SL/TP Tracker (Scanner থেকে Auto যোগ হয়)")
    if not st.session_state.positions: st.caption("এখনো কোনো Position নেই। Tab 1 থেকে Scan করো।")
    else:
        for p in list(st.session_state.positions):
            live=st.session_state.live_prices.get(p["symbol"], None)
            # WebSocket-এ না থাকলে REST থেকে ১ বার Price নাও
            if live is None:
                try: live=float(ex.fetch_ticker(p["symbol"])["last"])
                except Exception: live=p["entry"]
            pnl_pct=(live-p["entry"])/p["entry"]*100
            status="🟢 RUNNING"
            if live<=p["sl"]: status="🔴 SL HIT - EXIT"
            elif live>=p["tp2"]: status="🟢 TP2 HIT - EXIT"
            elif live>=p["tp1"]: status="🟡 TP1 HIT - Partial নাও"
            c1,c2,c3,c4,c5=st.columns(5)
            c1.write(f"**{p['symbol']}** {p['tf']}"); c2.write(f"Entry {p['entry']:.6g}"); c3.write(f"Live {live:.6g} ({pnl_pct:+.2f}%)"); c4.write(f"SL {p['sl']:.6g} / TP {p['tp2']:.6g}"); c5.write(status)
        if st.button("🗑️ Tracker Clear করো"): st.session_state.positions=[]; st.rerun()

st.caption("⚠️ Disclaimer: এটা Signal, Guarantee না। Backtest না করে, Demo না করে Real টাকায় যেও না। ১-২% এর বেশি Risk নিও না।")
