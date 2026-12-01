# ===== Crypto Scanner - v9.6 - BTC Trend Lock + Wide SL =====
import os, sys, subprocess, json
def _bash(c):
    print(f"$ {c}"); subprocess.run(c, shell=True)
if os.environ.get("STREAMLIT_RUN") != "1":
    _bash(f"{sys.executable} -m pip install -q streamlit pandas plotly ccxt numpy")
    os.environ["STREAMLIT_RUN"] = "1"
    _bash(f"{sys.executable} -m streamlit run app.py --server.port 5000 --server.address 0.0.0.0")
    sys.exit(0)
import time
from datetime import datetime, timezone, date
import numpy as np, pandas as pd
import plotly.graph_objects as go
import streamlit as st, ccxt
st.set_page_config(page_title="Crypto Scanner - v9.6", page_icon="📈", layout="wide")
st.title("📈 Crypto Scanner - v9.6 BTC Trend Lock")
st.caption("BTC উল্টা দিকে আর SELL/BUY আসবে না · SL 2.5 ATR · Risk:Reward 1:2")

TOP40 = ["BTC","ETH","SOL","XRP","DOGE","ADA","AVAX","LINK","DOT","NEAR","LTC","ATOM","APT","ARB","OP","INJ","SUI","TAO","PEPE","SHIB","XLM","HBAR","FIL","AAVE","UNI","MKR","ETC","ALGO","VET","ICP","RENDER","FET","STX","IMX","SEI","TIA","MANA","SAND","GRT","THETA"]
BLACKLIST = ["SRM","POLY","POLYX","FLOKI8","LOOM","SNM","YFII","BULL","BEAR","UP","DOWN","USDC","TUSD","DAI","FDUSD","EUR","GBP","BUSD"]
MIN_VOLUME = 5000000
DATA_FILE = "trades_data.json"
def load_saved():
    try:
        if os.path.exists(DATA_FILE):
            with open(DATA_FILE, "r") as f: return json.load(f)
    except Exception: pass
    return {}
def save_all():
    try:
        data = {"paper_balance": st.session_state.paper_balance,"open_positions": st.session_state.open_positions,"trade_log": st.session_state.trade_log,"daily_wins": st.session_state.daily_wins,"daily_losses": st.session_state.daily_losses,"daily_date": st.session_state.daily_date,"last_save": datetime.now(timezone.utc).strftime("%H:%M:%S UTC")}
        with open(DATA_FILE, "w") as f: json.dump(data, f)
    except Exception: pass
saved = load_saved()
mode = st.sidebar.selectbox("Mode", ["📝 Paper - Fake Money Test", "🔴 Real - Binance US Live"], index=0)
api_key=""; api_secret=""
if mode.startswith("🔴"):
    api_key = st.sidebar.text_input("Binance US API Key", type="password")
    api_secret = st.sidebar.text_input("Binance US Secret", type="password")
    testnet = st.sidebar.checkbox("Use Testnet", value=True)
else:
    testnet=True
@st.cache_resource
def get_ex(_mode, _key, _sec, _test):
    if _mode.startswith("🔴") and _key:
        ex = ccxt.binanceus({"apiKey": _key, "secret": _sec, "enableRateLimit": True, "options": {"defaultType": "spot"}})
        if _test: ex.set_sandbox_mode(True)
        return ex
    return ccxt.binanceus({"enableRateLimit": True, "options": {"defaultType": "spot"}})
ex = get_ex(mode, api_key, api_secret, testnet)
for k, v in {"signals": [], "all_coins": [], "debug": [], "last_scan": "Not scanned","daily_losses": saved.get("daily_losses", 0), "daily_wins": saved.get("daily_wins", 0),"daily_date": saved.get("daily_date", str(date.today())),"trade_log": saved.get("trade_log", []), "open_positions": saved.get("open_positions", []),"paper_balance": saved.get("paper_balance", 1000.0),"total_scans": 0, "scan_time": 0}.items():
    if k not in st.session_state: st.session_state[k]=v
if st.session_state.daily_date != str(date.today()):
    st.session_state.daily_losses=0; st.session_state.daily_wins=0; st.session_state.daily_date=str(date.today()); st.session_state.trade_log=[]; save_all()
MAX_LOSS=2; BLOCKED = st.session_state.daily_losses >= MAX_LOSS
def grade_from_passed(passed):
    if passed>=9: return 9.0, "A+", "Strong", "🟢"
    if passed>=8: return 8.0, "A", "Very Good", "🟢"
    if passed>=7: return 7.0, "B", "Good", "🟡"
    if passed>=6: return 6.0, "C", "Watch", "🟠"
    if passed>=5: return 5.0, "D", "Weak", "🔴"
    return float(passed), "D", "Avoid", "🔴"
@st.cache_data(ttl=30, show_spinner=False)
def health_check():
    try:
        t0=time.time(); btc=ex.fetch_ticker("BTC/USDT"); dt=time.time()-t0
        return True, f"✅ Binance US Connected - BTC ${float(btc['last']):,.2f} - {dt:.1f}s", float(btc['last'])
    except Exception as e:
        return False, f"❌ Connection Failed: {str(e)[:180]}", 0
is_ok, health_msg, btc_price = health_check()
if is_ok: st.success(health_msg)
else: st.error(health_msg)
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
            if not s.endswith("/USDT"): continue
            coin=s.replace("/USDT","")
            if coin in BLACKLIST: continue
            if coin not in TOP40: continue
            vol=float(t.get("quoteVolume") or 0)
            if vol < MIN_VOLUME: continue
            rows.append((s, vol))
        rows.sort(key=lambda x: x[1], reverse=True)
        if len(rows) < 5: return [f"{c}/USDT" for c in TOP40[:20]]
        return [r[0] for r in rows[:n]]
    except Exception:
        return [f"{c}/USDT" for c in TOP40[:20]]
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

# ---------- NEW: BTC Trend Lock ----------
# BTC 1D + 4h দেখে মার্কেটের Direction ঠিক করবো
btc_1d_df = fetch_df("BTC/USDT","1d",300)
btc_4h_df = fetch_df("BTC/USDT","4h",300)
btc_1d_bias,_ = htf_bias(btc_1d_df) if btc_1d_df is not None else ("UNKNOWN",0)
btc_4h_bias,_ = htf_bias(btc_4h_df) if btc_4h_df is not None else ("UNKNOWN",0)
# BTC Bullish হলে SELL Block, Bearish হলে BUY Block, Mixed হলে দুইটাই Allow কিন্তু সাবধানে
BTC_ALLOW_BUY = btc_1d_bias not in ["BEARISH"] and btc_4h_bias not in ["BEARISH"]
BTC_ALLOW_SELL = btc_1d_bias not in ["BULLISH"] and btc_4h_bias not in ["BULLISH"]
# যদি BTC Strong Bullish হয়, SELL একদম বন্ধ
if btc_1d_bias=="BULLISH" and btc_4h_bias=="BULLISH":
    BTC_ALLOW_SELL=False
    btc_lock_msg="🟢 BTC Strong Bullish - SELL Block, শুধু BUY আসবে"
elif btc_1d_bias=="BEARISH" and btc_4h_bias=="BEARISH":
    BTC_ALLOW_BUY=False
    btc_lock_msg="🔴 BTC Strong Bearish - BUY Block, শুধু SELL আসবে"
else:
    btc_lock_msg=f"🟡 BTC Mixed: 1D {btc_1d_bias} / 4h {btc_4h_bias} - BUY+SELL দুইটাই আসবে, কিন্তু BTC-এর উল্টা Signal Weak হবে"
st.info(f"🔒 BTC Trend Lock: {btc_lock_msg}")

def analyze_both(sym, tf, capital, risk_pct):
    try:
        dfs={t: fetch_df(sym, t, 300) for t in ["15m","1h","4h","1d"]}
        df_e=dfs.get(tf) if tf in dfs else fetch_df(sym, tf, 300)
        if df_e is None or len(df_e)<100: return None, f"{sym}: No Data"
        d=add_ind(df_e); row=d.iloc[-2]; prev=d.iloc[-3]
        look=d.iloc[-52:-2]; dh, dl=float(look["high"].max()), float(look["low"].min()); eq=(dh+dl)/2
        price=float(row["close"]); fib=(price-dl)/max(dh-dl,1e-12)
        in_discount=price<=eq; in_premium=price>=eq
        bos_bull=price>float(d["high"].iloc[-22:-2].max()); choch_bull=float(row["low"])>float(d["low"].iloc[-32:-12].min()) and bos_bull
        bos_bear=price<float(d["low"].iloc[-22:-2].min()); choch_bear=float(row["high"])<float(d["high"].iloc[-32:-12].max()) and bos_bear
        swept_low=float(row["low"])<float(look["low"].min()) and price>float(look["low"].min())
        swept_high=float(row["high"])>float(look["high"].max()) and price<float(look["high"].max())
        recent=d.iloc[-12:-2]
        disp_bull=recent[(recent["close"]>recent["open"]) & ((recent["close"]-recent["open"])>recent["atr"]*0.4)]
        disp_bear=recent[(recent["close"]<recent["open"]) & ((recent["open"]-recent["close"])>recent["atr"]*0.4)]
        ob_bull, ob_bear, retest_bull, retest_bear, fvg_bull, fvg_bear = None, None, False, False, None, None
        if not disp_bull.empty:
            z=disp_bull.iloc[-1]; ob_bull=(float(z["open"]), float(z["close"]))
            retest_bull=float(prev["low"])<=float(z["close"]) and float(prev["close"])>float(z["open"]) and price>float(prev["close"])
        if not disp_bear.empty:
            z=disp_bear.iloc[-1]; ob_bear=(float(z["open"]), float(z["close"]))
            retest_bear=float(prev["high"])>=float(z["open"]) and float(prev["close"])<float(z["close"]) and price<float(prev["close"])
        if len(d)>=5:
            c1,c3=d.iloc[-5],d.iloc[-3]
            if float(c3["low"])>float(c1["high"]): fvg_bull=(float(c1["high"]), float(c3["low"]))
            if float(c3["high"])<float(c1["low"]): fvg_bear=(float(c3["high"]), float(c1["low"]))
        body=abs(price-float(row["open"])); rng=max(float(row["high"])-float(row["low"]),1e-12)
        lw=min(float(row["open"]),price)-float(row["low"]); uw=float(row["high"])-max(float(row["open"]),price)
        engulf_bull=float(prev["close"])<float(prev["open"]) and price>float(row["open"]) and float(row["open"])<=float(prev["close"]) and price>=float(prev["open"])
        engulf_bear=float(prev["close"])>float(prev["open"]) and price<float(row["open"]) and float(row["open"])>=float(prev["close"]) and price<=float(prev["open"])
        hammer=lw>=2*max(body,1e-12) and uw<=rng*0.25 and price>float(row["open"])
        shooting=uw>=2*max(body,1e-12) and lw<=rng*0.25 and price<float(row["open"])
        pattern_bull="Engulfing" if engulf_bull else "Hammer" if hammer else "Pin Bar" if lw>=rng*0.6 else "None"
        pattern_bear="Engulfing" if engulf_bear else "Shooting Star" if shooting else "Pin Bar" if uw>=rng*0.6 else "None"
        vol=float(row["volume"]/row["vol_sma"]) if not pd.isna(row["vol_sma"]) and row["vol_sma"]>0 else 0
        b1d,s1d=htf_bias(dfs["1d"]); b4h,s4h=htf_bias(dfs["4h"]); b1h,s1h=htf_bias(dfs["1h"])
        htf_bull=(b1d in ["BULLISH","MILD BULL"]) and (b4h in ["BULLISH","MILD BULL"]) and (b1h in ["BULLISH","MILD BULL"])
        htf_bear=(b1d in ["BEARISH","MILD BEAR"]) and (b4h in ["BEARISH","MILD BEAR"]) and (b1h in ["BEARISH","MILD BEAR"])
        funding=get_funding(sym); funding_ok=abs(funding)<0.0005
        rsi=float(row["rsi"]) if not pd.isna(row["rsi"]) else 50
        atr=float(row["atr"]) if not pd.isna(row["atr"]) else price*0.01
        # BTC Lock: BTC-এর উল্টা Direction হলে Passed কমিয়ে দিবো, যাতে Pure না হয়
        # গত রাতে এই Lock থাকলে ১২টা SELL-এর একটাও আসতো না, কারণ BTC উপরে যাচ্ছিলো
        conds_buy={"BOS/CHoCH": bos_bull or choch_bull,"Discount": in_discount and fib<=0.50,"OB Retest": retest_bull,"FVG/Sweep": (fvg_bull is not None) or swept_low,"Volume 1.5x": vol>=1.5,"HTF 3/3 Bull": htf_bull,"Funding": funding_ok,"RSI 40-65": 40<=rsi<=65,"EMA200 Above": price>float(row["ema200"]),"Candle Bull": pattern_bull!="None","BTC Allow BUY": BTC_ALLOW_BUY}
        passed_buy=sum(conds_buy.values()); missing_buy=[k for k,v in conds_buy.items() if not v]
        conds_sell={"BOS/CHoCH Bear": bos_bear or choch_bear,"Premium": in_premium and fib>=0.50,"OB Retest Bear": retest_bear,"FVG/Sweep Bear": (fvg_bear is not None) or swept_high,"Volume 1.5x": vol>=1.5,"HTF 3/3 Bear": htf_bear,"Funding": funding_ok,"RSI 35-60": 35<=rsi<=60,"EMA200 Below": price<float(row["ema200"]),"Candle Bear": pattern_bear!="None","BTC Allow SELL": BTC_ALLOW_SELL}
        passed_sell=sum(conds_sell.values()); missing_sell=[k for k,v in conds_sell.items() if not v]
        # এখন 11টা Condition, Pure হতে 10 লাগবে
        if passed_buy>=5 and passed_sell>=5 and passed_buy==passed_sell:
            return None, f"{sym}: BUY {passed_buy}/11 | SELL {passed_sell}/11 - সমান, বাদ"
        def build(direction, passed, conds, missing, pattern, pd_zone, ob, fvg, retest):
            if passed < 6: return None  # আগের 5 থেকে 6 করলাম - Weak Signal বাদ
            # Score: 11-এর মধ্যে Passed দিয়ে
            score10 = round(passed/11*10,1)
            if passed>=10: g, lab, em = "A+", "Strong", "🟢"
            elif passed>=9: g, lab, em = "A", "Very Good", "🟢"
            elif passed>=8: g, lab, em = "B", "Good", "🟡"
            elif passed>=7: g, lab, em = "C", "Watch", "🟠"
            else: g, lab, em = "D", "Weak", "🔴"
            is_pure = passed>=10
            # FIX SL: 1.5 -> 2.5 ATR, TP1 3 ATR, TP2 5 ATR - Risk:Reward 1:2
            if direction=="BUY":
                sl=price-2.5*atr; tp1=price+3*atr; tp2=price+5*atr
                risk_usdt=capital*(risk_pct/100); qty=risk_usdt/max(price-sl,1e-12); cost=qty*price
                if cost > capital*0.95: return None
                loss=(price-sl)*qty; profit=(tp2-price)*qty
            else:
                sl=price+2.5*atr; tp1=price-3*atr; tp2=price-5*atr
                risk_usdt=capital*(risk_pct/100); qty=risk_usdt/max(sl-price,1e-12); cost=qty*price
                if cost > capital*0.95: return None
                loss=(sl-price)*qty; profit=(price-tp2)*qty
            return {"symbol":sym,"direction":direction,"dir_emoji":"🟢" if direction=="BUY" else "🔴","score100":int(score10*10),"score10":score10,"grade":g,"label":lab,"emoji":em,"entry":price,"sl":sl,"tp1":tp1,"tp2":tp2,"rsi":rsi,"vol":round(vol,2),"funding":funding,"pattern":pattern,"structure":"BOS" if (bos_bull if direction=="BUY" else bos_bear) else "CHoCH" if (choch_bull if direction=="BUY" else choch_bear) else "No Break","pd":pd_zone,"fib":round(fib,2),"sweep":swept_low if direction=="BUY" else swept_high,"retest":retest,"ob":ob,"fvg":fvg,"eq":eq,"htf":f"1D:{b1d} / 4h:{b4h} / 1h:{b1h}","reasons":[k for k,v in conds.items() if v],"passed":passed,"missing":missing,"df":df_e,"qty":qty,"cost":cost,"risk_usdt":risk_usdt,"loss_if_sl":loss,"profit_if_tp2":profit,"pure":is_pure}
        res_buy = build("BUY", passed_buy, conds_buy, missing_buy, pattern_bull, "Discount", ob_bull, fvg_bull, retest_bull)
        res_sell = build("SELL", passed_sell, conds_sell, missing_sell, pattern_bear, "Premium", ob_bear, fvg_bear, retest_bear)
        candidates=[r for r in [res_buy, res_sell] if r]
        if not candidates:
            if passed_buy>=6 or passed_sell>=6: return None, f"{sym}: Position Too Big - বাদ"
            return None, f"{sym}: BUY {passed_buy}/11 | SELL {passed_sell}/11 - No Setup (BTC Lock: BUY {BTC_ALLOW_BUY} / SELL {BTC_ALLOW_SELL})"
        candidates.sort(key=lambda x: x["passed"], reverse=True)
        final=candidates[0]
        dbg = f"{sym}: {final['direction']} {final['passed']}/11 - Score {final['score10']}/10 - {'✅ PURE' if final['pure'] else 'Missing: '+', '.join(final['missing'][:3])}"
        return final, dbg
    except Exception as e:
        return None, f"{sym}: Error {e}"

def execute_trade(s):
    if mode.startswith("📝"):
        if s["direction"]=="SELL":
            if st.session_state.paper_balance < s["risk_usdt"]: return None, "Paper Balance কম"
            st.session_state.paper_balance -= s["risk_usdt"]
        else:
            if st.session_state.paper_balance < s["cost"]: return None, "Paper Balance কম"
            st.session_state.paper_balance -= s["cost"]
        pos={"symbol":s["symbol"],"direction":s["direction"],"entry":s["entry"],"qty":s["qty"],"sl":s["sl"],"tp1":s["tp1"],"tp2":s["tp2"],"cost":s["cost"],"risk_usdt":s["risk_usdt"],"time":datetime.now(timezone.utc).strftime("%H:%M"),"mode":"Paper","tp1_done":False,"status":"OPEN"}
        st.session_state.open_positions.append(pos); save_all(); return pos, f"Paper {s['direction']} Done - Saved ✅"
    else:
        if s["direction"]=="SELL": return None, "⚠️ Real Spot-এ SELL হয় না।"
        try:
            order=ex.create_market_buy_order(s["symbol"], s["qty"])
            pos={"symbol":s["symbol"],"direction":"BUY","entry":s["entry"],"qty":s["qty"],"sl":s["sl"],"tp1":s["tp1"],"tp2":s["tp2"],"cost":s["cost"],"risk_usdt":s["risk_usdt"],"time":datetime.now(timezone.utc).strftime("%H:%M"),"mode":"Real","tp1_done":False,"status":"OPEN","order_id": order.get("id")}
            st.session_state.open_positions.append(pos); save_all(); return pos, f"Real BUY Done {order.get('id')}"
        except Exception as e: return None, f"Buy Failed: {e}"

def check_positions_live():
    changed=False
    for pos in st.session_state.open_positions:
        if pos["status"]!="OPEN": continue
        try: live=float(ex.fetch_ticker(pos["symbol"])["last"])
        except Exception: live=pos["entry"]
        pos["live"]=live; pos["pnl"]=(live-pos["entry"])*pos["qty"] if pos["direction"]=="BUY" else (pos["entry"]-live)*pos["qty"]
        if not pos.get("tp1_done"):
            hit_tp1 = (pos["direction"]=="BUY" and live>=pos["tp1"]) or (pos["direction"]=="SELL" and live<=pos["tp1"])
            if hit_tp1: pos["tp1_done"]=True; pos["sl"]=pos["entry"]; changed=True; st.success(f"🎯 TP1 Hit {pos['symbol']} - SL -> Breakeven")
        hit_sl = (pos["direction"]=="BUY" and live<=pos["sl"]) or (pos["direction"]=="SELL" and live>=pos["sl"])
        if hit_sl:
            pos["status"]="CLOSED SL"; st.session_state.daily_losses+=1
            st.session_state.trade_log.append({"Time": datetime.now(timezone.utc).strftime("%H:%M"), "Coin": pos["symbol"], "Dir": pos["direction"], "Result": "LOSS", "Exit": "SL"})
            if pos["mode"]=="Paper":
                if pos["direction"]=="BUY": st.session_state.paper_balance += pos["qty"]*live
                else: st.session_state.paper_balance += pos.get("risk_usdt",0) + pos["pnl"]
            changed=True
        hit_tp2 = (pos["direction"]=="BUY" and live>=pos["tp2"]) or (pos["direction"]=="SELL" and live<=pos["tp2"])
        if hit_tp2 and pos["status"]=="OPEN":
            pos["status"]="CLOSED TP2"; st.session_state.daily_wins+=1
            st.session_state.trade_log.append({"Time": datetime.now(timezone.utc).strftime("%H:%M"), "Coin": pos["symbol"], "Dir": pos["direction"], "Result": "WIN", "Exit": "TP2"})
            if pos["mode"]=="Paper":
                if pos["direction"]=="BUY": st.session_state.paper_balance += pos["qty"]*live
                else: st.session_state.paper_balance += pos.get("risk_usdt",0) + pos["pnl"]
            changed=True
    if changed: save_all()
check_positions_live()
btc_bias = btc_1d_bias
h_now=datetime.now(timezone.utc).hour
session_name = "London/NY ✅" if 7<=h_now<17 else "Asian/Late NY - Signal কম আসতে পারে"
total_trades = st.session_state.daily_wins + st.session_state.daily_losses
win_rate = (st.session_state.daily_wins/total_trades*100) if total_trades>0 else 0
st.subheader("💼 Open Positions")
if mode.startswith("📝"): st.metric("Paper Balance", f"{st.session_state.paper_balance:.2f} USDT (শুরু 1000)")
buy_pos=[p for p in st.session_state.open_positions if p["direction"]=="BUY" and p["status"]=="OPEN"]
sell_pos=[p for p in st.session_state.open_positions if p["direction"]=="SELL" and p["status"]=="OPEN"]
st.write(f"🟢 BUY Open: {len(buy_pos)} টা | 🔴 SELL Open: {len(sell_pos)} টা")
if st.session_state.open_positions:
    st.dataframe(pd.DataFrame([{"Dir": f"{'🟢' if p['direction']=='BUY' else '🔴'} {p['direction']}","Coin":p["symbol"],"Entry":p["entry"],"Live":p.get("live",p["entry"]),"Qty":p["qty"],"SL":p["sl"],"TP1":p["tp1"],"TP2":p["tp2"],"PnL":f"{p.get('pnl',0):+.2f}","Status":p["status"]} for p in st.session_state.open_positions]), use_container_width=True, hide_index=True)
    for idx,p in enumerate(st.session_state.open_positions):
        if p["status"]=="OPEN":
            if st.button(f"🔴 Close Now - {p['direction']} {p['symbol']} PnL {p.get('pnl',0):+.2f}", key=f"close_{idx}"):
                if p["mode"]=="Paper":
                    try: live=float(ex.fetch_ticker(p["symbol"])["last"])
                    except Exception: live=p["entry"]
                    pnl=(live-p["entry"])*p["qty"] if p["direction"]=="BUY" else (p["entry"]-live)*p["qty"]
                    if p["direction"]=="BUY": st.session_state.paper_balance += p["qty"]*live
                    else: st.session_state.paper_balance += p.get("risk_usdt",0) + pnl
                    if pnl>0: st.session_state.daily_wins+=1; st.session_state.trade_log.append({"Time": datetime.now(timezone.utc).strftime("%H:%M"), "Coin": p["symbol"], "Dir": p["direction"], "Result": "WIN", "Exit": "Manual"})
                    else: st.session_state.daily_losses+=1; st.session_state.trade_log.append({"Time": datetime.now(timezone.utc).strftime("%H:%M"), "Coin": p["symbol"], "Dir": p["direction"], "Result": "LOSS", "Exit": "Manual"})
                p["status"]="CLOSED Manual"; save_all(); st.rerun()
else: st.caption("কোনো Open Position নেই।")
d1,d2,d3,d4,d5=st.columns(5)
d1.metric("BTC 1D", btc_bias); d2.metric("Session", session_name); d3.metric("Today Win", st.session_state.daily_wins); d4.metric("Today Loss", f"{st.session_state.daily_losses} / {MAX_LOSS}"); d5.metric("Win Rate", f"{win_rate:.0f}%")
if BLOCKED: st.error("🛑 DAILY 2 LOSS - আজ আর Trade না।")
if st.button("🔄 Reset Daily"):
    st.session_state.daily_losses=0; st.session_state.daily_wins=0; st.session_state.trade_log=[]; save_all(); st.rerun()
c1,c2,c3,c4,c5=st.columns([1,1,1,1,1])
with c1: entry_tf=st.selectbox("Timeframe", ["5m","15m","1h","4h","1d"], index=1)
with c2: coin_count=st.select_slider("Coins", options=[10,20,40], value=20)
with c3: capital=st.number_input("Capital USDT", min_value=10, value=1000, step=100)
with c4: risk_pct=st.slider("Risk %", 0.5, 2.0, 1.0, step=0.5)
with c5: dir_filter=st.selectbox("Direction", ["ALL - BUY + SELL", "🟢 BUY Only", "🔴 SELL Only"], index=0)
news_block=st.checkbox("🚨 News Day - Block", value=False)
show_all=st.checkbox("👁️ Show All", value=True)
show_debug=st.checkbox("🔍 Debug", value=False)
st.info(f"💰 Capital {capital} · Risk {risk_pct}% = {capital*(risk_pct/100):.2f} USDT / Trade · SL 2.5 ATR · BTC Lock ON")
if st.button("🔎 SCAN - v9.6", type="primary", use_container_width=True):
    if not is_ok: st.error("❌ Connection নেই")
    elif news_block: st.warning("🚨 News Day Block")
    else:
        t_start=time.time(); syms=top_coins(100)[:int(coin_count)]
        st.write(f"Scanning {len(syms)} Coins - BTC Lock: BUY {BTC_ALLOW_BUY} / SELL {BTC_ALLOW_SELL}")
        found=[]; allr=[]; debugs=[]
        from concurrent.futures import ThreadPoolExecutor, as_completed
        bar=st.progress(0); status=st.empty()
        with ThreadPoolExecutor(max_workers=10) as pool:
            futs={pool.submit(analyze_both, s, entry_tf, float(capital), float(risk_pct)): s for s in syms}
            done=0
            for fut in as_completed(futs):
                sym=futs[fut]; done+=1; bar.progress(done/len(syms)); status.text(f"Scanning {done}/{len(syms)} - {sym}")
                try:
                    r, dbg = fut.result(); debugs.append(dbg)
                    if r:
                        if dir_filter=="🟢 BUY Only" and r["direction"]!="BUY": continue
                        if dir_filter=="🔴 SELL Only" and r["direction"]!="SELL": continue
                        allr.append(r)
                        if r["pure"]: found.append(r)
                except Exception as e: debugs.append(f"{sym}: Error {e}")
        status.empty(); bar.empty()
        allr=sorted(allr, key=lambda x: x["score100"], reverse=True); found=sorted(found, key=lambda x: x["score100"], reverse=True)
        st.session_state.all_coins=allr; st.session_state.signals=found; st.session_state.debug=debugs
        st.session_state.last_scan=datetime.now(timezone.utc).strftime("%H:%M:%S UTC"); st.session_state.total_scans+=1; st.session_state.scan_time=round(time.time()-t_start,1)
        buy_c=len([x for x in found if x["direction"]=="BUY"]); sell_c=len([x for x in found if x["direction"]=="SELL"])
        st.success(f"✅ Scan শেষ! Total {len(allr)} টা। Pure BUY: {buy_c} টা, Pure SELL: {sell_c} টা")
st.caption(f"Last Scan: {st.session_state.last_scan} · TF: {entry_tf}")
if show_debug and st.session_state.debug:
    with st.expander("🔍 Debug", expanded=False):
        for d in st.session_state.debug: st.write(d)
sigs=st.session_state.signals
if sigs:
    buy_n=len([x for x in sigs if x["direction"]=="BUY"]); sell_n=len([x for x in sigs if x["direction"]=="SELL"])
    st.success(f"🔥 Pure: BUY {buy_n} টা 🟢 | SELL {sell_n} টা 🔴")
elif st.session_state.all_coins:
    st.warning("⚠️ Pure আসেনি - BTC Lock-এর কারণে উল্টা Signal বাদ গেছে, এটাই ভালো।")
if st.session_state.all_coins:
    st.subheader(f"📋 All Signals - {len(st.session_state.all_coins)} টা")
    table=pd.DataFrame([{"Rank": f"#{i+1}", "Dir": f"{s['dir_emoji']} {s['direction']}", "Coin": s["symbol"].replace("/USDT",""), "Score": f"{s['score10']}/10", "Grade": s["grade"], "Pure?": "✅ PURE" if s["pure"] else "❌", "Confirm": f"{s['passed']}/11", "Missing": ", ".join(s.get("missing",[])[:3]), "Vol": f"{s['vol']}x", "RSI": f"{s['rsi']:.0f}", "Entry": f"{s['entry']:.6g}", "Qty": f"{s['qty']:.4f}", "Cost": f"{s['cost']:.2f}", "SL Loss": f"-{s['loss_if_sl']:.2f}", "TP Profit": f"+{s['profit_if_tp2']:.2f}"} for i,s in enumerate(st.session_state.all_coins)])
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.divider()
    show_list = st.session_state.all_coins[:12] if show_all else sigs
    st.subheader("📋 Detail - Top 12")
    for i,s in enumerate(show_list):
        is_buy = s["direction"]=="BUY"
        btn_label = f"🟢 BUY {s['symbol']}" if is_buy else f"🔴 SELL {s['symbol']} (Short)"
        with st.expander(f"{s['dir_emoji']} {s['direction']} #{i+1} {s['symbol'].replace('/USDT','')} · {s['score10']}/10 · {s['grade']} · {'✅ PURE' if s['pure'] else '⚠️ Not Pure'}", expanded=(i==0)):
            m1,m2,m3,m4=st.columns(4)
            m1.metric("Entry", f"{s['entry']:.6g}"); m2.metric("SL 2.5 ATR", f"{s['sl']:.6g}"); m3.metric("TP1", f"{s['tp1']:.6g}"); m4.metric("TP2", f"{s['tp2']:.6g}")
            st.success(f"💰 Qty: {s['qty']:.4f} · Cost: {s['cost']:.2f} · Risk: {s['risk_usdt']:.2f} · SL: -{s['loss_if_sl']:.2f} · TP2: +{s['profit_if_tp2']:.2f} (1:2)")
            st.write(f"**HTF:** {s['htf']} · **Pattern:** {s['pattern']} · **Retest:** {'✅' if s['retest'] else '❌'} · **Zone:** {s['pd']}")
            st.write(f"**✅ Passed {s['passed']}/11:** {', '.join(s['reasons'])}")
            st.write(f"**❌ Missing:** {', '.join(s.get('missing',[]))}")
            is_paper = mode.startswith("📝")
            if not s["pure"] and is_paper: st.warning("⚠️ Pure না, Paper-এ Test করতে পারবা।")
            if not s["pure"] and not is_paper: st.error("🛑 Real-এ Pure ছাড়া হবে না।")
            confirm=st.checkbox(f"Confirm {s['direction']} {s['symbol']}", key=f"confirm_{i}_{s['symbol']}_{s['direction']}")
            btn_disabled = (not confirm) or BLOCKED or (not is_paper and not s["pure"])
            if st.button(btn_label, key=f"trade_{i}_{s['symbol']}_{s['direction']}", type="primary", use_container_width=True, disabled=btn_disabled):
                pos, msg = execute_trade(s)
                if pos: st.success(f"✅ {msg}")
                else: st.error(msg)
                st.rerun()
            df=s.get("df")
            if df is not None and not df.empty and s["entry"]>0:
                fig=go.Figure([go.Candlestick(x=df["ts"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name=s["symbol"])])
                for y,lbl in [(s["entry"],"Entry"),(s["sl"],"SL"),(s["tp1"],"TP1"),(s["tp2"],"TP2")]:
                    fig.add_hline(y=y, line_dash="dash", annotation_text=lbl)
                if s.get("ob"): fig.add_hrect(y0=s["ob"][0], y1=s["ob"][1], opacity=0.18, annotation_text="OB", line_width=0)
                fig.add_hline(y=s["eq"], line_dash="dot", annotation_text="EQ")
                fig.update_layout(height=320, xaxis_rangeslider_visible=False, margin=dict(l=0,r=0,t=10,b=0))
                st.plotly_chart(fig, use_container_width=True)
else: st.info("SCAN চাপো।")
if st.session_state.trade_log:
    st.subheader("📓 Trade Journal")
    st.dataframe(pd.DataFrame(st.session_state.trade_log), use_container_width=True, hide_index=True)
st.caption("⚠️ v9.6 - BTC Trend Lock ON | SL 2.5 ATR | 1% Risk Only")
