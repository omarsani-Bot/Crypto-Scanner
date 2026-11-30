import time
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from scanner_core import (
    TIMEFRAMES,
    active_signals,
    backtest_mtf,
    db,
    expire_old_signals,
    get_candles,
    get_meta,
    make_exchange,
    open_paper_trade,
    save_signal,
    scan_symbol,
    send_telegram_alert,
    top_symbols,
    trend_state_from_frame,
)

st.set_page_config(
    page_title="KuCoin Spot · PA + SMC Live Scanner & Paper Trader",
    page_icon="📈",
    layout="wide",
)

con = db()
st_autorefresh(interval=30_000, key="refresh_ui")

st.title("KuCoin Spot · Price Action + SMC Live Scanner")
st.caption("Spot Market · SMC (P/D & Mitigation) · Volume & Candle Pattern · Persistent Paper Trading · Telegram Alerts")


@st.cache_resource
def get_exchange():
    return make_exchange()


@st.cache_data(ttl=25, show_spinner=False)
def cached_candles(symbol: str, tf: str, limit: int) -> pd.DataFrame:
    return get_candles(get_exchange(), symbol, tf, limit)


with st.sidebar:
    st.header("Scanner & Filters")
    tf_label = st.selectbox("Timeframe pair", list(TIMEFRAMES.keys()), index=0)
    entry_tf, trend_tf = TIMEFRAMES[tf_label]

    coin_count = st.select_slider("Top USDT spot pairs (24h vol)", options=[5, 10, 20, 50], value=20)
    min_score = st.slider("Min signal score", min_value=50, max_value=95, value=70, step=5)
    max_spread = st.number_input("Max spread (%)", min_value=0.01, max_value=2.0, value=0.25, step=0.01)
    min_vol_ratio = st.number_input("Min volume ratio vs 20-bar avg", min_value=0.8, max_value=5.0, value=1.15, step=0.05)

    auto_scan = st.checkbox("Auto scan", value=True)
    scan_interval = st.number_input("Auto scan interval (sec)", min_value=30, max_value=900, value=90, step=15)
    scan_now = st.button("🔎 Scan KuCoin Spot now", type="primary", use_container_width=True)

    st.divider()
    st.subheader("Persistent Paper Trading")
    auto_paper = st.checkbox("Auto-open paper trade on qualified BUY", value=True)
    paper_capital = st.number_input("Paper account (USDT)", min_value=100.0, max_value=1_000_000.0, value=1000.0, step=100.0)
    paper_risk_pct = st.number_input("Risk per paper trade (%)", min_value=0.25, max_value=5.0, value=1.0, step=0.25)

    st.divider()
    st.subheader("MTF Backtest")
    bt_symbol = st.text_input("Spot symbol", value="BTC/USDT").strip().upper()
    bt_tf = st.selectbox("Backtest TF", ["5m", "15m", "1h", "4h"], index=2)
    bt_limit = st.select_slider("Candles", options=[300, 500, 750, 1000], value=750)
    bt_run = st.button("Run MTF backtest", use_container_width=True)

try:
    expire_old_signals(con, max_age_hours=24.0)
except Exception:
    pass

last_scan = float(st.session_state.get("last_scan_epoch", 0.0))
should_scan = scan_now or (auto_scan and (time.time() - last_scan >= float(scan_interval)))

if should_scan:
    slot = st.empty()
    try:
        ex = get_exchange()
        symbols = top_symbols(ex, int(coin_count))
        btc_state = "UNKNOWN"
        try:
            btc_state = trend_state_from_frame(cached_candles("BTC/USDT", trend_tf, 150))
        except Exception:
            pass

        qualified = []
        rejected = []
        pbar = slot.progress(0)

        for idx, sym in enumerate(symbols, 1):
            try:
                sig, reason = scan_symbol(
                    ex,
                    sym,
                    entry_tf,
                    trend_tf,
                    btc_state,
                    min_vol_ratio=float(min_vol_ratio),
                )
                if not sig:
                    rejected.append({"Symbol": sym, "Reason": reason})
                elif float(sig.get("score", 0)) < min_score:
                    rejected.append({"Symbol": sym, "Reason": f"Score {sig['score']} < {min_score}"})
                elif float(sig.get("spread", 0)) > max_spread:
                    rejected.append({"Symbol": sym, "Reason": f"Spread {sig['spread']:.3f}% > {max_spread}%"})
                else:
                    save_signal(con, sig)
                    qualified.append(sig)
                    if auto_paper:
                        open_paper_trade(
                            con,
                            sig,
                            capital_usdt=float(paper_capital),
                            risk_pct=float(paper_risk_pct),
                        )
                    send_telegram_alert(
                        f"🚀 KuCoin BUY: {sig['symbol']} ({sig['timeframe']}) | Score {sig['score']}/100\n"
                        f"Setup: {sig['setup']} | Vol: {sig['smc']['volume_ratio']}x | P/D: {sig['smc']['pd_zone']}\n"
                        f"Entry: {sig['entry']:.8g} | SL: {sig['stop']:.8g} | TP1: {sig['tp1']:.8g} | TP2: {sig['target']:.8g}"
                    )
            except Exception as exc:
                rejected.append({"Symbol": sym, "Reason": str(exc)[:180]})
            pbar.progress(idx / max(1, len(symbols)))

        slot.empty()
        st.session_state["signals"] = qualified
        st.session_state["rejected"] = rejected
        st.session_state["last_scan_epoch"] = time.time()
        st.session_state["scan_time"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        st.session_state["btc_state"] = btc_state
    except Exception as exc:
        slot.empty()
        st.error(f"Scan error: {exc}")

if st.session_state.get("scan_time"):
    st.caption(f"Last scan: {st.session_state['scan_time']} · BTC HTF trend: {st.session_state.get('btc_state', 'UNKNOWN')}")

st.subheader("Qualified Live BUY Signals")
sigs = st.session_state.get("signals", [])
if sigs:
    for sig in sorted(sigs, key=lambda x: x.get("score", 0), reverse=True):
        smc = sig.get("smc") or {}
        with st.expander(f"{sig['symbol']} · {sig['setup']} · Score {sig['score']}/100", expanded=True):
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Entry", f"{sig['entry']:.8g}")
            c2.metric("Stop Loss", f"{sig['stop']:.8g}")
            c3.metric("TP1 (2R)", f"{sig['tp1']:.8g}")
            c4.metric("TP2 (3R)", f"{sig['target']:.8g}")
            c5.metric("Vol Ratio", f"{smc.get('volume_ratio', 0)}x")

            st.write(
                f"**Structure:** {smc.get('structure')} · **P/D:** {smc.get('pd_zone')} · "
                f"**Mitigation:** {smc.get('mitigation_bull')} · **Pattern:** {smc.get('candle_pattern')} · "
                f"**RSI:** {sig.get('rsi', 0):.1f}"
            )
            st.write(
                f"**Sweep Low/High:** {smc.get('sweep_low')} / {smc.get('sweep_high')} · "
                f"**Bull OB:** {smc.get('ob_bull')} · **Bull FVG:** {smc.get('fvg_bull')}"
            )

            df = cached_candles(sig["symbol"], entry_tf, 150)
            if df is not None and not df.empty:
                fig = go.Figure(
                    [
                        go.Candlestick(
                            x=pd.to_datetime(df["timestamp"], unit="ms"),
                            open=df["open"],
                            high=df["high"],
                            low=df["low"],
                            close=df["close"],
                            name=sig["symbol"],
                        )
                    ]
                )
                for k, lbl in [("entry", "Entry"), ("stop", "SL"), ("tp1", "TP1"), ("target", "TP2")]:
                    fig.add_hline(y=float(sig[k]), line_dash="dash", annotation_text=lbl)
                for k, lbl in [("ob_bull", "Bull OB"), ("fvg_bull", "Bull FVG")]:
                    z = smc.get(k)
                    if isinstance(z, (list, tuple)) and len(z) == 2:
                        fig.add_hrect(y0=float(z[0]), y1=float(z[1]), opacity=0.14, annotation_text=lbl, line_width=0)
                if smc.get("range_mid") is not None:
                    fig.add_hline(y=float(smc["range_mid"]), line_dash="dot", annotation_text="EQ (50%)")
                fig.update_layout(height=400, xaxis_rangeslider_visible=False)
                st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No qualified BUY signal right now. Waiting for valid setup is part of disciplined trading.")

if st.session_state.get("rejected"):
    with st.expander(f"Filtered / skipped pairs ({len(st.session_state['rejected'])})"):
        st.dataframe(pd.DataFrame(st.session_state["rejected"]), use_container_width=True, hide_index=True)

st.divider()
st.subheader("Background Worker & Persistent Paper Trading")

hb_raw = get_meta(con, "worker_heartbeat")
hb = float(hb_raw) if hb_raw else 0.0
if hb and (time.time() - hb) < 20:
    st.success(f"Background worker online (last heartbeat {int(time.time() - hb)}s ago)")
else:
    st.warning("Background worker not online. Run `python monitor_worker.py` in a separate terminal for live SL/TP & paper trade updates.")

pt_rows = con.execute("SELECT * FROM paper_trades ORDER BY id DESC LIMIT 50").fetchall()
if pt_rows:
    st.dataframe(pd.DataFrame([dict(r) for r in pt_rows]), use_container_width=True, hide_index=True)
else:
    st.caption("No paper trades recorded yet.")

st.divider()
if bt_run:
    e_df = cached_candles(bt_symbol, bt_tf, int(bt_limit))
    ttf = {"5m": "1h", "15m": "4h", "1h": "1d", "4h": "1w"}[bt_tf]
    t_df = cached_candles(bt_symbol, ttf, max(120, int(bt_limit) // 4 + 50))
    res = backtest_mtf(e_df, t_df, entry_tf=bt_tf, trend_tf=ttf)
    st.subheader(f"Backtest Result · {bt_symbol} · {bt_tf}")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Trades", res["trade_count"])
    m2.metric("Win Rate", f"{res['win_rate']:.1f}%")
    m3.metric("Profit Factor", f"{res['profit_factor']:.2f}" if res["profit_factor"] != float("inf") else "∞")
    m4.metric("Net PnL", f"{res['net_pnl']:+.2f} USDT")
    m5.metric("Max Drawdown", f"{res['max_drawdown_pct']:.2f}%")
    if res["trades"]:
        st.dataframe(pd.DataFrame(res["trades"]), use_container_width=True, hide_index=True)
