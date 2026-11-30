import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any
from urllib import parse, request

import ccxt
import numpy as np
import pandas as pd

TIMEFRAMES = {
    "15m -> 4h": ("15m", "4h"),
    "1h -> 1d": ("1h", "1d"),
    "5m -> 1h": ("5m", "1h"),
    "4h -> 1w": ("4h", "1w"),
}

DB_PATH = os.getenv("SCANNER_DB_PATH", "kucoin_smc_scanner.db")


def db(path: str = DB_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            created REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'OPEN',
            last_price REAL,
            event TEXT,
            payload_json TEXT NOT NULL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            entry REAL NOT NULL,
            stop REAL NOT NULL,
            tp1 REAL NOT NULL,
            target REAL NOT NULL,
            qty REAL NOT NULL,
            notional_usdt REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'OPEN',
            tp1_closed INTEGER NOT NULL DEFAULT 0,
            realized_pnl REAL NOT NULL DEFAULT 0.0,
            opened_at REAL NOT NULL,
            closed_at REAL,
            exit_reason TEXT
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS app_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    con.commit()
    return con


def set_meta(con: sqlite3.Connection, key: str, value: Any) -> None:
    con.execute(
        "INSERT INTO app_meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, str(value)),
    )
    con.commit()


def get_meta(con: sqlite3.Connection, key: str) -> str | None:
    row = con.execute("SELECT value FROM app_meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def make_exchange() -> ccxt.kucoin:
    return ccxt.kucoin(
        {
            "enableRateLimit": True,
            "options": {"defaultType": "spot"},
        }
    )


def get_candles(ex: ccxt.Exchange, symbol: str, timeframe: str, limit: int = 200) -> pd.DataFrame:
    raw = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    if not raw:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    return df.dropna().reset_index(drop=True)


def top_symbols(ex: ccxt.Exchange, count: int = 20) -> list[str]:
    markets = ex.load_markets()
    tickers = ex.fetch_tickers()
    candidates = []
    for sym, t in tickers.items():
        m = markets.get(sym)
        if not m or not m.get("spot") or not m.get("active"):
            continue
        if not sym.endswith("/USDT"):
            continue
        if any(bad in sym for bad in ["3L/", "3S/", "5L/", "5S/", "UP/", "DOWN/"]):
            continue
        vol_quote = float(t.get("quoteVolume") or 0.0)
        candidates.append((vol_quote, sym))
    candidates.sort(key=lambda x: x[0], reverse=True)
    return [sym for _, sym in candidates[:count]]


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0)).replace(0.0, np.nan)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def trend_state_from_frame(df: pd.DataFrame) -> str:
    if df is None or len(df) < 55:
        return "UNKNOWN"
    closed = df.iloc[:-1]
    ema20 = closed["close"].ewm(span=20, adjust=False).mean().iloc[-1]
    ema50 = closed["close"].ewm(span=50, adjust=False).mean().iloc[-1]
    last_close = float(closed["close"].iloc[-1])
    if last_close > ema20 > ema50:
        return "BULLISH"
    if last_close < ema20 < ema50:
        return "BEARISH"
    return "RANGE"


def detect_candle_pattern(df: pd.DataFrame) -> str:
    if df is None or len(df) < 3:
        return "NONE"
    c1 = df.iloc[-3]
    c2 = df.iloc[-2]  # সর্বশেষ পূর্ণ ক্যান্ডেল

    body2 = abs(c2["close"] - c2["open"])
    range2 = max(c2["high"] - c2["low"], 1e-12)
    lower_wick2 = min(c2["open"], c2["close"]) - c2["low"]
    upper_wick2 = c2["high"] - max(c2["open"], c2["close"])

    # Bullish Engulfing
    if c1["close"] < c1["open"] and c2["close"] > c2["open"]:
        if c2["close"] >= c1["open"] and c2["open"] <= c1["close"]:
            return "BULLISH_ENGULFING"

    # Hammer / Pin Bar
    if lower_wick2 >= 2.0 * max(body2, 1e-12) and upper_wick2 <= 0.35 * range2 and (body2 / range2) <= 0.45:
        return "BULLISH_PIN_BAR"

    # Strong Bullish Impulse Candle
    if c2["close"] > c2["open"] and (body2 / range2) >= 0.65:
        return "BULLISH_IMPULSE"

    return "NONE"


def analyze_smc(df: pd.DataFrame) -> dict[str, Any]:
    # সর্বশেষ বন্ধ ক্যান্ডেল ব্যবহার করা হচ্ছে
    work = df.iloc[:-1].copy().reset_index(drop=True)
    lookback = work.tail(60)

    range_high = float(lookback["high"].max())
    range_low = float(lookback["low"].min())
    range_mid = (range_high + range_low) / 2.0
    curr_close = float(work["close"].iloc[-1])
    curr_low = float(work["low"].iloc[-1])
    curr_high = float(work["high"].iloc[-1])

    pd_zone = "DISCOUNT" if curr_close <= range_mid else "PREMIUM"

    # Swing High / Swing Low (3-bar fractal)
    swing_highs = []
    swing_lows = []
    for i in range(2, len(work) - 1):
        h = float(work["high"].iloc[i])
        l = float(work["low"].iloc[i])
        if h > work["high"].iloc[i - 1] and h > work["high"].iloc[i - 2] and h >= work["high"].iloc[i + 1]:
            swing_highs.append((i, h))
        if l < work["low"].iloc[i - 1] and l < work["low"].iloc[i - 2] and l <= work["low"].iloc[i + 1]:
            swing_lows.append((i, l))

    last_sh = swing_highs[-1][1] if swing_highs else range_high
    prev_sh = swing_highs[-2][1] if len(swing_highs) >= 2 else last_sh
    last_sl = swing_lows[-1][1] if swing_lows else range_low
    prev_sl = swing_lows[-2][1] if len(swing_lows) >= 2 else last_sl

    if curr_close > last_sh and last_sl >= prev_sl:
        structure = "BULLISH_BOS"
    elif curr_close < last_sl:
        structure = "BEARISH_BOS"
    else:
        structure = "BULLISH_PULLBACK" if last_sh >= prev_sh else "CONSOLIDATION"

    # Liquidity Sweep & Equal Highs/Lows
    recent_low_ref = float(work["low"].iloc[-15:-1].min()) if len(work) >= 16 else range_low
    recent_high_ref = float(work["high"].iloc[-15:-1].max()) if len(work) >= 16 else range_high
    sweep_low = bool(curr_low < recent_low_ref and curr_close > recent_low_ref)
    sweep_high = bool(curr_high > recent_high_ref and curr_close < recent_high_ref)

    tol = max((range_high - range_low) * 0.0015, 1e-9)
    equal_lows = bool(len(swing_lows) >= 2 and abs(swing_lows[-1][1] - swing_lows[-2][1]) <= tol)
    equal_highs = bool(len(swing_highs) >= 2 and abs(swing_highs[-1][1] - swing_highs[-2][1]) <= tol)

    # Bullish Order Block (শেষ বিয়ারিশ ক্যান্ডেল যা বুলিশ মুভ শুরু করেছে)
    ob_bull = None
    for i in range(len(work) - 2, max(1, len(work) - 25), -1):
        if work["close"].iloc[i] < work["open"].iloc[i] and work["close"].iloc[i + 1] > work["high"].iloc[i]:
            ob_bull = [float(work["low"].iloc[i]), float(work["high"].iloc[i])]
            break

    # Bullish Fair Value Gap (3-candle gap: low[i+2] > high[i])
    fvg_bull = None
    for i in range(len(work) - 3, max(1, len(work) - 25), -1):
        gap_low = float(work["high"].iloc[i])
        gap_high = float(work["low"].iloc[i + 2])
        if gap_high > gap_low:
            fvg_bull = [gap_low, gap_high]
            break

    # Mitigation Check (OB বা FVG জোনের ভেতরে বা কাছাকাছি প্রাইস ফিরে এসেছে কি না)
    mitigation_bull = False
    if ob_bull and curr_low <= ob_bull[1] * 1.002 and curr_close >= ob_bull[0] * 0.995:
        mitigation_bull = True
    if fvg_bull and curr_low <= fvg_bull[1] * 1.002 and curr_close >= fvg_bull[0] * 0.995:
        mitigation_bull = True

    # Volume Filter (সর্বশেষ বন্ধ ক্যান্ডেলের ভলিউম গড় ভলিউমের তুলনায়)
    vol_sma20 = float(work["volume"].tail(20).mean()) if len(work) >= 20 else float(work["volume"].mean())
    curr_vol = float(work["volume"].iloc[-1])
    vol_ratio = curr_vol / max(vol_sma20, 1e-12)
    volume_ok = bool(vol_ratio >= 1.15)

    pattern = detect_candle_pattern(df)

    return {
        "structure": structure,
        "pd_zone": pd_zone,
        "range_high": range_high,
        "range_low": range_low,
        "range_mid": range_mid,
        "sweep_low": sweep_low,
        "sweep_high": sweep_high,
        "equal_highs": equal_highs,
        "equal_lows": equal_lows,
        "ob_bull": ob_bull,
        "fvg_bull": fvg_bull,
        "mitigation_bull": mitigation_bull,
        "volume_ratio": round(vol_ratio, 2),
        "volume_ok": volume_ok,
        "candle_pattern": pattern,
    }


def scan_symbol(
    ex: ccxt.Exchange,
    symbol: str,
    entry_tf: str,
    trend_tf: str,
    btc_state: str,
    min_vol_ratio: float = 1.15,
) -> tuple[dict[str, Any] | None, str]:
    df = get_candles(ex, symbol, entry_tf, limit=180)
    if df is None or len(df) < 65:
        return None, "Insufficient candle history"

    htf_df = get_candles(ex, symbol, trend_tf, limit=120)
    htf_trend = trend_state_from_frame(htf_df)

    ticker = ex.fetch_ticker(symbol)
    bid = float(ticker.get("bid") or 0.0)
    ask = float(ticker.get("ask") or 0.0)
    last = float(ticker.get("last") or df["close"].iloc[-2])

    if ask > 0 and bid > 0:
        spread_pct = ((ask - bid) / ask) * 100.0
        entry_ref = ask
    else:
        spread_pct = 0.05
        entry_ref = last

    smc = analyze_smc(df)
    rsi_series = compute_rsi(df["close"].iloc[:-1], period=14)
    rsi_val = float(rsi_series.iloc[-1])

    if smc["volume_ratio"] < min_vol_ratio:
        return None, f"Low volume ({smc['volume_ratio']}x < {min_vol_ratio}x)"

    if smc["pd_zone"] != "DISCOUNT":
        return None, f"Not in Discount zone ({smc['pd_zone']})"

    if htf_trend == "BEARISH":
        return None, "HTF trend is BEARISH"

    # Stop Loss নির্ধারণ (OB low বা recent swing low এর সামান্য নিচে)
    candidates_sl = [float(df["low"].iloc[-6:-1].min()) * 0.996]
    if smc["ob_bull"]:
        candidates_sl.append(float(smc["ob_bull"][0]) * 0.997)
    stop_ref = min(candidates_sl)

    if stop_ref >= entry_ref:
        return None, "Invalid SL above/equal to entry"

    risk_dist = entry_ref - stop_ref
    tp1_ref = entry_ref + (2.0 * risk_dist)
    tp2_ref = entry_ref + (3.0 * risk_dist)

    score = 45
    if htf_trend == "BULLISH":
        score += 12
    if btc_state == "BULLISH":
        score += 8
    elif btc_state == "BEARISH":
        score -= 10
    if smc["structure"] in ("BULLISH_BOS", "BULLISH_PULLBACK"):
        score += 10
    if smc["mitigation_bull"]:
        score += 10
    if smc["sweep_low"]:
        score += 8
    if smc["ob_bull"] or smc["fvg_bull"]:
        score += 6
    if smc["volume_ok"]:
        score += 6
    if smc["candle_pattern"] != "NONE":
        score += 6
    if 32 <= rsi_val <= 62:
        score += 4

    score = max(0, min(100, score))

    signal = {
        "symbol": symbol,
        "side": "BUY",
        "timeframe": entry_tf,
        "trend": htf_trend,
        "btc_context": btc_state,
        "setup": f"{smc['structure']} + {smc['candle_pattern']}",
        "score": score,
        "entry": entry_ref,
        "stop": stop_ref,
        "tp1": tp1_ref,
        "target": tp2_ref,
        "rsi": rsi_val,
        "spread": spread_pct,
        "candle_ts": int(df["timestamp"].iloc[-2]),
        "signal_ts": time.time(),
        "entry_touched": False,
        "tp1_hit": False,
        "smc": smc,
    }
    return signal, "OK"


def save_signal(con: sqlite3.Connection, sig: dict[str, Any]) -> None:
    now = time.time()
    # একই সিম্বল ও ক্যান্ডেলের ডুপ্লিকেট OPEN সিগন্যাল এড়ানো
    existing = con.execute(
        "SELECT id, payload_json FROM signals WHERE symbol = ? AND status = 'OPEN' ORDER BY id DESC LIMIT 1",
        (sig["symbol"],),
    ).fetchone()
    if existing:
        old_payload = json.loads(existing["payload_json"])
        if old_payload.get("candle_ts") == sig.get("candle_ts"):
            return

    con.execute(
        "INSERT INTO signals(symbol, timeframe, created, status, last_price, event, payload_json) "
        "VALUES(?, ?, ?, 'OPEN', ?, 'SIGNAL_CREATED', ?)",
        (sig["symbol"], sig["timeframe"], now, sig["entry"], json.dumps(sig)),
    )
    con.commit()


def expire_old_signals(con: sqlite3.Connection, max_age_hours: float = 24.0) -> None:
    cutoff = time.time() - (max_age_hours * 3600.0)
    con.execute(
        "UPDATE signals SET status = 'EXPIRED', event = 'EXPIRED_BY_AGE' "
        "WHERE status = 'OPEN' AND created < ?",
        (cutoff,),
    )
    con.commit()


def active_signals(con: sqlite3.Connection) -> list[tuple[sqlite3.Row, dict[str, Any]]]:
    rows = con.execute("SELECT * FROM signals WHERE status = 'OPEN' ORDER BY id DESC").fetchall()
    out = []
    for r in rows:
        try:
            payload = json.loads(r["payload_json"])
        except Exception:
            payload = {}
        out.append((r, payload))
    return out


def open_paper_trade(
    con: sqlite3.Connection,
    sig: dict[str, Any],
    capital_usdt: float = 1000.0,
    risk_pct: float = 1.0,
) -> int | None:
    already = con.execute(
        "SELECT id FROM paper_trades WHERE symbol = ? AND status = 'OPEN'",
        (sig["symbol"],),
    ).fetchone()
    if already:
        return int(already["id"])

    entry = float(sig["entry"])
    stop = float(sig["stop"])
    risk_per_unit = entry - stop
    if risk_per_unit <= 0:
        return None

    max_risk_usdt = capital_usdt * (risk_pct / 100.0)
    qty = max_risk_usdt / risk_per_unit
    notional = min(capital_usdt, qty * entry)
    qty = notional / entry

    cur = con.execute(
        """
        INSERT INTO paper_trades(
            symbol, side, entry, stop, tp1, target, qty, notional_usdt, status, opened_at
        ) VALUES(?, 'BUY', ?, ?, ?, ?, ?, ?, 'OPEN', ?)
        """,
        (
            sig["symbol"],
            entry,
            stop,
            float(sig["tp1"]),
            float(sig["target"]),
            qty,
            notional,
            time.time(),
        ),
    )
    con.commit()
    return int(cur.lastrowid)


def send_telegram_alert(message: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    data = parse.urlencode({"chat_id": chat_id, "text": message}).encode("utf-8")
    req = request.Request(url, data=data, method="POST")
    try:
        with request.urlopen(req, timeout=8) as resp:
            return resp.status == 200
    except Exception:
        return False


def update_price_levels(
    con: sqlite3.Connection,
    symbol: str,
    price: float,
    fee_rate: float = 0.001,
) -> list[str]:
    events = []
    now = time.time()

    # 1. Active Signals আপডেট
    sig_rows = con.execute("SELECT * FROM signals WHERE symbol = ? AND status = 'OPEN'", (symbol,)).fetchall()
    for r in sig_rows:
        sig = json.loads(r["payload_json"])
        entry = float(sig["entry"])
        stop = float(sig["stop"])
        tp1 = float(sig["tp1"])
        tp2 = float(sig["target"])
        status = "OPEN"
        event_text = r["event"] or "MONITORING"

        if not sig.get("entry_touched") and price <= entry * 1.001:
            sig["entry_touched"] = True
            event_text = "ENTRY_TOUCHED"
            events.append(f"📍 {symbol} Entry touched @ {price:.8g}")

        if sig.get("entry_touched"):
            if price <= stop:
                status = "STOPPED"
                event_text = "STOP_HIT"
                events.append(f"🛑 {symbol} SL hit @ {price:.8g}")
            elif price >= tp2:
                status = "CLOSED_TP2"
                event_text = "TP2_HIT"
                events.append(f"🎯 {symbol} TP2 hit @ {price:.8g}")
            elif not sig.get("tp1_hit") and price >= tp1:
                sig["tp1_hit"] = True
                sig["stop"] = entry  # Breakeven SL
                event_text = "TP1_HIT_BE_STOP"
                events.append(f"✅ {symbol} TP1 hit @ {price:.8g} (SL moved to Breakeven)")

        con.execute(
            "UPDATE signals SET status = ?, last_price = ?, event = ?, payload_json = ? WHERE id = ?",
            (status, price, event_text, json.dumps(sig), r["id"]),
        )

    # 2. Persistent Paper Trades আপডেট
    pt_rows = con.execute("SELECT * FROM paper_trades WHERE symbol = ? AND status = 'OPEN'", (symbol,)).fetchall()
    for pt in pt_rows:
        entry = float(pt["entry"])
        stop = float(pt["stop"])
        tp1 = float(pt["tp1"])
        tp2 = float(pt["target"])
        qty = float(pt["qty"])
        tp1_closed = int(pt["tp1_closed"])
        realized = float(pt["realized_pnl"])

        if price <= stop:
            rem_qty = qty * (0.5 if tp1_closed else 1.0)
            pnl = (price - entry) * rem_qty
            fee = (price * rem_qty) * fee_rate
            total_pnl = realized + pnl - fee
            con.execute(
                "UPDATE paper_trades SET status = 'CLOSED', realized_pnl = ?, closed_at = ?, exit_reason = 'STOP_LOSS' WHERE id = ?",
                (total_pnl, now, pt["id"]),
            )
            events.append(f"📉 Paper {symbol} closed @ SL ({price:.8g}) | PnL: {total_pnl:+.2f} USDT")
        elif price >= tp2:
            rem_qty = qty * (0.5 if tp1_closed else 1.0)
            pnl = (price - entry) * rem_qty
            fee = (price * rem_qty) * fee_rate
            total_pnl = realized + pnl - fee
            con.execute(
                "UPDATE paper_trades SET status = 'CLOSED', realized_pnl = ?, closed_at = ?, exit_reason = 'TP2' WHERE id = ?",
                (total_pnl, now, pt["id"]),
            )
            events.append(f"💰 Paper {symbol} closed @ TP2 ({price:.8g}) | PnL: {total_pnl:+.2f} USDT")
        elif not tp1_closed and price >= tp1:
            half_qty = qty * 0.5
            pnl_part = (price - entry) * half_qty
            fee_part = (price * half_qty) * fee_rate
            new_realized = realized + pnl_part - fee_part
            con.execute(
                "UPDATE paper_trades SET tp1_closed = 1, stop = ?, realized_pnl = ? WHERE id = ?",
                (entry, new_realized, pt["id"]),
            )
            events.append(f"⚡ Paper {symbol} 50% booked @ TP1 ({price:.8g}), SL -> BE")

    con.commit()
    for ev in events:
        send_telegram_alert(ev)
    return events


def backtest_mtf(
    entry_df: pd.DataFrame,
    trend_df: pd.DataFrame,
    entry_tf: str = "1h",
    trend_tf: str = "1d",
    fee_pct: float = 0.1,
) -> dict[str, Any]:
    if entry_df is None or len(entry_df) < 80 or trend_df is None or len(trend_df) < 55:
        return {
            "trade_count": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "net_pnl": 0.0,
            "max_drawdown_pct": 0.0,
            "trades": [],
        }

    htf_bias = trend_state_from_frame(trend_df)
    if htf_bias == "BEARISH":
        return {
            "trade_count": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "net_pnl": 0.0,
            "max_drawdown_pct": 0.0,
            "trades": [],
        }

    trades = []
    equity = 1000.0
    peak = 1000.0
    max_dd = 0.0
    gross_profit = 0.0
    gross_loss = 0.0

    for i in range(55, len(entry_df) - 1):
        sub = entry_df.iloc[: i + 1]
        smc = analyze_smc(sub)
        if smc["pd_zone"] != "DISCOUNT" or not smc["volume_ok"]:
            continue
        if smc["candle_pattern"] == "NONE":
            continue

        entry = float(entry_df["close"].iloc[i])
        stop = float(entry_df["low"].iloc[max(0, i - 5) : i + 1].min()) * 0.996
        if stop >= entry:
            continue
        risk = entry - stop
        target = entry + (2.0 * risk)

        # পরবর্তী ক্যান্ডেলগুলোতে SL বা TP হিট হয়েছে কি না দেখা
        exit_price = None
        reason = "TIME_EXIT"
        for j in range(i + 1, min(len(entry_df), i + 25)):
            low_j = float(entry_df["low"].iloc[j])
            high_j = float(entry_df["high"].iloc[j])
            if low_j <= stop:
                exit_price = stop
                reason = "SL"
                break
            if high_j >= target:
                exit_price = target
                reason = "TP"
                break
        if exit_price is None:
            exit_price = float(entry_df["close"].iloc[min(len(entry_df) - 1, i + 24)])

        pos_usdt = 100.0
        qty = pos_usdt / entry
        gross_pnl = (exit_price - entry) * qty
        fees = (pos_usdt + exit_price * qty) * (fee_pct / 100.0)
        net = gross_pnl - fees

        equity += net
        peak = max(peak, equity)
        dd_pct = ((peak - equity) / peak) * 100.0 if peak > 0 else 0.0
        max_dd = max(max_dd, dd_pct)

        if net > 0:
            gross_profit += net
        else:
            gross_loss += abs(net)

        trades.append(
            {
                "Entry Time": datetime.fromtimestamp(float(entry_df["timestamp"].iloc[i]) / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M"),
                "Pattern": smc["candle_pattern"],
                "Entry": round(entry, 8),
                "SL": round(stop, 8),
                "TP": round(target, 8),
                "Exit": round(exit_price, 8),
                "Reason": reason,
                "Net PnL (USDT)": round(net, 2),
            }
        )

    wins = sum(1 for t in trades if t["Net PnL (USDT)"] > 0)
    trade_count = len(trades)
    win_rate = (wins / trade_count) * 100.0 if trade_count else 0.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0)
    net_pnl = equity - 1000.0

    return {
        "trade_count": trade_count,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "net_pnl": net_pnl,
        "max_drawdown_pct": max_dd,
        "trades": trades,
    }
