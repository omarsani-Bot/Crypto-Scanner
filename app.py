import asyncio
import json
import logging
import os
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional

import ccxt
import pandas as pd
import requests
import websockets

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("kucoin-paper")

DB_PATH = os.getenv("DB_PATH", "paper_trading.db")
SYMBOLS = [s.strip() for s in os.getenv("SYMBOLS", "BTC/USDT,ETH/USDT").split(",") if s.strip()]
TIMEFRAMES = ["5m", "15m", "1h", "4h", "1d"]
ENTRY_TF = os.getenv("ENTRY_TIMEFRAME", "15m")
SCAN_SECONDS = max(10, int(os.getenv("SCAN_SECONDS", "60")))
MIN_CONFIRMATIONS = max(1, int(os.getenv("MIN_CONFIRMATIONS", "4")))
PAPER_START_USDT = float(os.getenv("PAPER_START_USDT", "10000"))
RISK_PER_TRADE = float(os.getenv("RISK_PER_TRADE", "0.01"))

if ENTRY_TF not in TIMEFRAMES:
    raise ValueError(f"ENTRY_TIMEFRAME must be one of {TIMEFRAMES}")

exchange = ccxt.kucoin({
    "apiKey": os.getenv("KUCOIN_API_KEY", ""),
    "secret": os.getenv("KUCOIN_API_SECRET", ""),
    "password": os.getenv("KUCOIN_API_PASSPHRASE", ""),
    "enableRateLimit": True,
})

# FIX 1: db() এখন ঠিকমতো close হয় + thread-safe
@contextmanager
def db():
    con = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()

def init_db():
    with db() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL, status TEXT NOT NULL, entry REAL NOT NULL,
            quantity REAL NOT NULL, stop_loss REAL NOT NULL, take_profit REAL NOT NULL,
            opened_at TEXT NOT NULL, closed_at TEXT, exit_price REAL,
            pnl REAL DEFAULT 0, reason TEXT
        );
        CREATE TABLE IF NOT EXISTS signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL, candle_time TEXT NOT NULL, score INTEGER NOT NULL,
            reasons TEXT NOT NULL, created_at TEXT NOT NULL,
            UNIQUE(symbol, timeframe, candle_time)
        );
        """)
        row = con.execute("SELECT value FROM state WHERE key='cash'").fetchone()
        if row is None:
            con.execute("INSERT INTO state(key,value) VALUES('cash',?)", (str(PAPER_START_USDT),))

def get_cash() -> float:
    with db() as con:
        row = con.execute("SELECT value FROM state WHERE key='cash'").fetchone()
        return float(row["value"]) if row else PAPER_START_USDT

def set_cash(value: float):
    with db() as con:
        con.execute(
            "INSERT INTO state(key,value) VALUES('cash',?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(value),),
        )

def open_positions():
    with db() as con:
        return con.execute("SELECT * FROM trades WHERE status='OPEN'").fetchall()

def telegram(message: str):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": message}, timeout=10,
        )
        r.raise_for_status()
    except requests.RequestException:
        log.exception("Telegram alert failed")

def fetch_ohlcv(symbol: str, timeframe: str, limit: int = 300) -> pd.DataFrame:
    rows = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    if df.empty:
        raise ValueError(f"No OHLCV data for {symbol} {timeframe}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()
    prev = d["close"].shift(1)
    tr = pd.concat([
        d["high"] - d["low"],
        (d["high"] - prev).abs(),
        (d["low"] - prev).abs(),
    ], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d["volume_sma"] = d["volume"].rolling(20).mean()
    return d

def candle_pattern(row, previous) -> Optional[str]:
    body = abs(row.close - row.open)
    rng = max(row.high - row.low, 1e-12)
    lower_wick = min(row.open, row.close) - row.low
    upper_wick = row.high - max(row.open, row.close)
    engulfing = (previous.close < previous.open and row.close > row.open
                 and row.open <= previous.close and row.close >= previous.open)
    hammer = (lower_wick >= 2 * max(body, 1e-12) and upper_wick <= rng * 0.25 and row.close > row.open)
    if engulfing:
        return "bullish_engulfing"
    if hammer:
        return "hammer"
    return None

def mtf_bullish(frames: dict) -> bool:
    results = []
    for tf in ["1h", "4h", "1d"]:
        frame = frames.get(tf)
        if frame is None or len(frame) < 60:
            continue
        data = add_indicators(frame)
        row = data.iloc[-2]
        if pd.isna(row.ema50):
            continue
        results.append(row.close > row.ema20 and row.ema20 > row.ema50)
    return bool(results) and all(results)

def build_buy_signal(frames: dict):
    frame = frames.get(ENTRY_TF)
    if frame is None or len(frame) < 60:
        return None
    data = add_indicators(frame)
    row = data.iloc[-2]
    previous = data.iloc[-3]
    if pd.isna(row.atr) or pd.isna(row.volume_sma):
        return None
    lookback = data.iloc[-52:-2]
    if lookback.empty:
        return None
    dealing_high = float(lookback["high"].max())
    dealing_low = float(lookback["low"].min())
    midpoint = (dealing_high + dealing_low) / 2
    in_discount = row.close <= midpoint
    prior_high = float(data["high"].iloc[-22:-2].max())
    structure_break = row.close > prior_high
    recent = data.iloc[-12:-2]
    displacement = recent[(recent["close"] > recent["open"]) & ((recent["close"] - recent["open"]) > recent["atr"] * 0.5)]
    mitigation = False
    if not displacement.empty:
        zone = displacement.iloc[-1]
        mitigation = row.low <= zone.close and row.close > zone.open
    pattern = candle_pattern(row, previous)
    checks = {
        "structure_break": structure_break,
        "mitigation": mitigation,
        "discount": in_discount,
        "volume": row.volume > row.volume_sma,
        "candle_pattern": pattern is not None,
        "mtf_alignment": mtf_bullish(frames),
        "ema_trend": row.close > row.ema20,
    }
    score = sum(bool(v) for v in checks.values())
    if score < MIN_CONFIRMATIONS:
        return None
    if row.close > row.ema20 + 3 * row.atr:
        return None
    return {
        "timeframe": ENTRY_TF, "timestamp": row.timestamp.isoformat(),
        "entry": float(row.close), "atr": float(row.atr), "score": score,
        "reasons": [k for k, v in checks.items() if v], "pattern": pattern,
    }

def already_open(symbol: str) -> bool:
    with db() as con:
        return con.execute(
            "SELECT 1 FROM trades WHERE symbol=? AND status='OPEN'", (symbol,)
        ).fetchone() is not None

def record_signal(symbol: str, signal: dict) -> bool:
    with db() as con:
        cur = con.execute(
            "INSERT OR IGNORE INTO signals (symbol,timeframe,candle_time,score,reasons,created_at) VALUES (?,?,?,?,?,?)",
            (symbol, signal["timeframe"], signal["timestamp"], signal["score"],
             json.dumps(signal["reasons"]), datetime.now(timezone.utc).isoformat()),
        )
        return cur.rowcount == 1

# FIX 2: Cash এখন Trade খোলার সময় কাটা হয়, বন্ধের সময় Cost + PnL ফেরত আসে
def open_paper_trade(symbol: str, signal: dict):
    if already_open(symbol):
        return
    cash = get_cash()
    if cash <= 0:
        log.warning("No paper cash available")
        return
    entry = signal["entry"]
    atr = signal["atr"]
    stop_loss = entry - 1.5 * atr
    take_profit = entry + 3.0 * atr
    risk_amount = cash * RISK_PER_TRADE
    quantity = risk_amount / max(entry - stop_loss, 1e-12)
    quantity = min(quantity, cash / entry)
    if quantity <= 0:
        return
    cost = entry * quantity
    with db() as con:
        con.execute(
            "INSERT INTO trades (symbol,timeframe,status,entry,quantity,stop_loss,take_profit,opened_at) VALUES (?,?, 'OPEN',?,?,?,?,?)",
            (symbol, signal["timeframe"], entry, quantity, stop_loss, take_profit,
             datetime.now(timezone.utc).isoformat()),
        )
    set_cash(cash - cost)
    msg = (f"📈 PAPER BUY {symbol} ({signal['timeframe']})\nEntry: {entry:.6g}\nSL: {stop_loss:.6g}\nTP: {take_profit:.6g}\nScore: {signal['score']}\nReasons: {', '.join(signal['reasons'])}")
    log.info(msg.replace("\n", " | "))
    telegram(msg)

def close_paper_trade(position, exit_price: float, reason: str):
    quantity = float(position["quantity"])
    entry = float(position["entry"])
    pnl = (exit_price - entry) * quantity
    cost = entry * quantity
    with db() as con:
        cur = con.execute(
            "UPDATE trades SET status='CLOSED', closed_at=?, exit_price=?, pnl=?, reason=? WHERE id=? AND status='OPEN'",
            (datetime.now(timezone.utc).isoformat(), exit_price, pnl, reason, position["id"]),
        )
        if cur.rowcount == 0:
            return
    # Cost ফেরত + PnL যোগ
    set_cash(get_cash() + cost + pnl)
    msg = (f"🔔 PAPER EXIT {position['symbol']}\nReason: {reason}\nExit: {exit_price:.6g}\nPnL: {pnl:.2f} USDT")
    log.info(msg.replace("\n", " | "))
    telegram(msg)

def check_sl_tp():
    for position in open_positions():
        try:
            ticker = exchange.fetch_ticker(position["symbol"])
            price = float(ticker["last"])
            if price <= float(position["stop_loss"]):
                close_paper_trade(position, price, "stop_loss")
            elif price >= float(position["take_profit"]):
                close_paper_trade(position, price, "take_profit")
        except Exception:
            log.exception("SL/TP check failed for %s", position["symbol"])

async def sl_tp_worker():
    while True:
        await asyncio.to_thread(check_sl_tp)
        await asyncio.sleep(5)

async def scan_once():
    for symbol in SYMBOLS:
        try:
            frames = {}
            for tf in TIMEFRAMES:
                frames[tf] = await asyncio.to_thread(fetch_ohlcv, symbol, tf)
            signal = build_buy_signal(frames)
            if signal and record_signal(symbol, signal):
                await asyncio.to_thread(open_paper_trade, symbol, signal)
        except Exception:
            log.exception("Scan failed for %s", symbol)

async def scanner_worker():
    while True:
        await scan_once()
        await asyncio.sleep(SCAN_SECONDS)

async def websocket_worker():
    while True:
        heartbeat_task = None
        try:
            bullet = await asyncio.to_thread(exchange.public_get_bullet_public)
            data = bullet["data"]
            instance = data["instanceServers"][0]
            url = f"{instance['endpoint']}?token={data['token']}"
            ping_interval = max(1, int(instance["pingInterval"]) / 1000)
            async with websockets.connect(url, ping_interval=None, close_timeout=5) as ws:
                for symbol in SYMBOLS:
                    kucoin_symbol = symbol.replace("/", "-")
                    await ws.send(json.dumps({
                        "id": str(int(time.time() * 1000)), "type": "subscribe",
                        "topic": f"/market/ticker:{kucoin_symbol}",
                        "privateChannel": False, "response": True,
                    }))

                async def heartbeat():
                    while True:
                        await asyncio.sleep(ping_interval * 0.7)
                        await ws.send(json.dumps({"id": str(int(time.time() * 1000)), "type": "ping"}))

                heartbeat_task = asyncio.create_task(heartbeat())
                async for raw in ws:
                    message = json.loads(raw)
                    if message.get("type") == "message":
                        ticker = message.get("data", {})
                        log.debug("WS %s last=%s", message.get("topic"), ticker.get("price"))
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("WebSocket disconnected; retrying in 5 seconds")
            await asyncio.sleep(5)
        finally:
            if heartbeat_task:
                heartbeat_task.cancel()
                try:
                    await heartbeat_task
                except asyncio.CancelledError:
                    pass

# FIX 3: Backtest সম্পূর্ণ করা হলো - এখন Trade Execute + Result Return করে
def backtest_mtf(symbol: str, entry_tf: Optional[str] = None, limit: int = 1000):
    entry_tf = entry_tf or ENTRY_TF
    if entry_tf not in TIMEFRAMES:
        raise ValueError(f"entry_tf must be one of {TIMEFRAMES}")
    frames = {tf: fetch_ohlcv(symbol, tf, limit) for tf in TIMEFRAMES}
    entry = add_indicators(frames[entry_tf]).reset_index(drop=True)
    higher_frames = {}
    for tf in ["1h", "4h", "1d"]:
        higher_frames[tf] = add_indicators(frames[tf]).sort_values("timestamp")

    cash = PAPER_START_USDT
    position = None
    trades = []
    wins = 0

    for i in range(60, len(entry) - 1):
        row = entry.iloc[i]
        nxt = entry.iloc[i + 1]
        if pd.isna(row.atr) or pd.isna(row.volume_sma):
            continue

        # Open position এর SL/TP Check - পরের Candle এর High/Low দিয়ে
        if position:
            if nxt["low"] <= position["stop_loss"]:
                pnl = (position["stop_loss"] - position["entry"]) * position["quantity"]
                cash += position["cost"] + pnl
                trades.append({**position, "exit": position["stop_loss"], "pnl": pnl, "reason": "stop_loss"})
                if pnl > 0:
                    wins += 1
                position = None
            elif nxt["high"] >= position["take_profit"]:
                pnl = (position["take_profit"] - position["entry"]) * position["quantity"]
                cash += position["cost"] + pnl
                trades.append({**position, "exit": position["take_profit"], "pnl": pnl, "reason": "take_profit"})
                if pnl > 0:
                    wins += 1
                position = None
            continue

        # MTF Alignment - Lookahead ছাড়া, শুধু অতীত Candle দিয়ে
        aligned_results = []
        for tf, higher in higher_frames.items():
            closed = higher[higher["timestamp"] <= row.timestamp]
            if closed.empty:
                continue
            hrow = closed.iloc[-1]
            if pd.isna(hrow.ema50):
                continue
            aligned_results.append(hrow.close > hrow.ema20 and hrow.ema20 > hrow.ema50)
        aligned = bool(aligned_results) and all(aligned_results)

        lookback = entry.iloc[max(0, i - 50):i]
        midpoint = (lookback["high"].max() + lookback["low"].min()) / 2
        in_discount = row.close <= midpoint
        prior_high = float(entry["high"].iloc[max(0, i - 20):i].max())
        structure_break = row.close > prior_high
        volume_ok = row.volume > row.volume_sma
        ema_ok = row.close > row.ema20

        score = sum([structure_break, in_discount, volume_ok, aligned, ema_ok])
        if score < MIN_CONFIRMATIONS:
            continue
        if row.close > row.ema20 + 3 * row.atr:
            continue

        # Entry হবে পরের Candle এর Open-এ - Lookahead Bias ঠিক করা হলো
        entry_price = float(nxt["open"])
        sl = entry_price - 1.5 * float(row.atr)
        tp = entry_price + 3.0 * float(row.atr)
        risk_amount = cash * RISK_PER_TRADE
        qty = risk_amount / max(entry_price - sl, 1e-12)
        qty = min(qty, cash / entry_price)
        if qty <= 0:
            continue
        cost = entry_price * qty
        cash -= cost
        position = {"entry": entry_price, "quantity": qty, "cost": cost,
                    "stop_loss": sl, "take_profit": tp, "opened_at": str(nxt["timestamp"])}

    # শেষে Open Position থাকলে Market Price-এ Close
    if position:
        last_price = float(entry.iloc[-1]["close"])
        pnl = (last_price - position["entry"]) * position["quantity"]
        cash += position["cost"] + pnl
        trades.append({**position, "exit": last_price, "pnl": pnl, "reason": "end_of_data"})
        if pnl > 0:
            wins += 1

    total_pnl = cash - PAPER_START_USDT
    gross_profit = sum(t["pnl"] for t in trades if t["pnl"] > 0)
    gross_loss = abs(sum(t["pnl"] for t in trades if t["pnl"] < 0))
    return {
        "trade_count": len(trades),
        "win_rate": (wins / len(trades) * 100) if trades else 0,
        "profit_factor": (gross_profit / gross_loss) if gross_loss > 0 else float("inf"),
        "net_pnl": total_pnl,
        "final_cash": cash,
        "trades": trades,
    }

# FIX 4: Entry Point - এটা ছাড়া python app.py চালালে কিছুই হতো না
async def main():
    init_db()
    log.info("Starting workers for %s | ENTRY_TF=%s", SYMBOLS, ENTRY_TF)
    await asyncio.gather(
        scanner_worker(),
        sl_tp_worker(),
        websocket_worker(),
    )

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        log.info("Stopped by user")
