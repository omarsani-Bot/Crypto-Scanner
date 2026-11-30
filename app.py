### `app.py`

```python
import asyncio
import json
import logging
import os
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import ccxt
import numpy as np
import pandas as pd
import requests
import websockets


# ----------------------------- Configuration -----------------------------

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("kucoin-paper")

DB_PATH = os.getenv("DB_PATH", "paper_trading.db")
SYMBOLS = [s.strip() for s in os.getenv(
    "SYMBOLS", "BTC/USDT,ETH/USDT"
).split(",") if s.strip()]

TIMEFRAMES = ["5m", "15m", "1h", "4h", "1d"]
ENTRY_TF = os.getenv("ENTRY_TIMEFRAME", "15m")
SCAN_SECONDS = int(os.getenv("SCAN_SECONDS", "60"))
MIN_CONFIRMATIONS = int(os.getenv("MIN_CONFIRMATIONS", "4"))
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


# ----------------------------- Persistence ------------------------------

def db():
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with db() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS state (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            status TEXT NOT NULL,
            entry REAL NOT NULL,
            quantity REAL NOT NULL,
            stop_loss REAL NOT NULL,
            take_profit REAL NOT NULL,
            opened_at TEXT NOT NULL,
            closed_at TEXT,
            exit_price REAL,
            pnl REAL DEFAULT 0,
            reason TEXT
        );

        CREATE TABLE IF NOT EXISTS signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            candle_time TEXT NOT NULL,
            score INTEGER NOT NULL,
            reasons TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(symbol, timeframe, candle_time)
        );
        """)

        row = con.execute(
            "SELECT value FROM state WHERE key='cash'"
        ).fetchone()

        if row is None:
            con.execute(
                "INSERT INTO state(key, value) VALUES('cash', ?)",
                (str(PAPER_START_USDT),),
            )


def get_cash() -> float:
    with db() as con:
        row = con.execute(
            "SELECT value FROM state WHERE key='cash'"
        ).fetchone()
        return float(row["value"])


def set_cash(value: float):
    with db() as con:
        con.execute(
            "INSERT INTO state(key, value) VALUES('cash', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(value),),
        )


def open_positions():
    with db() as con:
        return con.execute(
            "SELECT * FROM trades WHERE status='OPEN'"
        ).fetchall()


# ------------------------------- Alerts ----------------------------------

def telegram(message: str):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return

    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": message},
            timeout=10,
        ).raise_for_status()
    except requests.RequestException:
        log.exception("Telegram alert failed")


# ---------------------------- Market data --------------------------------

def fetch_ohlcv(symbol: str, timeframe: str, limit=300) -> pd.DataFrame:
    rows = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(
        rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()

    previous_close = d["close"].shift(1)
    true_range = pd.concat(
        [
            d["high"] - d["low"],
            (d["high"] - previous_close).abs(),
            (d["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    d["atr"] = true_range.rolling(14).mean()
    d["volume_sma"] = d["volume"].rolling(20).mean()
    return d


# -------------------------- Strategy features ----------------------------

def candle_pattern(row, previous) -> Optional[str]:
    body = abs(row.close - row.open)
    candle_range = max(row.high - row.low, 1e-12)
    lower_wick = min(row.open, row.close) - row.low
    upper_wick = row.high - max(row.open, row.close)

    bullish_engulfing = (
        previous.close < previous.open
        and row.close > row.open
        and row.open <= previous.close
        and row.close >= previous.open
    )

    hammer = (
        lower_wick >= 2 * max(body, 1e-12)
        and upper_wick <= candle_range * 0.25
        and row.close > row.open
    )

    if bullish_engulfing:
        return "bullish_engulfing"
    if hammer:
        return "hammer"
    return None


def mtf_bullish(frames: dict) -> bool:
    """Higher timeframes must be bullish; entry timeframe is checked separately."""
    higher = ["1h", "4h", "1d"]
    available = []

    for tf in higher:
        frame = frames.get(tf)
        if frame is None or len(frame) < 60:
            continue

        row = add_indicators(frame).iloc[-2]  # last completed candle
        available.append(row.close > row.ema20 and row.ema20 > row.ema50)

    return bool(available) and all(available)


def build_buy_signal(frames: dict):
    df = frames.get(ENTRY_TF)
    if df is None or len(df) < 60:
        return None

    d = add_indicators(df)
    row = d.iloc[-2]       # avoid using the currently forming candle
    previous = d.iloc[-3]

    if pd.isna(row.atr) or pd.isna(row.volume_sma):
        return None

    # Premium/discount proxy: lower half of recent 50-candle dealing range.
    lookback = d.iloc[-52:-2]
    dealing_high = float(lookback["high"].max())
    dealing_low = float(lookback["low"].min())
    midpoint = (dealing_high + dealing_low) / 2
    in_discount = row.close <= midpoint

    # SMC proxies: recent structure break and a mitigated bullish displacement zone.
    prior_high = float(d["high"].iloc[-22:-2].max())
    structure_break = row.close > prior_high

    # Simple bullish displacement candle; later candle revisits its range.
    recent = d.iloc[-12:-2]
    bullish_displacement = recent[
        (recent["close"] > recent["open"])
        & ((recent["close"] - recent["open"]) > recent["atr"] * 0.5)
    ]
    mitigation = False
    if not bullish_displacement.empty:
        zone = bullish_displacement.iloc[-1]
        later = d.iloc[-2]
        mitigation = later.low <= zone.close and later.close > zone.open

    pattern = candle_pattern(row, previous)
    volume_ok = row.volume > row.volume_sma
    trend_ok = row.close > row.ema20
    aligned = mtf_bullish(frames)

    checks = {
        "structure_break": structure_break,
        "mitigation": mitigation,
        "discount": in_discount,
        "volume": volume_ok,
        "candle_pattern": pattern is not None,
        "mtf_alignment": aligned,
        "ema_trend": trend_ok,
    }

    score = sum(bool(v) for v in checks.values())
    if score < MIN_CONFIRMATIONS:
        return None

    # Avoid chasing unusually extended prices.
    if row.close > row.ema20 + 3 * row.atr:
        return None

    return {
        "symbol": None,
        "timeframe": ENTRY_TF,
        "timestamp": row.timestamp.isoformat(),
        "entry": float(row.close),
        "atr": float(row.atr),
        "score": score,
        "reasons": [k for k, v in checks.items() if v],
        "pattern": pattern,
    }


# --------------------------- Paper trading -------------------------------

def already_open(symbol: str) -> bool:
    with db() as con:
        return con.execute(
            "SELECT 1 FROM trades WHERE symbol=? AND status='OPEN'",
            (symbol,),
        ).fetchone() is not None


def record_signal(symbol: str, signal: dict) -> bool:
    """Returns False for a duplicate signal candle."""
    with db() as con:
        cursor = con.execute(
            """INSERT OR IGNORE INTO signals
               (symbol, timeframe, candle_time, score, reasons, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                symbol,
                signal["timeframe"],
                signal["timestamp"],
                signal["score"],
                json.dumps(signal["reasons"]),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        return cursor.rowcount == 1


def open_paper_trade(symbol: str, signal: dict):
    if already_open(symbol):
        return

    entry = signal["entry"]
    atr = signal["atr"]

    stop_loss = entry - 1.5 * atr
    take_profit = entry + 3.0 * atr
    risk_amount = get_cash() * RISK_PER_TRADE
    quantity = risk_amount / max(entry - stop_loss, 1e-12)

    # Spot paper account cannot spend more cash than it has.
    quantity = min(quantity, get_cash() / entry)
    if quantity <= 0:
        return

    with db() as con:
        con.execute(
            """INSERT INTO trades
               (symbol, timeframe, status, entry, quantity, stop_loss,
                take_profit, opened_at)
               VALUES (?, ?, 'OPEN', ?, ?, ?, ?, ?)""",
            (
                symbol, signal["timeframe"], entry, quantity,
                stop_loss, take_profit, datetime.now(timezone.utc).isoformat(),
            ),
        )

    message = (
        f"📈 PAPER BUY {symbol} ({signal['timeframe']})\n"
        f"Entry: {entry:.6g}\nSL: {stop_loss:.6g}\n"
        f"TP: {take_profit:.6g}\n"
        f"Score: {signal['score']}\n"
        f"Reasons: {', '.join(signal['reasons'])}"
    )
    log.info(message.replace("\n", " | "))
    telegram(message)


def close_paper_trade(position, exit_price: float, reason: str):
    quantity = float(position["quantity"])
    entry = float(position["entry"])
    pnl = (exit_price - entry) * quantity

    with db() as con:
        con.execute(
            """UPDATE trades
               SET status='CLOSED', closed_at=?, exit_price=?, pnl=?, reason=?
               WHERE id=? AND status='OPEN'""",
            (
                datetime.now(timezone.utc).isoformat(),
                exit_price,
                pnl,
                reason,
                position["id"],
            ),
        )

    set_cash(get_cash() + pnl)

    msg = (
        f"🔔 PAPER EXIT {position['symbol']}\n"
        f"Reason: {reason}\nExit: {exit_price:.6g}\n"
        f"PnL: {pnl:.2f} USDT"
    )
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


# ------------------------------ Auto scan --------------------------------

async def scan_once():
    for symbol in SYMBOLS:
        try:
            frames = {}
            for timeframe in TIMEFRAMES:
                frames[timeframe] = await asyncio.to_thread(
                    fetch_ohlcv, symbol, timeframe
                )

            signal = build_buy_signal(frames)
            if signal:
                signal["symbol"] = symbol
                if record_signal(symbol, signal):
                    await asyncio.to_thread(open_paper_trade, symbol, signal)

        except Exception:
            log.exception("Scan failed for %s", symbol)


async def scanner_worker():
    while True:
        await scan_once()
        await asyncio.sleep(SCAN_SECONDS)


# -------------------------- KuCoin WebSocket -----------------------------

async def websocket_worker():
    """
    KuCoin public WebSocket ticker stream.
    Scanner/SLTP REST fallback remains active if WebSocket disconnects.
    """
    while True:
        try:
            bullet = await asyncio.to_thread(exchange.public_get_bullet_public)
            data = bullet["data"]
            server = data["instanceServers"][0]["endpoint"]
            token = data["token"]

            url = f"{server}?token={token}"
            async with websockets.connect(
                url, ping_interval=None, close_timeout=5
            ) as ws:
                ping_interval = int(data["instanceServers"][0]["pingInterval"]) / 1000

                for symbol in SYMBOLS:
                    kucoin_symbol = symbol.replace("/", "-")
                    await ws.send(json.dumps({
                        "id": str(int(time.time() * 1000)),
                        "type": "subscribe",
                        "topic": f"/market/ticker:{kucoin_symbol}",
                        "privateChannel": False,
                        "response": True,
                    }))

                async def heartbeat():
                    while True:
                        await asyncio.sleep(ping_interval * 0.7)
                        await ws.send(json.dumps({
                            "id": str(int(time.time() * 1000)),
                            "type": "ping",
                        }))

                heartbeat_task = asyncio.create_task(heartbeat())
                try:
                    async for raw in ws:
                        message = json.loads(raw)
                        if message.get("type") == "message":
                            data = message.get("data", {})
                            log.debug(
                                "WS %s last=%s",
                                message.get("topic"),
                                data.get("price"),
                            )
                finally:
                    heartbeat_task.cancel()

        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("WebSocket disconnected; retrying")
            await asyncio.sleep(5)


# ------------------------------ Backtest ---------------------------------

def backtest_mtf(symbol: str, entry_tf: str = "15m", limit: int = 1000):
    """
    Basic long-only MTF backtest.
    Uses completed higher-timeframe candles only; results are illustrative.
    """
    frames = {
        tf: fetch_ohlcv(symbol, tf, limit=limit)
        for tf in TIMEFRAMES
    }

    entry = add_indicators(frames[entry_tf])
    higher = {}

    for tf in ["1h", "4h", "1d"]:
        h = add_indicators(frames[tf])
        h = h.set_index("timestamp")
        higher[tf] = h

    cash = PAPER_START_USDT
    equity = cash
    position = None
    trades = []

    for i in range(60, len(entry) - 1):
        row = entry.iloc[i]
        previous = entry.iloc[i - 1]

        if pd.isna(row.atr) or pd.isna(row.volume_sma):
            continue

        timestamp = row.timestamp
        aligned = True

        # As-of join behavior: only use higher timeframe candles closed by this time.
        for tf in ["1h
