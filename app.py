নিচের `app.py`-টি **Streamlit-ভিত্তিক লাইভ স্পট মার্কেট স্ক্যানার**। এটি সর্বোচ্চ ১০০টি USDT কয়েনের OHLCV ডেটা পরীক্ষা করে Price Action ও SMC-ভিত্তিক **BUY setup** দেখায়। এতে পেপার ট্রেড, টেলিগ্রাম বা বাড়তি সেটিংস নেই।

> **গুরুত্বপূর্ণ:** BUY signal কোনো লাভের নিশ্চয়তা বা অর্ডার নয়। কোডটি অর্ডার পাঠায় না; লাইভ মার্কেট ডেটা থেকে সম্ভাব্য setup দেখায়।

```python
# app.py
# Run: streamlit run app.py
# Dependency: pip install streamlit ccxt pandas numpy

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import ccxt
import numpy as np
import pandas as pd
import streamlit as st


# ---------------------------- App configuration ----------------------------

st.set_page_config(
    page_title="Live PA + SMC Scanner",
    page_icon="📊",
    layout="wide",
)

EXCHANGE_ID = "kucoin"
TIMEFRAME = "15m"
CANDLE_LIMIT = 220
MAX_COINS = 100
WORKERS = 8
QUOTE = "/USDT"

# Conservative, fixed defaults. These are intentionally not exposed as UI settings.
MIN_QUOTE_VOLUME_USDT = 100_000
MIN_SCORE = 5


# ---------------------------- Exchange helpers -----------------------------

@st.cache_resource
def get_exchange() -> ccxt.Exchange:
    exchange_class = getattr(ccxt, EXCHANGE_ID)
    exchange = exchange_class({
        "enableRateLimit": True,
        "timeout": 20_000,
        "options": {"defaultType": "spot"},
    })
    exchange.load_markets()
    return exchange


@st.cache_data(ttl=60, show_spinner=False)
def get_market_symbols() -> list[str]:
    exchange = get_exchange()
    symbols: list[str] = []

    for symbol, market in exchange.markets.items():
        if (
            market.get("spot")
            and market.get("active") is not False
            and symbol.endswith(QUOTE)
            and market.get("quote") == "USDT"
            and market.get("base") != "USDT"
        ):
            symbols.append(symbol)

    return sorted(set(symbols))


def fetch_ohlcv(symbol: str) -> tuple[str, pd.DataFrame | None, str | None]:
    """Fetch candles and discard the currently forming candle."""
    try:
        exchange = get_exchange()
        rows = exchange.fetch_ohlcv(
            symbol,
            timeframe=TIMEFRAME,
            limit=CANDLE_LIMIT,
        )

        if not rows or len(rows) < 80:
            return symbol, None, "পর্যাপ্ত candle নেই"

        df = pd.DataFrame(
            rows,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )

        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna().reset_index(drop=True)

        # Exchange-এর সর্বশেষ candle চলমান থাকতে পারে; কেবল বন্ধ candle বিশ্লেষণ।
        if len(df) > 1:
            df = df.iloc[:-1].reset_index(drop=True)

        if len(df) < 60:
            return symbol, None, "বন্ধ candle পর্যাপ্ত নেই"

        return symbol, df, None

    except Exception as exc:
        return symbol, None, str(exc)


# ------------------------------- Analysis ----------------------------------

def calculate_atr(df: pd.DataFrame, period: int = 14) -> float:
    previous_close = df["close"].shift(1)

    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    value = true_range.rolling(period).mean().iloc[-1]
    return float(value) if pd.notna(value) else 0.0


def analyze_symbol(symbol: str, df: pd.DataFrame) -> dict[str, Any] | None:
    """
    Closed-candle analysis:
    - Price action: bullish engulfing / hammer / breakout
    - SMC-style structure: swing break, bullish order-block zone,
      and discount-zone check
    These are algorithmic heuristics, not institutional order-flow data.
    """
    if len(df) < 60:
        return None

    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    v = df["volume"].to_numpy(dtype=float)

    last = len(df) - 1
    close = float(c[last])
    if close <= 0:
        return None

    atr = calculate_atr(df)
    if atr <= 0:
        return None

    score = 0
    reasons: list[str] = []

    # ----- Price action: bullish engulfing -----
    prev_bearish = c[last - 1] < o[last - 1]
    curr_bullish = c[last] > o[last]
    engulfing = (
        prev_bearish
        and curr_bullish
        and o[last] <= c[last - 1]
        and c[last] >= o[last - 1]
    )
    if engulfing:
        score += 2
        reasons.append("Bullish engulfing")

    # ----- Price action: hammer / rejection candle -----
    candle_range = max(h[last] - l[last], 1e-12)
    lower_wick = min(o[last], c[last]) - l[last]
    upper_wick = h[last] - max(o[last], c[last])
    hammer = (
        lower_wick >= candle_range * 0.50
        and upper_wick <= candle_range * 0.25
        and c[last] > l[last] + candle_range * 0.60
    )
    if hammer:
        score += 1
        reasons.append("Bullish rejection")

    # ----- Price action: local breakout with volume confirmation -----
    prior_high = float(np.max(h[last - 20:last]))
    volume_baseline = float(np.mean(v[last - 20:last]))
    breakout = (
        close > prior_high
        and volume_baseline > 0
        and v[last] >= volume_baseline * 1.20
    )
    if breakout:
        score += 2
        reasons.append("20-candle breakout + volume")

    # ----- SMC-style swing structure -----
    # Use earlier candles for swing levels; do not include the signal candle.
    swing_high = float(np.max(h[last - 30:last - 3]))
    swing_low = float(np.min(l[last - 30:last - 3]))

    bullish_structure_break = close > swing_high
    if bullish_structure_break:
        score += 2
        reasons.append("Bullish structure break")

    # ----- Simplified bullish order-block heuristic -----
    # Find the most recent bearish candle before a bullish displacement.
    order_block_low = None
    order_block_high = None
    search_start = max(2, last - 12)

    for i in range(last - 1, search_start - 1, -1):
        bearish_candle = c[i] < o[i]
        displacement = c[i + 1] > h[i] and (c[i + 1] - o[i + 1]) >= 0.5 * atr
        if bearish_candle and displacement:
            order_block_low = float(l[i])
            order_block_high = float(max(o[i], c[i]))
            break

    in_or_near_order_block = (
        order_block_low is not None
        and order_block_high is not None
        and close >= order_block_low
        and close <= order_block_high + 0.25 * atr
    )
    if in_or_near_order_block:
        score += 2
        reasons.append("Bullish OB retest")

    # ----- Premium/discount check -----
    dealing_range = swing_high - swing_low
    discount = (
        dealing_range > 0
        and close <= swing_low + dealing_range * 0.50
    )
    if discount:
        score += 1
        reasons.append("Discount zone")

    # ----- Trend filter -----
    ema20 = float(pd.Series(c).ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(pd.Series(c).ewm(span=50, adjust=False).mean().iloc[-1])
    bullish_trend = close > ema20 and ema20 > ema50
    if bullish_trend:
        score += 1
        reasons.append("EMA trend aligned")

    # Require actual price-action confirmation and SMC confirmation.
    has_price_action = engulfing or hammer or breakout
    has_smc = bullish_structure_break or in_or_near_order_block

    if score < MIN_SCORE or not has_price_action or not has_smc:
        return None

    # Avoid chasing an excessively extended entry.
    if close > ema20 + 2.0 * atr:
        return None

    entry = close
    stop = min(swing_low, entry - 1.5 * atr)

    # Keep risk positive and avoid invalid targets.
    if stop <= 0 or stop >= entry:
        stop = entry - 1.5 * atr

    risk = entry - stop
    if risk <= 0:
        return None

    target_1 = entry + risk * 1.5
    target_2 = entry + risk * 2.5

    return {
        "symbol": symbol,
        "signal": "BUY",
        "timeframe": TIMEFRAME,
        "price": entry,
        "entry": entry,
        "stop": stop,
        "target_1": target_1,
        "target_2": target_2,
        "score": score,
        "reasons": ", ".join(reasons),
        "candle_time": pd.to_datetime(
            int(df["timestamp"].iloc[-1]), unit="ms", utc=True
        ).strftime("%Y-%m-%d %H:%M UTC"),
    }


# ----------------------------- Scan workflow -------------------------------

def scan_market(number_to_scan: int) -> tuple[pd.DataFrame, list[str]]:
    exchange = get_exchange()
    all_symbols = get_market_symbols()

    if not all_symbols:
        raise RuntimeError("কোনো সক্রিয় USDT spot market পাওয়া যায়নি।")

    # Rank by quote volume, then scan the requested number of liquid symbols.
    tickers = exchange.fetch_tickers(all_symbols)
    ranked: list[tuple[str, float]] = []

    for symbol in all_symbols:
        ticker = tickers.get(symbol, {})
        quote_volume = ticker.get("quoteVolume")

        try:
            quote_volume = float(quote_volume or 0)
        except (TypeError, ValueError):
            quote_volume = 0.0

        if quote_volume >= MIN_QUOTE_VOLUME_USDT:
            ranked.append((symbol, quote_volume))

    ranked.sort(key=lambda item: item[1], reverse=True)
    selected = [symbol for symbol, _ in ranked[:number_to_scan]]

    if not selected:
        raise RuntimeError("নির্বাচিত বাজারে পর্যাপ্ত quote volume পাওয়া যায়নি।")

    results: list[dict[str, Any]] = []
    errors: list[str] = []

    with ThreadPoolExecutor(max_workers=min(WORKERS, len(selected))) as pool:
        futures = {
            pool.submit(fetch_ohlcv, symbol): symbol
            for symbol in selected
        }

        for future in as_completed(futures):
            symbol = futures[future]
            try:
                fetched_symbol, candles, error = future.result()
                if error:
                    errors.append(f"{fetched_symbol}: {error}")
                    continue

                if candles is not None:
                    result = analyze_symbol(fetched_symbol, candles)
                    if result:
                        results.append(result)

            except Exception as exc:
                errors.append(f"{symbol}: {exc}")

    results.sort(key=lambda row: row["score"], reverse=True)
    return pd.DataFrame(results), errors


# --------------------------------- UI ---------------------------------------

st.title("📊 Live Price Action + SMC Scanner")
st.caption(
    "KuCoin USDT spot · 15m বন্ধ candle · সর্বোচ্চ ১০০টি কয়েন · "
    "শুধু সম্ভাব্য BUY setup"
)

coin_count = st.number_input(
    "কয়টি কয়েন স্ক্যান করবেন?",
    min_value=1,
    max_value=MAX_COINS,
    value=30,
    step=1,
)

if st.button("🔍 স্ক্যান শুরু করুন", type="primary", use_container_width=True):
    try:
        with st.spinner(f"{int(coin_count)}টি কয়েনের লাইভ ডেটা স্ক্যান হচ্ছে..."):
            signals, errors = scan_market(int(coin_count))

        st.caption(
            f"স্ক্যান সম্পন্ন · {TIMEFRAME} timeframe · "
            f"{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}"
        )

        if signals.empty:
            st.info(
                "এই স্ক্যানে নিয়ম পূরণ করা BUY setup পাওয়া যায়নি। "
                "এটি স্বাভাবিক—শুধু সিগন্যাল পাওয়ার জন্য শর্ত শিথিল করবেন না।"
            )
        else:
            display = signals.copy()
            for col in ["price", "entry", "stop", "target_1", "target_2"]:
                display[col] = display[col].map(
                    lambda value: f"{value:.8g}" if pd.notna(value) else ""
                )

            st.success(f"{len(signals)}টি সম্ভাব্য BUY setup পাওয়া গেছে।")
            st.dataframe(
                display,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "symbol": "কয়েন",
                    "signal": "সিগন্যাল",
                    "timeframe": "টাইমফ্রেম",
                    "price": "সর্বশেষ বন্ধ দাম",
                    "entry": "Entry",
                    "stop": "Stop-loss",
                    "target_1": "Target 1",
                    "target_2": "Target 2",
                    "score": "Score",
                    "reasons": "কারণ",
                    "candle_time": "সিগন্যাল candle",
                },
            )

        if errors:
            with st.expander(f"ডেটা না পাওয়া কয়েন ({len(errors)})"):
                st.write("\n".join(errors[:50]))

    except Exception as exc:
        st.error(f"স্ক্যান ব্যর্থ হয়েছে: {exc}")

st.warning(
    "এটি অর্ডার কার্যকর করে না এবং লাভের নিশ্চয়তা দেয় না। "
    "SMC zone ও setup এখানে OHLCV-ভিত্তিক heuristic; "
    "অর্ডার দেওয়ার আগে নিজে যাচাই করুন।"
)
