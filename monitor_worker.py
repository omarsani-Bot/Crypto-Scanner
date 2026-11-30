import asyncio
import time

from scanner_core import active_signals, db, make_exchange, set_meta, update_price_levels

try:
    import ccxt.pro as ccxtpro  # type: ignore
except Exception:
    ccxtpro = None


def watched_symbols(con) -> list[str]:
    syms = {r["symbol"] for r, _ in active_signals(con)}
    pt_rows = con.execute("SELECT DISTINCT symbol FROM paper_trades WHERE status = 'OPEN'").fetchall()
    for r in pt_rows:
        syms.add(r["symbol"])
    return sorted(syms)


async def ws_loop() -> None:
    con = db()
    ex_ws = ccxtpro.kucoin({"enableRateLimit": True, "options": {"defaultType": "spot"}})
    try:
        while True:
            set_meta(con, "worker_heartbeat", time.time())
            syms = watched_symbols(con)
            if not syms:
                await asyncio.sleep(3)
                continue

            # একসাথে একাধিক সিম্বলের টিকার/ট্রেড স্ট্রিম
            tasks = [ex_ws.watch_ticker(s) for s in syms]
            done, pending = await asyncio.wait(tasks, timeout=10, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()

            for fut in done:
                try:
                    t = fut.result()
                    sym = t.get("symbol")
                    price = t.get("last") or t.get("ask") or t.get("bid")
                    if sym and price:
                        update_price_levels(con, sym, float(price))
                except Exception:
                    pass

            await asyncio.sleep(0.25)
    finally:
        await ex_ws.close()


def rest_fallback_loop() -> None:
    con = db()
    ex = make_exchange()
    while True:
        set_meta(con, "worker_heartbeat", time.time())
        syms = watched_symbols(con)
        for s in syms:
            try:
                t = ex.fetch_ticker(s)
                price = t.get("last") or t.get("ask") or t.get("bid")
                if price:
                    update_price_levels(con, s, float(price))
            except Exception:
                pass
        time.sleep(5)


if __name__ == "__main__":
    if ccxtpro is not None:
        try:
            asyncio.run(ws_loop())
        except KeyboardInterrupt:
            pass
    else:
        rest_fallback_loop()
