
import ccxt
import pandas as pd
from datetime import datetime, timezone, timedelta

from config import DATA_EXCHANGE, SYMBOLS, TIMEFRAME


def get_exchange():
    exchange_class = getattr(ccxt, DATA_EXCHANGE)

    return exchange_class({
        "enableRateLimit": True
    })


def get_market_data(symbol):
    exchange = get_exchange()

    # Загружаем историю примерно за 3 года
    end_time = datetime.now(timezone.utc)
    start_time = end_time - timedelta(days=365 * 3)

    since = int(start_time.timestamp() * 1000)

    timeframe_ms = exchange.parse_timeframe(TIMEFRAME) * 1000

    all_candles = []

    print(f"Загрузка истории {symbol}...")

    while since < int(end_time.timestamp() * 1000):

        candles = exchange.fetch_ohlcv(
            symbol,
            timeframe=TIMEFRAME,
            since=since,
            limit=300
        )

        if not candles:
            break

        all_candles.extend(candles)

        last_timestamp = candles[-1][0]

        next_since = last_timestamp + timeframe_ms

        if next_since <= since:
            break

        since = next_since

        print(
            f"{symbol}: загружено "
            f"{len(all_candles)} свечей"
        )

        if len(candles) < 300:
            break

    if not all_candles:
        raise Exception("Биржа не вернула исторические данные")

    # Удаляем дубликаты и сортируем свечи
    unique_candles = {
        candle[0]: candle
        for candle in all_candles
    }

    candles = sorted(
        unique_candles.values(),
        key=lambda candle: candle[0]
    )

    df = pd.DataFrame(
        candles,
        columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume"
        ]
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        unit="ms",
        utc=True
    )

    print(
        f"{symbol}: всего получено "
        f"{len(df)} свечей"
    )

    return df


def get_all_market_data():
    market_data = {}

    for symbol in SYMBOLS:
        try:
            market_data[symbol] = get_market_data(symbol)
            print(f"Получены данные: {symbol}")

        except Exception as error:
            print(f"Ошибка {symbol}: {error}")

    return market_data
