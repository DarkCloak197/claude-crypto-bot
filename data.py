import ccxt
import pandas as pd

from config import DATA_EXCHANGE, SYMBOLS, TIMEFRAME


def get_exchange():
    exchange_class = getattr(ccxt, DATA_EXCHANGE)
    return exchange_class({
        "enableRateLimit": True
    })


def get_market_data(symbol):
    exchange = get_exchange()

    candles = exchange.fetch_ohlcv(
        symbol,
        timeframe=TIMEFRAME,
        limit=1000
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
        unit="ms"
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
