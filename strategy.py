
def generate_signal(df):
    if df is None or len(df) < 60:
        return "HOLD"

    last = df.iloc[-1]

    required = [
        "EMA_20",
        "EMA_50",
        "RSI",
        "MACD",
        "MACD_signal"
    ]

    if last[required].isna().any():
        return "HOLD"

    # Условия покупки
    buy_condition = (
        last["EMA_20"] > last["EMA_50"]
        and 50 < last["RSI"] < 70
        and last["MACD"] > last["MACD_signal"]
    )

    # Условия продажи
    sell_condition = (
        last["EMA_20"] < last["EMA_50"]
        and last["RSI"] < 50
        and last["MACD"] < last["MACD_signal"]
    )

    if buy_condition:
        return "BUY"

    if sell_condition:
        return "SELL"

    return "HOLD"
