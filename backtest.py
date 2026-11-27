
from data import get_all_market_data
from indicators import calculate_indicators
from strategy import generate_signal

INITIAL_BALANCE = 1000.0
FEE_RATE = 0.001
STOP_LOSS = 0.03
TAKE_PROFIT = 0.06
RISK_PER_TRADE = 0.01


def backtest_symbol(symbol, original_df):
    if len(original_df) < 100:
        print(f"{symbol}: недостаточно данных")
        return

    # Исключаем незакрытую свечу
    df = original_df.iloc[:-1].copy().reset_index(drop=True)

    df = calculate_indicators(df)

    balance = INITIAL_BALANCE
    position = None
    trades = []
    equity_history = [INITIAL_BALANCE]

    for i in range(60, len(df)):
        row = df.iloc[i]

        price = float(row["close"])
        low = float(row["low"])
        high = float(row["high"])

        signal = generate_signal(df.iloc[:i + 1])

        if position is not None:
            entry = position["entry"]
            quantity = position["quantity"]

            stop_price = entry * (1 - STOP_LOSS)
            take_price = entry * (1 + TAKE_PROFIT)

            exit_price = None
            reason = None

            # Если за одну свечу достигнуты обе границы,
            # считаем, что сначала сработал стоп-лосс.
            if low <= stop_price:
                exit_price = stop_price
                reason = "STOP-LOSS"

            elif high >= take_price:
                exit_price = take_price
                reason = "TAKE-PROFIT"

            elif signal == "SELL":
                exit_price = price
                reason = "SIGNAL"

            if exit_price is not None:
                gross = quantity * exit_price
                exit_fee = gross * FEE_RATE
                proceeds = gross - exit_fee

                profit = proceeds - position["cost"]
                balance += proceeds

                trades.append(profit)
                position = None

        elif signal == "BUY":
            risk_amount = balance * RISK_PER_TRADE
            stop_distance = price * STOP_LOSS

            quantity = risk_amount / stop_distance
            investment = quantity * price
            entry_fee = investment * FEE_RATE
            total_cost = investment + entry_fee

            if total_cost <= balance:
                balance -= total_cost

                position = {
                    "entry": price,
                    "quantity": quantity,
                    "cost": total_cost
                }

        # Считаем полную стоимость портфеля
        equity = balance

        if position is not None:
            equity += position["quantity"] * price

        equity_history.append(equity)

    # Закрываем оставшуюся позицию по последней цене
    if position is not None:
        last_price = float(df.iloc[-1]["close"])

        gross = position["quantity"] * last_price
        exit_fee = gross * FEE_RATE
        proceeds = gross - exit_fee

        profit = proceeds - position["cost"]
        balance += proceeds

        trades.append(profit)

    wins = sum(1 for trade in trades if trade > 0)
    losses = sum(1 for trade in trades if trade <= 0)

    peak = INITIAL_BALANCE
    max_drawdown = 0.0

    for equity in equity_history:
        peak = max(peak, equity)

        if peak > 0:
            drawdown = (peak - equity) / peak * 100
            max_drawdown = max(max_drawdown, drawdown)

    total_profit = balance - INITIAL_BALANCE

    print(f"\nМонета: {symbol}")
    print(f"Начальный баланс: {INITIAL_BALANCE:.2f} USDT")
    print(f"Конечный баланс: {balance:.2f} USDT")
    print(f"Результат: {total_profit:+.2f} USDT")
    print(f"Сделок: {len(trades)}")
    print(f"Прибыльных: {wins}")
    print(f"Убыточных: {losses}")
    print(f"Максимальная просадка: {max_drawdown:.2f}%")


def main():
    print("=" * 40)
    print("CLAUDE CRYPTO BOT — BACKTEST")
    print("=" * 40)

    market_data = get_all_market_data()

    for symbol, df in market_data.items():
        try:
            backtest_symbol(symbol, df)
        except Exception as error:
            print(f"Ошибка {symbol}: {error}")


if __name__ == "__main__":
    main()
