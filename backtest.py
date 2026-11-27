
from data import get_all_market_data
from indicators import calculate_indicators
from strategy import generate_signal

INITIAL_BALANCE = 1000.0
FEE_RATE = 0.001
STOP_LOSS = 0.03
TAKE_PROFIT = 0.06
RISK_PER_TRADE = 0.01


def calculate_drawdown(equity_history):
    peak = equity_history[0]
    max_drawdown = 0.0

    for equity in equity_history:
        peak = max(peak, equity)

        if peak > 0:
            drawdown = (peak - equity) / peak * 100
            max_drawdown = max(max_drawdown, drawdown)

    return max_drawdown


def backtest_symbol(symbol, original_df):
    if len(original_df) < 100:
        print(f"{symbol}: недостаточно данных")
        return

    # Исключаем незакрытую свечу
    df = original_df.iloc[:-1].copy().reset_index(drop=True)

    if len(df) < 100:
        print(f"{symbol}: недостаточно закрытых свечей")
        return

    df = calculate_indicators(df)

    balance = INITIAL_BALANCE
    position = None
    trades = []
    equity_history = [INITIAL_BALANCE]

    first_price = float(df.iloc[60]["open"])
    buy_quantity = INITIAL_BALANCE / (
        first_price * (1 + FEE_RATE)
    )

    buy_hold_quantity = buy_quantity
    buy_hold_entry_cost = buy_quantity * first_price * (1 + FEE_RATE)

    buy_hold_equity = []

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

        equity = balance

        if position is not None:
            equity += position["quantity"] * price

        equity_history.append(equity)

        buy_hold_value = (
            buy_hold_quantity * price * (1 - FEE_RATE)
        )
        buy_hold_equity.append(buy_hold_value)

    # Закрываем открытую позицию стратегии
    if position is not None:
        last_price = float(df.iloc[-1]["close"])

        gross = position["quantity"] * last_price
        exit_fee = gross * FEE_RATE
        proceeds = gross - exit_fee

        profit = proceeds - position["cost"]
        balance += proceeds
        trades.append(profit)

    final_price = float(df.iloc[-1]["close"])

    buy_hold_final = (
        buy_hold_quantity * final_price * (1 - FEE_RATE)
    )

    wins = sum(1 for trade in trades if trade > 0)
    losses = sum(1 for trade in trades if trade <= 0)

    strategy_profit = balance - INITIAL_BALANCE
    buy_hold_profit = buy_hold_final - INITIAL_BALANCE

    print("\n" + "=" * 40)
    print(f"МОНЕТА: {symbol}")
    print("=" * 40)

    print(f"Начало теста: {df.iloc[60]['timestamp']}")
    print(f"Конец теста: {df.iloc[-1]['timestamp']}")
    print(f"Количество свечей: {len(df) - 60}")

    print("\nНАША СТРАТЕГИЯ")
    print(f"Начальный баланс: {INITIAL_BALANCE:.2f} USDT")
    print(f"Конечный баланс: {balance:.2f} USDT")
    print(f"Результат: {strategy_profit:+.2f} USDT")
    print(f"Сделок: {len(trades)}")
    print(f"Прибыльных: {wins}")
    print(f"Убыточных: {losses}")
    print(
        f"Максимальная просадка: "
        f"{calculate_drawdown(equity_history):.2f}%"
    )

    print("\nBUY & HOLD")
    print(f"Конечный баланс: {buy_hold_final:.2f} USDT")
    print(f"Результат: {buy_hold_profit:+.2f} USDT")
    print(
        f"Максимальная просадка: "
        f"{calculate_drawdown([INITIAL_BALANCE] + buy_hold_equity):.2f}%"
    )

    print("\nСРАВНЕНИЕ")

    if strategy_profit > buy_hold_profit:
        print("Наша стратегия обогнала BUY & HOLD")
    elif strategy_profit < buy_hold_profit:
        print("BUY & HOLD показал лучший результат")
    else:
        print("Результаты одинаковые")


def main():
    print("=" * 40)
    print("CLAUDE CRYPTO BOT — ADVANCED BACKTEST")
    print("=" * 40)

    market_data = get_all_market_data()

    for symbol, df in market_data.items():
        try:
            backtest_symbol(symbol, df)
        except Exception as error:
            print(f"Ошибка {symbol}: {error}")


if __name__ == "__main__":
    main()
