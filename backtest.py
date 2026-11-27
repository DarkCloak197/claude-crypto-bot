
from data import get_all_market_data
from indicators import calculate_indicators
from strategy import generate_signal

INITIAL_BALANCE = 1000.0
FEE_RATE = 0.001
STOP_LOSS = 0.03
TAKE_PROFIT = 0.06


def backtest_symbol(symbol, original_df):
    if len(original_df) < 100:
        print(f"{symbol}: недостаточно данных")
        return

    df = calculate_indicators(original_df.copy())

    balance = INITIAL_BALANCE
    position = None
    trades = []
    equity_history = [balance]

    # Используем только закрытые свечи
    df = df.iloc[:-1].reset_index(drop=True)

    for i in range(60, len(df)):
        row = df.iloc[i]
        price = float(row["close"])

        if position is not None:
            entry = position["entry"]
            quantity = position["quantity"]

            reason = None

            if price <= entry * (1 - STOP_LOSS):
                reason = "STOP-LOSS"
            elif price >= entry * (1 + TAKE_PROFIT):
                reason = "TAKE-PROFIT"

            signal = generate_signal(df.iloc[:i + 1])

            if reason or signal == "SELL":
                exit_value = quantity * price
                exit_fee = exit_value * FEE_RATE
                proceeds = exit_value - exit_fee

                profit = proceeds - position["cost"]
                balance += proceeds

                trades.append(profit)
                position = None

        else:
            signal = generate_signal(df.iloc[:i + 1])

            if signal == "BUY":
                risk_amount = balance * 0.01
                quantity = risk_amount / (price * STOP_LOSS)

                cost = quantity * price
                fee = cost * FEE_RATE
                total_cost = cost + fee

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

    # Закрываем оставшуюся позицию по последней цене
    if position is not None:
        last_price = float(df.iloc[-1]["close"])
        exit_value = position["quantity"] * last_price
        exit_fee = exit_value * FEE_RATE
        proceeds = exit_value - exit_fee

        profit = proceeds - position["cost"]
        balance += proceeds
        trades.append(profit)

    wins = sum(1 for trade in trades if trade > 0)
    losses = sum(1 for trade in trades if trade <= 0)

    peak = equity_history[0]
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
