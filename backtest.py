
from data import get_all_market_data
from indicators import add_indicators
from strategy import generate_signal

INITIAL_BALANCE = 1000.0
FEE_RATE = 0.001
RISK_PER_TRADE = 0.01
TRAIN_RATIO = 0.70

# Сравниваем три варианта
TESTS = [
    {
        "name": "A — FIXED STOP 3%",
        "mode": "fixed",
        "stop": 0.03
    },
    {
        "name": "B — ATR STOP 1.5x",
        "mode": "atr",
        "multiplier": 1.5
    },
    {
        "name": "C — ATR STOP 2.0x",
        "mode": "atr",
        "multiplier": 2.0
    }
]


def close_position(balance, position, price, date, reason):
    quantity = position["quantity"]

    gross = quantity * price
    exit_fee = gross * FEE_RATE
    proceeds = gross - exit_fee

    profit = proceeds - position["cost"]
    balance += proceeds

    trade = {
        "entry_date": position["entry_date"],
        "exit_date": str(date),
        "entry_price": position["entry"],
        "exit_price": price,
        "profit": profit,
        "reason": reason
    }

    return balance, trade


def run_backtest(df, test, start_index, end_index):
    balance = INITIAL_BALANCE
    position = None

    trades = []
    equity_history = [INITIAL_BALANCE]

    for i in range(start_index, end_index):
        row = df.iloc[i]

        open_price = float(row["open"])
        high = float(row["high"])
        low = float(row["low"])
        close = float(row["close"])
        date = row["timestamp"]

        # Сигнал рассчитывается только по предыдущим свечам
        signal = generate_signal(df.iloc[:i])

        had_position = position is not None
        closed_this_candle = False

        # Управление открытой позицией
        if position is not None:
            stop_price = position["stop_price"]
            take_price = position["take_price"]

            exit_price = None
            reason = None

            if open_price <= stop_price:
                exit_price = open_price
                reason = "STOP-LOSS GAP"

            elif open_price >= take_price:
                exit_price = open_price
                reason = "TAKE-PROFIT GAP"

            elif signal == "SELL":
                exit_price = open_price
                reason = "SIGNAL SELL"

            elif low <= stop_price and high >= take_price:
                exit_price = stop_price
                reason = "STOP-LOSS BOTH HIT"

            elif low <= stop_price:
                exit_price = stop_price
                reason = "STOP-LOSS"

            elif high >= take_price:
                exit_price = take_price
                reason = "TAKE-PROFIT"

            if exit_price is not None:
                balance, trade = close_position(
                    balance,
                    position,
                    exit_price,
                    date,
                    reason
                )

                trades.append(trade)
                position = None
                closed_this_candle = True

        # Открытие новой позиции
        if (
            position is None
            and not had_position
            and not closed_this_candle
            and signal == "BUY"
        ):
            # ATR берём с предыдущей закрытой свечи
            previous_atr = float(df.iloc[i - 1]["ATR"])

            if test["mode"] == "fixed":
                stop_distance = open_price * test["stop"]
            else:
                stop_distance = previous_atr * test["multiplier"]

            if stop_distance > 0 and stop_distance < open_price:
                take_distance = stop_distance * 2

                stop_price = open_price - stop_distance
                take_price = open_price + take_distance

                risk_amount = balance * RISK_PER_TRADE
                quantity = risk_amount / stop_distance

                investment = quantity * open_price
                entry_fee = investment * FEE_RATE
                total_cost = investment + entry_fee

                if total_cost <= balance:
                    balance -= total_cost

                    position = {
                        "entry": open_price,
                        "entry_date": str(date),
                        "quantity": quantity,
                        "cost": total_cost,
                        "stop_price": stop_price,
                        "take_price": take_price
                    }

        # Проверяем стоп и тейк в день открытия
        if position is not None and not had_position:
            stop_price = position["stop_price"]
            take_price = position["take_price"]

            exit_price = None
            reason = None

            if low <= stop_price and high >= take_price:
                exit_price = stop_price
                reason = "STOP-LOSS BOTH HIT"

            elif low <= stop_price:
                exit_price = stop_price
                reason = "STOP-LOSS"

            elif high >= take_price:
                exit_price = take_price
                reason = "TAKE-PROFIT"

            if exit_price is not None:
                balance, trade = close_position(
                    balance,
                    position,
                    exit_price,
                    date,
                    reason
                )

                trades.append(trade)
                position = None

        # Учёт текущей стоимости портфеля
        equity = balance

        if position is not None:
            equity += position["quantity"] * close

        equity_history.append(equity)

    # Закрываем открытую позицию в конце теста
    if position is not None:
        final_row = df.iloc[end_index - 1]

        balance, trade = close_position(
            balance,
            position,
            float(final_row["close"]),
            final_row["timestamp"],
            "END OF TEST"
        )

        trades.append(trade)
        equity_history[-1] = balance

    return {
        "balance": balance,
        "trades": trades,
        "equity_history": equity_history
    }


def calculate_drawdown(history):
    peak = history[0]
    max_drawdown = 0.0

    for equity in history:
        peak = max(peak, equity)

        if peak > 0:
            drawdown = (peak - equity) / peak * 100
            max_drawdown = max(max_drawdown, drawdown)

    return max_drawdown


def print_results(test, result):
    trades = result["trades"]

    wins = [t["profit"] for t in trades if t["profit"] > 0]
    losses = [t["profit"] for t in trades if t["profit"] < 0]

    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    print("\n" + "=" * 50)
    print(test["name"])
    print("=" * 50)

    print(f"Баланс: {result['balance']:.2f} USDT")
    print(f"Результат: {result['balance'] - INITIAL_BALANCE:+.2f} USDT")
    print(f"Сделок: {len(trades)}")
    print(f"Прибыльных: {len(wins)}")
    print(f"Убыточных: {len(losses)}")

    if profit_factor == float("inf"):
        print("Profit Factor: бесконечность")
    else:
        print(f"Profit Factor: {profit_factor:.2f}")

    print(
        f"Максимальная просадка: "
        f"{calculate_drawdown(result['equity_history']):.2f}%"
    )

    print("\nЖУРНАЛ СДЕЛОК")

    for number, trade in enumerate(trades, start=1):
        print(
            f"{number}. "
            f"{trade['entry_date']} -> {trade['exit_date']} | "
            f"{trade['reason']} | "
            f"{trade['profit']:+.2f} USDT"
        )


def main():
    print("=" * 55)
    print("CLAUDE CRYPTO BOT — BACKTEST 6.0")
    print("BTC — FIXED STOP vs ATR STOP")
    print("TRAINING PERIOD ONLY")
    print("=" * 55)

    market_data = get_all_market_data()

    if "BTC/USDT" not in market_data:
        print("Нет данных BTC")
        return

    df = market_data["BTC/USDT"]

    # Исключаем незакрытую свечу
    df = df.iloc[:-1].copy().reset_index(drop=True)

    if len(df) < 200:
        print("Недостаточно исторических данных")
        return

    df = add_indicators(df)

    split_index = int(len(df) * TRAIN_RATIO)

    print(f"\nВсего закрытых свечей: {len(df)}")
    print(f"Обучающих свечей: {split_index}")
    print(
        "Обучающий период: "
        f"{df.iloc[0]['timestamp']} — "
        f"{df.iloc[split_index - 1]['timestamp']}"
    )

    print("\nКонтрольный период НЕ используется.")

    for test in TESTS:
        result = run_backtest(
            df,
            test,
            0,
            split_index
        )

        print_results(test, result)

    print("\n" + "=" * 55)
    print("BACKTEST 6.0 ЗАВЕРШЁН")
    print("=" * 55)


if __name__ == "__main__":
    main()
