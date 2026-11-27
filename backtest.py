
from data import get_all_market_data
from indicators import calculate_indicators
from strategy import generate_signal

INITIAL_BALANCE = 1000.0
FEE_RATE = 0.001
STOP_LOSS = 0.03
TAKE_PROFIT = 0.06
RISK_PER_TRADE = 0.01


def calculate_drawdown(history):
    if not history:
        return 0.0

    peak = history[0]
    max_drawdown = 0.0

    for equity in history:
        peak = max(peak, equity)

        if peak > 0:
            drawdown = (peak - equity) / peak * 100
            max_drawdown = max(max_drawdown, drawdown)

    return max_drawdown


def close_position(balance, position, price):
    gross = position["quantity"] * price
    fee = gross * FEE_RATE
    proceeds = gross - fee

    profit = proceeds - position["cost"]
    balance += proceeds

    return balance, profit


def backtest_symbol(symbol, original_df):
    if len(original_df) < 100:
        print(f"{symbol}: недостаточно данных")
        return

    # Не используем незакрытую дневную свечу
    df = original_df.iloc[:-1].copy().reset_index(drop=True)
    df = calculate_indicators(df)

    if len(df) < 100:
        print(f"{symbol}: недостаточно данных")
        return

    balance = INITIAL_BALANCE
    position = None

    trades = []
    equity_history = [INITIAL_BALANCE]

    # BUY & HOLD: покупка на первом тестовом открытии
    first_price = float(df.iloc[60]["open"])

    buy_quantity = INITIAL_BALANCE / (
        first_price * (1 + FEE_RATE)
    )

    buy_hold_history = [INITIAL_BALANCE]

    for i in range(60, len(df)):
        row = df.iloc[i]

        open_price = float(row["open"])
        high = float(row["high"])
        low = float(row["low"])
        close = float(row["close"])

        # Сигнал только по предыдущим закрытым свечам
        signal = generate_signal(df.iloc[:i])

        had_position = position is not None
        closed_this_candle = False

        # Проверяем уже открытую позицию
        if position is not None:
            entry = position["entry"]
            stop_price = entry * (1 - STOP_LOSS)
            take_price = entry * (1 + TAKE_PROFIT)

            exit_price = None
            reason = None

            # Сначала проверяем гэп на открытии
            if open_price <= stop_price:
                exit_price = open_price
                reason = "STOP-LOSS GAP"

            elif open_price >= take_price:
                exit_price = open_price
                reason = "TAKE-PROFIT GAP"

            # Сигнал SELL исполняется на открытии
            elif signal == "SELL":
                exit_price = open_price
                reason = "SIGNAL"

            # Затем проверяем диапазон свечи
            elif low <= stop_price and high >= take_price:
                exit_price = stop_price
                reason = "STOP-LOSS (BOTH HIT)"

            elif low <= stop_price:
                exit_price = stop_price
                reason = "STOP-LOSS"

            elif high >= take_price:
                exit_price = take_price
                reason = "TAKE-PROFIT"

            if exit_price is not None:
                balance, profit = close_position(
                    balance,
                    position,
                    exit_price
                )

                trades.append(profit)
                position = None
                closed_this_candle = True

        # Открываем позицию, только если её не было
        # в начале свечи и она не закрывалась сегодня
        if (
            position is None
            and not had_position
            and not closed_this_candle
            and signal == "BUY"
        ):
            risk_amount = balance * RISK_PER_TRADE
            stop_distance = open_price * STOP_LOSS

            quantity = risk_amount / stop_distance
            investment = quantity * open_price
            entry_fee = investment * FEE_RATE
            total_cost = investment + entry_fee

            if total_cost <= balance:
                balance -= total_cost

                position = {
                    "entry": open_price,
                    "quantity": quantity,
                    "cost": total_cost
                }

        # Проверяем стоп и тейк также в день открытия
        if position is not None and not had_position:
            entry = position["entry"]
            stop_price = entry * (1 - STOP_LOSS)
            take_price = entry * (1 + TAKE_PROFIT)

            exit_price = None

            if low <= stop_price and high >= take_price:
                exit_price = stop_price

            elif low <= stop_price:
                exit_price = stop_price

            elif high >= take_price:
                exit_price = take_price

            if exit_price is not None:
                balance, profit = close_position(
                    balance,
                    position,
                    exit_price
                )

                trades.append(profit)
                position = None

        # Ежедневная оценка стоимости портфеля
        equity = balance

        if position is not None:
            equity += position["quantity"] * close

        equity_history.append(equity)

        # Buy & Hold: комиссия продажи учитывается
        # только при окончательной ликвидации
        buy_hold_value = buy_quantity * close
        buy_hold_history.append(buy_hold_value)

    # Закрываем оставшуюся позицию в конце теста
    if position is not None:
        final_price = float(df.iloc[-1]["close"])

        balance, profit = close_position(
            balance,
            position,
            final_price
        )

        trades.append(profit)
        position = None
        equity_history.append(balance)

    # Итоговая статистика
    wins = [trade for trade in trades if trade > 0]
    losses = [trade for trade in trades if trade < 0]

    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    average_win = (
        sum(wins) / len(wins) if wins else 0.0
    )

    average_loss = (
        sum(losses) / len(losses) if losses else 0.0
    )

    max_losing_streak = 0
    current_losing_streak = 0

    for trade in trades:
        if trade < 0:
            current_losing_streak += 1
            max_losing_streak = max(
                max_losing_streak,
                current_losing_streak
            )
        else:
            current_losing_streak = 0

    final_price = float(df.iloc[-1]["close"])

    buy_hold_final = (
        buy_quantity * final_price * (1 - FEE_RATE)
    )

    strategy_profit = balance - INITIAL_BALANCE
    buy_hold_profit = buy_hold_final - INITIAL_BALANCE

    print("\n" + "=" * 45)
    print(f"МОНЕТА: {symbol}")
    print("=" * 45)

    print(f"Начало теста: {df.iloc[60]['timestamp']}")
    print(f"Конец теста: {df.iloc[-1]['timestamp']}")
    print(f"Количество свечей: {len(df) - 60}")

    print("\nНАША СТРАТЕГИЯ")
    print(f"Начальный баланс: {INITIAL_BALANCE:.2f} USDT")
    print(f"Конечный баланс: {balance:.2f} USDT")
    print(f"Результат: {strategy_profit:+.2f} USDT")
    print(f"Доходность: {strategy_profit / INITIAL_BALANCE * 100:+.2f}%")
    print(f"Сделок: {len(trades)}")
    print(f"Прибыльных: {len(wins)}")
    print(f"Убыточных: {len(losses)}")

    if profit_factor == float("inf"):
        print("Profit Factor: бесконечность")
    else:
        print(f"Profit Factor: {profit_factor:.2f}")

    print(f"Средняя прибыль: {average_win:+.2f} USDT")
    print(f"Средний убыток: {average_loss:+.2f} USDT")
    print(f"Макс. серия убытков: {max_losing_streak}")

    print(
        f"Максимальная просадка: "
        f"{calculate_drawdown(equity_history):.2f}%"
    )

    print("\nBUY & HOLD")
    print(f"Конечный баланс: {buy_hold_final:.2f} USDT")
    print(f"Результат: {buy_hold_profit:+.2f} USDT")
    print(
        f"Максимальная просадка: "
        f"{calculate_drawdown(buy_hold_history):.2f}%"
    )

    print("\nСРАВНЕНИЕ")

    if strategy_profit > buy_hold_profit:
        print("Наша стратегия обогнала BUY & HOLD")
    elif strategy_profit < buy_hold_profit:
        print("BUY & HOLD показал лучший результат")
    else:
        print("Результаты одинаковые")


def main():
    print("=" * 45)
    print("CLAUDE CRYPTO BOT — BACKTEST 3.0")
    print("=" * 45)

    market_data = get_all_market_data()

    for symbol, df in market_data.items():
        try:
            backtest_symbol(symbol, df)
        except Exception as error:
            print(f"Ошибка {symbol}: {error}")


if __name__ == "__main__":
    main()
