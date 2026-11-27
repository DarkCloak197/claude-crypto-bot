
from data import get_all_market_data
from indicators import calculate_indicators
from strategy import generate_signal

INITIAL_BALANCE = 1000.0
FEE_RATE = 0.001
STOP_LOSS = 0.03
TAKE_PROFIT = 0.06
RISK_PER_TRADE = 0.01
TRAIN_RATIO = 0.70


def calculate_drawdown(history):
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

    return balance + proceeds, profit


def run_period(df, start_index, end_index):
    balance = INITIAL_BALANCE
    position = None
    trades = []
    equity_history = [INITIAL_BALANCE]

    first_price = float(df.iloc[start_index]["open"])

    buy_quantity = INITIAL_BALANCE / (
        first_price * (1 + FEE_RATE)
    )

    buy_hold_history = [INITIAL_BALANCE]

    for i in range(start_index, end_index):
        row = df.iloc[i]

        open_price = float(row["open"])
        high = float(row["high"])
        low = float(row["low"])
        close = float(row["close"])

        # Сигнал только по свечам, закрытым до текущей
        signal = generate_signal(df.iloc[:i])

        had_position = position is not None
        closed_this_candle = False

        # Проверяем ранее открытую позицию
        if position is not None:
            entry = position["entry"]
            stop_price = entry * (1 - STOP_LOSS)
            take_price = entry * (1 + TAKE_PROFIT)

            exit_price = None

            if open_price <= stop_price:
                exit_price = open_price

            elif open_price >= take_price:
                exit_price = open_price

            elif signal == "SELL":
                exit_price = open_price

            elif low <= stop_price and high >= take_price:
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
                closed_this_candle = True

        # Новая позиция только если в начале свечи
        # позиции не было и сегодня ничего не закрывалось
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

        # Проверяем стоп и тейк в день открытия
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

        # Стоимость портфеля на закрытии дня
        equity = balance

        if position is not None:
            equity += position["quantity"] * close

        equity_history.append(equity)

        # Buy & Hold без ежедневного вычитания комиссии продажи
        buy_hold_history.append(buy_quantity * close)

    # Закрываем позицию в последний день периода
    final_price = float(df.iloc[end_index - 1]["close"])

    if position is not None:
        balance, profit = close_position(
            balance,
            position,
            final_price
        )

        trades.append(profit)
        equity_history.append(balance)

    buy_hold_final = (
        buy_quantity * final_price * (1 - FEE_RATE)
    )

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

    losing_streak = 0
    current_streak = 0

    for trade in trades:
        if trade < 0:
            current_streak += 1
            losing_streak = max(
                losing_streak,
                current_streak
            )
        else:
            current_streak = 0

    return {
        "balance": balance,
        "profit": balance - INITIAL_BALANCE,
        "trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "profit_factor": profit_factor,
        "average_win": sum(wins) / len(wins) if wins else 0,
        "average_loss": sum(losses) / len(losses) if losses else 0,
        "losing_streak": losing_streak,
        "drawdown": calculate_drawdown(equity_history),
        "buy_hold_balance": buy_hold_final,
        "buy_hold_profit": buy_hold_final - INITIAL_BALANCE,
        "buy_hold_drawdown": calculate_drawdown(buy_hold_history)
    }


def print_results(title, result):
    print("\n" + "=" * 45)
    print(title)
    print("=" * 45)

    print(f"Баланс стратегии: {result['balance']:.2f} USDT")
    print(f"Результат: {result['profit']:+.2f} USDT")
    print(f"Сделок: {result['trades']}")
    print(f"Прибыльных: {result['wins']}")
    print(f"Убыточных: {result['losses']}")

    if result["profit_factor"] == float("inf"):
        print("Profit Factor: бесконечность")
    else:
        print(f"Profit Factor: {result['profit_factor']:.2f}")

    print(f"Средняя прибыль: {result['average_win']:+.2f} USDT")
    print(f"Средний убыток: {result['average_loss']:+.2f} USDT")
    print(f"Макс. серия убытков: {result['losing_streak']}")
    print(f"Просадка стратегии: {result['drawdown']:.2f}%")

    print("\nBUY & HOLD")
    print(f"Баланс: {result['buy_hold_balance']:.2f} USDT")
    print(f"Результат: {result['buy_hold_profit']:+.2f} USDT")
    print(f"Просадка: {result['buy_hold_drawdown']:.2f}%")


def main():
    print("=" * 45)
    print("CLAUDE CRYPTO BOT — BACKTEST 4.0")
    print("BTC ONLY — TRAIN / TEST")
    print("=" * 45)

    market_data = get_all_market_data()

    if "BTC/USDT" not in market_data:
        print("Не удалось получить данные BTC")
        return

    original_df = market_data["BTC/USDT"]

    # Исключаем незакрытую дневную свечу
    df = original_df.iloc[:-1].copy().reset_index(drop=True)

    if len(df) < 200:
        print("Недостаточно исторических данных")
        return

    df = calculate_indicators(df)

    split_index = int(len(df) * TRAIN_RATIO)

    if split_index < 100 or len(df) - split_index < 100:
        print("Недостаточно данных для двух периодов")
        return

    print(f"\nВсего закрытых свечей: {len(df)}")
    print(f"Разделение на индексе: {split_index}")

    print(
        f"Период настройки: {df.iloc[60]['timestamp']} — "
        f"{df.iloc[split_index - 1]['timestamp']}"
    )

    print(
        f"Контрольный период: {df.iloc[split_index]['timestamp']} — "
        f"{df.iloc[-1]['timestamp']}"
    )

    train_result = run_period(
        df,
        60,
        split_index
    )

    test_result = run_period(
        df,
        split_index,
        len(df)
    )

    print_results("ПЕРИОД НАСТРОЙКИ", train_result)
    print_results("КОНТРОЛЬНЫЙ ПЕРИОД — НОВЫЕ ДАННЫЕ", test_result)

    print("\n" + "=" * 45)
    print("ИТОГ BACKTEST 4.0")
    print("=" * 45)

    if test_result["profit"] > 0:
        print("Контрольный период: стратегия в плюсе")
    else:
        print("Контрольный период: стратегия в минусе")

    if test_result["profit_factor"] > 1:
        print("Profit Factor контрольного периода выше 1")
    else:
        print("Profit Factor контрольного периода не выше 1")


if __name__ == "__main__":
    main()
