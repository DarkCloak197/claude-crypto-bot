
from data import get_all_market_data
from indicators import add_indicators
from strategy import generate_signal

INITIAL_BALANCE = 1000.0
FEE_RATE = 0.001
STOP_LOSS = 0.03
TAKE_PROFIT = 0.06
RISK_PER_TRADE = 0.01
TRAIN_RATIO = 0.70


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
        "quantity": quantity,
        "entry_fee": position["entry_fee"],
        "exit_fee": exit_fee,
        "profit": profit,
        "reason": reason
    }

    return balance, trade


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
        date = row["timestamp"]

        # Сигнал только по закрытым предыдущим свечам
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

        # Открываем новую позицию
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
                    "entry_date": str(date),
                    "quantity": quantity,
                    "entry_fee": entry_fee,
                    "cost": total_cost
                }

        # Проверяем стоп и тейк в день открытия
        if position is not None and not had_position:
            entry = position["entry"]

            stop_price = entry * (1 - STOP_LOSS)
            take_price = entry * (1 + TAKE_PROFIT)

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

        equity = balance

        if position is not None:
            equity += position["quantity"] * close

        equity_history.append(equity)

        buy_hold_history.append(
            buy_quantity * close
        )

    # Закрываем открытую позицию в конце периода
    final_date = df.iloc[end_index - 1]["timestamp"]
    final_price = float(df.iloc[end_index - 1]["close"])

    if position is not None:
        balance, trade = close_position(
            balance,
            position,
            final_price,
            final_date,
            "END OF TEST"
        )

        trades.append(trade)

    buy_hold_final = (
        buy_quantity * final_price * (1 - FEE_RATE)
    )

    return {
        "balance": balance,
        "trades": trades,
        "equity_history": equity_history,
        "buy_hold_final": buy_hold_final,
        "buy_hold_history": buy_hold_history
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


def print_trade_log(trades):
    print("\nЖУРНАЛ СДЕЛОК BTC")
    print("=" * 90)

    if not trades:
        print("Сделок не было")
        return

    for number, trade in enumerate(trades, start=1):
        print(f"\nСделка №{number}")
        print(f"Вход: {trade['entry_date']}")
        print(f"Выход: {trade['exit_date']}")
        print(f"Цена покупки: {trade['entry_price']:.2f}")
        print(f"Цена продажи: {trade['exit_price']:.2f}")
        print(f"Количество BTC: {trade['quantity']:.8f}")
        print(f"Комиссия покупки: {trade['entry_fee']:.4f}")
        print(f"Комиссия продажи: {trade['exit_fee']:.4f}")
        print(f"Причина закрытия: {trade['reason']}")
        print(f"Результат: {trade['profit']:+.2f} USDT")

    print("\n" + "=" * 90)


def print_summary(title, result):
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

    strategy_profit = result["balance"] - INITIAL_BALANCE

    print("\n" + "=" * 45)
    print(title)
    print("=" * 45)

    print(f"Конечный баланс: {result['balance']:.2f} USDT")
    print(f"Результат: {strategy_profit:+.2f} USDT")
    print(f"Сделок: {len(trades)}")
    print(f"Прибыльных: {len(wins)}")
    print(f"Убыточных: {len(losses)}")

    if profit_factor == float("inf"):
        print("Profit Factor: бесконечность")
    else:
        print(f"Profit Factor: {profit_factor:.2f}")

    print(
        f"Просадка: "
        f"{calculate_drawdown(result['equity_history']):.2f}%"
    )

    print("\nBUY & HOLD")
    print(f"Баланс: {result['buy_hold_final']:.2f} USDT")
    print(
        f"Результат: "
        f"{result['buy_hold_final'] - INITIAL_BALANCE:+.2f} USDT"
    )

    print(
        f"Просадка: "
        f"{calculate_drawdown(result['buy_hold_history']):.2f}%"
    )


def main():
    print("=" * 50)
    print("CLAUDE CRYPTO BOT — BACKTEST 5.0")
    print("BTC ONLY — TRADE DIAGNOSTICS")
    print("=" * 50)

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
        # ДИАГНОСТИКА ATR — ТОЛЬКО ОБУЧАЮЩИЙ ПЕРИОД
    train_df = df.iloc[:split_index].copy()

    atr_values = train_df["ATR_percent"].dropna()

    daily_range = (
        (train_df["high"] - train_df["low"])
        / train_df["close"].shift(1)
    ) * 100

    daily_range = daily_range.dropna()

    print("\n" + "=" * 50)
    print("ДИАГНОСТИКА ВОЛАТИЛЬНОСТИ BTC")
    print("ТОЛЬКО ОБУЧАЮЩИЙ ПЕРИОД")
    print("=" * 50)

    print(f"Свечей для анализа ATR: {len(atr_values)}")
    print(f"Медианный ATR: {atr_values.median():.2f}%")
    print(f"Средний ATR: {atr_values.mean():.2f}%")
    print(f"ATR 75-й процентиль: {atr_values.quantile(0.75):.2f}%")
    print(f"ATR 90-й процентиль: {atr_values.quantile(0.90):.2f}%")

    days_above_3 = (daily_range > 3).sum()
    total_days = len(daily_range)

    print(
        f"Дней с диапазоном больше 3%: "
        f"{days_above_3} из {total_days}"
    )

    print(
        f"Доля таких дней: "
        f"{days_above_3 / total_days * 100:.2f}%"
    )
    print(f"\nВсего свечей: {len(df)}")
    print(f"Контрольный период: {df.iloc[split_index]['timestamp']}")
    print(f"Последняя свеча: {df.iloc[-1]['timestamp']}")

    result = run_period(
        df,
        split_index,
        len(df)
    )

    print_summary(
        "КОНТРОЛЬНЫЙ ПЕРИОД",
        result
    )

    print_trade_log(result["trades"])

    print("\nBACKTEST 5.0 ЗАВЕРШЁН")


if __name__ == "__main__":
    main()
