
from data import get_all_market_data
from indicators import add_indicators
from strategy import generate_signal

INITIAL_BALANCE = 1000.0
FEE_RATE = 0.001
SLIPPAGE = 0.0005
RISK_PER_TRADE = 0.01
TRAIN_RATIO = 0.70
ATR_MULTIPLIER = 1.5
REWARD_RISK = 2.0


def execute_exit_price(price):
    return price * (1 - SLIPPAGE)


def close_position(balance, position, raw_price, date, reason):
    execution_price = execute_exit_price(raw_price)

    gross = position["quantity"] * execution_price
    exit_fee = gross * FEE_RATE
    proceeds = gross - exit_fee

    profit = proceeds - position["cost"]
    balance += proceeds

    trade = {
        "entry_date": position["entry_date"],
        "exit_date": str(date),
        "entry_price": position["entry"],
        "exit_price": execution_price,
        "profit": profit,
        "reason": reason
    }

    return balance, trade


def run_backtest(df, start_index, end_index):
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
            previous_atr = float(df.iloc[i - 1]["ATR"])

            entry_price = open_price * (1 + SLIPPAGE)
            stop_distance = previous_atr * ATR_MULTIPLIER

            if 0 < stop_distance < entry_price:
                stop_price = entry_price - stop_distance
                take_price = (
                    entry_price + stop_distance * REWARD_RISK
                )

                # Риск учитывает комиссии и проскальзывание
                estimated_stop_exit = (
                    stop_price * (1 - SLIPPAGE)
                )

                risk_per_unit = (
                    entry_price * (1 + FEE_RATE)
                    - estimated_stop_exit * (1 - FEE_RATE)
                )

                if risk_per_unit > 0:
                    risk_amount = balance * RISK_PER_TRADE
                    quantity = risk_amount / risk_per_unit

                    investment = quantity * entry_price
                    entry_fee = investment * FEE_RATE
                    total_cost = investment + entry_fee

                    if total_cost <= balance:
                        balance -= total_cost

                        position = {
                            "entry": entry_price,
                            "entry_date": str(date),
                            "quantity": quantity,
                            "cost": total_cost,
                            "stop_price": stop_price,
                            "take_price": take_price
                        }

        # Проверка стопа и тейка в день входа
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

        # Оценка капитала с учётом расходов при выходе
        equity = balance

        if position is not None:
            liquidation_price = (
                close * (1 - SLIPPAGE) * (1 - FEE_RATE)
            )

            equity += position["quantity"] * liquidation_price

        equity_history.append(equity)

    # Закрываем позицию в конце теста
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


def run_buy_and_hold(df, start_index, end_index):
    first_open = float(df.iloc[start_index]["open"])
    entry_price = first_open * (1 + SLIPPAGE)

    quantity = INITIAL_BALANCE / (
        entry_price * (1 + FEE_RATE)
    )

    history = []

    for i in range(start_index, end_index):
        close = float(df.iloc[i]["close"])

        liquidation_price = (
            close * (1 - SLIPPAGE) * (1 - FEE_RATE)
        )

        history.append(quantity * liquidation_price)

    final_balance = history[-1]

    return {
        "balance": final_balance,
        "history": history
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


def print_results(result):
    trades = result["trades"]

    wins = [t["profit"] for t in trades if t["profit"] > 0]
    losses = [t["profit"] for t in trades if t["profit"] < 0]

    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else 0.0
    )

    print("\n" + "=" * 55)
    print("ATR STOP 1.5x — WITH COSTS")
    print("=" * 55)

    print(f"Конечный баланс: {result['balance']:.2f} USDT")
    print(
        f"Результат: "
        f"{result['balance'] - INITIAL_BALANCE:+.2f} USDT"
    )
    print(f"Сделок: {len(trades)}")
    print(f"Прибыльных: {len(wins)}")
    print(f"Убыточных: {len(losses)}")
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
    print("CLAUDE CRYPTO BOT — BACKTEST 8.0")
    print("BTC — OUT-OF-SAMPLE WITH TRADING COSTS")
    print("=" * 55)

    print(f"Комиссия: {FEE_RATE * 100:.2f}% на сторону")
    print(f"Проскальзывание: {SLIPPAGE * 100:.2f}% на сторону")
    print(f"Риск: {RISK_PER_TRADE * 100:.2f}%")
    print(f"ATR multiplier: {ATR_MULTIPLIER}")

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

    start_index = split_index
    end_index = len(df)

    print(f"\nВсего закрытых свечей: {len(df)}")
    print(f"Начало теста: {df.iloc[start_index]['timestamp']}")
    print(f"Конец теста: {df.iloc[end_index - 1]['timestamp']}")

    result = run_backtest(
        df,
        start_index,
        end_index
    )

    print_results(result)

    benchmark = run_buy_and_hold(
        df,
        start_index,
        end_index
    )

    print("\n" + "=" * 55)
    print("BUY & HOLD — BTC")
    print("=" * 55)

    print(
        f"Конечный баланс: "
        f"{benchmark['balance']:.2f} USDT"
    )

    print(
        f"Результат: "
        f"{benchmark['balance'] - INITIAL_BALANCE:+.2f} USDT"
    )

    print(
        f"Максимальная просадка: "
        f"{calculate_drawdown(benchmark['history']):.2f}%"
    )

    print("\n" + "=" * 55)
    print("BACKTEST 8.0 ЗАВЕРШЁН")
    print("=" * 55)


if __name__ == "__main__":
    main()
