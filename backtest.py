
from data import get_all_market_data
from indicators import add_indicators
from strategy import generate_signal


# ==========================================
# CLAUDE CRYPTO BOT — BACKTEST 10.0
# BTC/USDT — ATR ROBUSTNESS TEST
# ==========================================

INITIAL_BALANCE = 50.0

FEE_RATE = 0.001
SLIPPAGE = 0.0005

RISK_PER_TRADE = 0.015
MIN_ORDER_VALUE = 5.0

ATR_MULTIPLIERS = [1.0, 1.5, 2.0]
REWARD_RISK = 2.0

NUMBER_OF_PERIODS = 3


# ==========================================
# EXECUTION
# ==========================================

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
        "entry_date": str(position["entry_date"]),
        "exit_date": str(date),
        "investment": position["investment"],
        "profit": profit,
        "reason": reason
    }

    return balance, trade


# ==========================================
# BACKTEST ENGINE
# ==========================================

def run_backtest(df, start_index, end_index, atr_multiplier):
    balance = INITIAL_BALANCE
    position = None

    trades = []
    equity_history = [INITIAL_BALANCE]

    skipped_min_order = 0
    skipped_balance = 0

    for i in range(start_index, end_index):
        row = df.iloc[i]

        open_price = float(row["open"])
        high = float(row["high"])
        low = float(row["low"])
        close = float(row["close"])
        date = row["timestamp"]

        # Сигнал использует только предыдущие свечи
        signal = generate_signal(df.iloc[:i])

        had_position = position is not None
        closed_this_candle = False

        # ----------------------------------
        # УПРАВЛЕНИЕ ПОЗИЦИЕЙ
        # ----------------------------------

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

        # ----------------------------------
        # ОТКРЫТИЕ ПОЗИЦИИ
        # ----------------------------------

        if (
            position is None
            and not had_position
            and not closed_this_candle
            and signal == "BUY"
        ):
            previous_atr = float(df.iloc[i - 1]["ATR"])

            entry_price = open_price * (1 + SLIPPAGE)
            stop_distance = previous_atr * atr_multiplier

            if 0 < stop_distance < entry_price:
                stop_price = entry_price - stop_distance

                take_price = (
                    entry_price + stop_distance * REWARD_RISK
                )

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

                    if investment < MIN_ORDER_VALUE:
                        skipped_min_order += 1

                    elif total_cost > balance:
                        skipped_balance += 1

                    else:
                        balance -= total_cost

                        position = {
                            "entry": entry_price,
                            "entry_date": date,
                            "quantity": quantity,
                            "investment": investment,
                            "cost": total_cost,
                            "stop_price": stop_price,
                            "take_price": take_price
                        }

        # ----------------------------------
        # ПРОВЕРКА СТОПА В ДЕНЬ ВХОДА
        # ----------------------------------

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

        # ----------------------------------
        # ОЦЕНКА КАПИТАЛА
        # ----------------------------------

        equity = balance

        if position is not None:
            liquidation_price = (
                close * (1 - SLIPPAGE) * (1 - FEE_RATE)
            )

            equity += position["quantity"] * liquidation_price

        equity_history.append(equity)

    # ----------------------------------
    # ЗАКРЫТИЕ ПОЗИЦИИ В КОНЦЕ ПЕРИОДА
    # ----------------------------------

    if position is not None:
        final_row = df.iloc[end_index - 1]

        balance, trade = close_position(
            balance,
            position,
            float(final_row["close"]),
            final_row["timestamp"],
            "END OF PERIOD"
        )

        trades.append(trade)
        equity_history[-1] = balance

    return {
        "balance": balance,
        "trades": trades,
        "equity_history": equity_history,
        "skipped_min_order": skipped_min_order,
        "skipped_balance": skipped_balance
    }


# ==========================================
# DRAWDOWN
# ==========================================

def calculate_drawdown(history):
    peak = history[0]
    max_drawdown = 0.0

    for equity in history:
        peak = max(peak, equity)

        if peak > 0:
            drawdown = (peak - equity) / peak * 100
            max_drawdown = max(max_drawdown, drawdown)

    return max_drawdown


# ==========================================
# METRICS
# ==========================================

def calculate_metrics(result):
    trades = result["trades"]

    wins = [
        trade["profit"]
        for trade in trades
        if trade["profit"] > 0
    ]

    losses = [
        trade["profit"]
        for trade in trades
        if trade["profit"] < 0
    ]

    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    net_profit = result["balance"] - INITIAL_BALANCE

    return {
        "balance": result["balance"],
        "profit": net_profit,
        "return_pct": net_profit / INITIAL_BALANCE * 100,
        "trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "profit_factor": profit_factor,
        "drawdown": calculate_drawdown(
            result["equity_history"]
        ),
        "skipped_min_order": result["skipped_min_order"],
        "skipped_balance": result["skipped_balance"]
    }


# ==========================================
# PERIOD CREATION
# ==========================================

def create_periods(df):
    total = len(df)
    periods = []

    for period_number in range(NUMBER_OF_PERIODS):
        start = period_number * total // NUMBER_OF_PERIODS
        end = (period_number + 1) * total // NUMBER_OF_PERIODS

        if end > start:
            periods.append({
                "number": period_number + 1,
                "start": start,
                "end": end
            })

    return periods


# ==========================================
# PRINT RESULTS
# ==========================================

def print_result(period, atr_multiplier, result):
    metrics = calculate_metrics(result)

    print(
        f"\nПериод {period['number']} | "
        f"ATR x{atr_multiplier}"
    )

    print(
        f"Даты: {period['start_date']} -> "
        f"{period['end_date']}"
    )

    print(f"Конечный баланс: {metrics['balance']:.2f} USDT")
    print(f"Прибыль: {metrics['profit']:+.2f} USDT")
    print(f"Доходность: {metrics['return_pct']:+.2f}%")
    print(f"Сделок: {metrics['trades']}")
    print(f"Прибыльных: {metrics['wins']}")
    print(f"Убыточных: {metrics['losses']}")

    if metrics["profit_factor"] == float("inf"):
        print("Profit Factor: бесконечность")
    else:
        print(
            f"Profit Factor: "
            f"{metrics['profit_factor']:.2f}"
        )

    print(f"Просадка: {metrics['drawdown']:.2f}%")

    print(
        f"Пропущено: "
        f"минимальный ордер = {metrics['skipped_min_order']}, "
        f"недостаток баланса = {metrics['skipped_balance']}"
    )

    return metrics


# ==========================================
# SUMMARY TABLE
# ==========================================

def print_summary(all_results):
    print("\n" + "=" * 90)
    print("СВОДНАЯ ТАБЛИЦА BACKTEST 10.0")
    print("=" * 90)

    print(
        f"{'Период':<10}"
        f"{'ATR':<8}"
        f"{'Баланс':<12}"
        f"{'Доходность':<13}"
        f"{'Сделки':<9}"
        f"{'PF':<9}"
        f"{'Просадка':<10}"
    )

    for item in all_results:
        metrics = item["metrics"]

        pf = metrics["profit_factor"]

        if pf == float("inf"):
            pf_text = "INF"
        else:
            pf_text = f"{pf:.2f}"

        print(
            f"{item['period']:<10}"
            f"{item['atr']:<8.1f}"
            f"{metrics['balance']:<12.2f}"
            f"{metrics['return_pct']:<13.2f}"
            f"{metrics['trades']:<9}"
            f"{pf_text:<9}"
            f"{metrics['drawdown']:<10.2f}"
        )

    print("=" * 90)


# ==========================================
# MAIN
# ==========================================

def main():
    print("=" * 65)
    print("CLAUDE CRYPTO BOT — BACKTEST 10.0")
    print("BTC/USDT — ATR ROBUSTNESS TEST")
    print("=" * 65)

    print(f"Баланс: {INITIAL_BALANCE:.2f} USDT")
    print(f"Риск: {RISK_PER_TRADE * 100:.2f}%")
    print(f"Минимальный ордер: {MIN_ORDER_VALUE:.2f} USDT")
    print(f"Комиссия: {FEE_RATE * 100:.2f}% на сторону")
    print(f"Проскальзывание: {SLIPPAGE * 100:.2f}% на сторону")
    print(f"ATR варианты: {ATR_MULTIPLIERS}")

    market_data = get_all_market_data()

    if "BTC/USDT" not in market_data:
        print("ОШИБКА: нет данных BTC/USDT")
        return

    df = market_data["BTC/USDT"]

    # Исключаем незакрытую свечу
    df = df.iloc[:-1].copy().reset_index(drop=True)

    if len(df) < 300:
        print("Недостаточно исторических данных")
        return

    df = add_indicators(df)

    periods = create_periods(df)

    all_results = []

    print(f"\nВсего закрытых свечей: {len(df)}")

    for period in periods:
        start = period["start"]
        end = period["end"]

        period["start_date"] = str(
            df.iloc[start]["timestamp"]
        )

        period["end_date"] = str(
            df.iloc[end - 1]["timestamp"]
        )

        print("\n" + "#" * 65)
        print(f"ИСТОРИЧЕСКИЙ ПЕРИОД {period['number']}")
        print("#" * 65)

        print(f"Начало: {period['start_date']}")
        print(f"Конец: {period['end_date']}")

        for atr_multiplier in ATR_MULTIPLIERS:
            result = run_backtest(
                df,
                start,
                end,
                atr_multiplier
            )

            metrics = print_result(
                period,
                atr_multiplier,
                result
            )

            all_results.append({
                "period": period["number"],
                "atr": atr_multiplier,
                "metrics": metrics
            })

    print_summary(all_results)

    print("\n" + "=" * 65)
    print("BACKTEST 10.0 ЗАВЕРШЁН")
    print("BTC/USDT — ТОЛЬКО СИМУЛЯЦИЯ")
    print("РЕАЛЬНЫЕ ОРДЕРА НЕ ОТПРАВЛЯЮТСЯ")
    print("=" * 65)


if __name__ == "__main__":
    main()
