
from data import get_all_market_data
from indicators import add_indicators
from strategy import generate_signal
import pandas as pd


# ==================================================
# CLAUDE CRYPTO BOT — BACKTEST 12.0
# BTC/USDT — ADX FILTER TEST
# ==================================================

INITIAL_BALANCE = 50.0

FEE_RATE = 0.001
SLIPPAGE = 0.0005

RISK_PER_TRADE = 0.015
MIN_ORDER_VALUE = 5.0

ATR_MULTIPLIER = 1.5
REWARD_RISK = 2.0

NUMBER_OF_PERIODS = 3
ADX_PERIOD = 14

ENTRY_FILTERS = [
    {
        "name": "BASE",
        "min_adx": None
    },
    {
        "name": "ADX_20",
        "min_adx": 20.0
    },
    {
        "name": "ADX_25",
        "min_adx": 25.0
    }
]


# ==================================================
# ADX CALCULATION
# ==================================================

def add_adx(df, period=14):
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    previous_high = high.shift(1)
    previous_low = low.shift(1)
    previous_close = close.shift(1)

    up_move = high - previous_high
    down_move = previous_low - low

    plus_dm = pd.Series(
        0.0, index=df.index
    )

    minus_dm = pd.Series(
        0.0, index=df.index
    )

    plus_dm[
        (up_move > down_move) & (up_move > 0)
    ] = up_move[
        (up_move > down_move) & (up_move > 0)
    ]

    minus_dm[
        (down_move > up_move) & (down_move > 0)
    ] = down_move[
        (down_move > up_move) & (down_move > 0)
    ]

    tr1 = high - low
    tr2 = (high - previous_close).abs()
    tr3 = (low - previous_close).abs()

    true_range = pd.concat(
        [tr1, tr2, tr3],
        axis=1
    ).max(axis=1)

    # Сглаживание Уайлдера
    alpha = 1.0 / period

    atr = true_range.ewm(
        alpha=alpha,
        adjust=False,
        min_periods=period
    ).mean()

    smoothed_plus = plus_dm.ewm(
        alpha=alpha,
        adjust=False,
        min_periods=period
    ).mean()

    smoothed_minus = minus_dm.ewm(
        alpha=alpha,
        adjust=False,
        min_periods=period
    ).mean()

    plus_di = 100 * smoothed_plus / atr
    minus_di = 100 * smoothed_minus / atr

    denominator = plus_di + minus_di

    dx = (
        100
        * (plus_di - minus_di).abs()
        / denominator.replace(0, float("nan"))
    )

    adx = dx.ewm(
        alpha=alpha,
        adjust=False,
        min_periods=period
    ).mean()

    df = df.copy()
    df["ADX"] = adx

    return df


# ==================================================
# ADX FILTER
# ==================================================

def passes_adx_filter(row, entry_filter):
    minimum = entry_filter["min_adx"]

    if minimum is None:
        return True

    adx = row["ADX"]

    if pd.isna(adx):
        return False

    return float(adx) >= minimum


# ==================================================
# EXECUTION
# ==================================================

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


# ==================================================
# BACKTEST ENGINE
# ==================================================

def run_backtest(
    df,
    start_index,
    end_index,
    entry_filter
):
    balance = INITIAL_BALANCE
    position = None

    trades = []
    equity_history = [INITIAL_BALANCE]

    skipped_min_order = 0
    skipped_balance = 0
    filtered_signals = 0

    for i in range(start_index, end_index):
        row = df.iloc[i]

        open_price = float(row["open"])
        high = float(row["high"])
        low = float(row["low"])
        close = float(row["close"])
        date = row["timestamp"]

        # Только свечи до текущей
        history = df.iloc[:i]
        signal = generate_signal(history)

        had_position = position is not None
        closed_this_candle = False

        # ======================================
        # POSITION MANAGEMENT
        # ======================================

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

        # ======================================
        # ENTRY
        # ======================================

        if (
            position is None
            and not had_position
            and not closed_this_candle
            and signal == "BUY"
        ):
            previous_row = df.iloc[i - 1]

            if not passes_adx_filter(
                previous_row,
                entry_filter
            ):
                filtered_signals += 1

            else:
                previous_atr = float(previous_row["ATR"])

                entry_price = open_price * (1 + SLIPPAGE)
                stop_distance = previous_atr * ATR_MULTIPLIER

                if 0 < stop_distance < entry_price:
                    stop_price = entry_price - stop_distance

                    take_price = (
                        entry_price
                        + stop_distance * REWARD_RISK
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

        # ======================================
        # ENTRY CANDLE STOP / TAKE CHECK
        # ======================================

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

        # ======================================
        # EQUITY
        # ======================================

        equity = balance

        if position is not None:
            liquidation_price = (
                close * (1 - SLIPPAGE) * (1 - FEE_RATE)
            )

            equity += position["quantity"] * liquidation_price

        equity_history.append(equity)

    # ======================================
    # CLOSE AT END OF PERIOD
    # ======================================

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
        "skipped_balance": skipped_balance,
        "filtered_signals": filtered_signals
    }


# ==================================================
# DRAWDOWN
# ==================================================

def calculate_drawdown(history):
    peak = history[0]
    max_drawdown = 0.0

    for equity in history:
        peak = max(peak, equity)

        if peak > 0:
            drawdown = (peak - equity) / peak * 100
            max_drawdown = max(max_drawdown, drawdown)

    return max_drawdown


# ==================================================
# METRICS
# ==================================================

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
        "skipped_balance": result["skipped_balance"],
        "filtered_signals": result["filtered_signals"]
    }


# ==================================================
# PERIOD CREATION
# ==================================================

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


# ==================================================
# PRINT RESULT
# ==================================================

def print_result(period, entry_filter, result):
    metrics = calculate_metrics(result)

    print(
        f"\nПериод {period['number']} | "
        f"Фильтр: {entry_filter['name']}"
    )

    print(
        f"Даты: {period['start_date']} -> "
        f"{period['end_date']}"
    )

    print(f"Баланс: {metrics['balance']:.2f} USDT")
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
    print(f"Отсеяно ADX-сигналов: {metrics['filtered_signals']}")

    print(
        f"Пропущено: минимальный ордер = "
        f"{metrics['skipped_min_order']}, "
        f"недостаток баланса = "
        f"{metrics['skipped_balance']}"
    )

    return metrics


# ==================================================
# SUMMARY
# ==================================================

def print_summary(all_results):
    print("\n" + "=" * 115)
    print("СВОДНАЯ ТАБЛИЦА BACKTEST 12.0")
    print("=" * 115)

    print(
        f"{'Период':<9}"
        f"{'Фильтр':<13}"
        f"{'Баланс':<11}"
        f"{'Доход %':<11}"
        f"{'Сделки':<9}"
        f"{'PF':<9}"
        f"{'Просадка':<11}"
        f"{'Отсеяно':<9}"
    )

    for item in all_results:
        metrics = item["metrics"]

        pf = metrics["profit_factor"]

        if pf == float("inf"):
            pf_text = "INF"
        else:
            pf_text = f"{pf:.2f}"

        print(
            f"{item['period']:<9}"
            f"{item['filter']:<13}"
            f"{metrics['balance']:<11.2f}"
            f"{metrics['return_pct']:<11.2f}"
            f"{metrics['trades']:<9}"
            f"{pf_text:<9}"
            f"{metrics['drawdown']:<11.2f}"
            f"{metrics['filtered_signals']:<9}"
        )

    print("=" * 115)


# ==================================================
# MAIN
# ==================================================

def main():
    print("=" * 70)
    print("CLAUDE CRYPTO BOT — BACKTEST 12.0")
    print("BTC/USDT — ADX FILTER TEST")
    print("=" * 70)

    print(f"Баланс: {INITIAL_BALANCE:.2f} USDT")
    print(f"Риск: {RISK_PER_TRADE * 100:.2f}%")
    print(f"Минимальный ордер: {MIN_ORDER_VALUE:.2f} USDT")
    print(f"ATR множитель: {ATR_MULTIPLIER}")
    print(f"Reward/Risk: {REWARD_RISK}")
    print(f"ADX период: {ADX_PERIOD}")
    print(f"ADX фильтры: {[20, 25]}")
    print(f"Комиссия: {FEE_RATE * 100:.2f}% на сторону")
    print(f"Проскальзывание: {SLIPPAGE * 100:.2f}% на сторону")

    market_data = get_all_market_data()

    if "BTC/USDT" not in market_data:
        print("ОШИБКА: нет данных BTC/USDT")
        return

    df = market_data["BTC/USDT"]

    # Исключаем последнюю незакрытую свечу.
    df = df.iloc[:-1].copy().reset_index(drop=True)

    if len(df) < 300:
        print("Недостаточно исторических данных")
        return

    df = add_indicators(df)
    df = add_adx(df, ADX_PERIOD)

    if "ATR" not in df.columns:
        raise ValueError("В indicators.py не найден столбец ATR")

    periods = create_periods(df)

    all_results = []

    print(f"\nВсего закрытых свечей: {len(df)}")

    print(
        f"ADX рассчитан. "
        f"Последнее значение: {df.iloc[-1]['ADX']:.2f}"
    )

    for period in periods:
        start = period["start"]
        end = period["end"]

        period["start_date"] = str(
            df.iloc[start]["timestamp"]
        )

        period["end_date"] = str(
            df.iloc[end - 1]["timestamp"]
        )

        print("\n" + "#" * 70)
        print(f"ИСТОРИЧЕСКИЙ ПЕРИОД {period['number']}")
        print("#" * 70)

        print(f"Начало: {period['start_date']}")
        print(f"Конец: {period['end_date']}")

        for entry_filter in ENTRY_FILTERS:
            result = run_backtest(
                df,
                start,
                end,
                entry_filter
            )

            metrics = print_result(
                period,
                entry_filter,
                result
            )

            all_results.append({
                "period": period["number"],
                "filter": entry_filter["name"],
                "metrics": metrics
            })

    print_summary(all_results)

    print("\n" + "=" * 70)
    print("BACKTEST 12.0 ЗАВЕРШЁН")
    print("BTC/USDT — ТОЛЬКО СИМУЛЯЦИЯ")
    print("РЕАЛЬНЫЕ ОРДЕРА НЕ ОТПРАВЛЯЮТСЯ")
    print("=" * 70)


if __name__ == "__main__":
    main()
