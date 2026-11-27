
import pandas as pd

from data import get_all_market_data
from indicators import add_indicators
from strategy import generate_signal


# ============================================================
# BACKTEST 13.0 — COST ROBUSTNESS + TRADE JOURNAL
# ============================================================

INITIAL_BALANCE = 50.0
RISK_PER_TRADE = 0.015
MIN_ORDER_VALUE = 5.0

ATR_MULTIPLIER = 1.5
REWARD_RISK = 2.0
ADX_PERIOD = 14
ADX_THRESHOLD = 25

NUMBER_OF_PERIODS = 3

COST_SCENARIOS = {
    "NORMAL": {
        "fee": 0.001,
        "slippage": 0.0005,
    },
    "ELEVATED": {
        "fee": 0.0015,
        "slippage": 0.001,
    },
    "STRESS": {
        "fee": 0.002,
        "slippage": 0.0015,
    },
}

STRATEGIES = ["BASE", "ADX_25"]


# ============================================================
# ADX
# ============================================================

def add_adx(df, period=14):
    df = df.copy()

    high = df["high"]
    low = df["low"]
    close = df["close"]

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(0.0, index=df.index)
    minus_dm = pd.Series(0.0, index=df.index)

    plus_condition = (up_move > down_move) & (up_move > 0)
    minus_condition = (down_move > up_move) & (down_move > 0)

    plus_dm.loc[plus_condition] = up_move.loc[plus_condition]
    minus_dm.loc[minus_condition] = down_move.loc[minus_condition]

    previous_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    smoothed_tr = tr.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    smoothed_plus = plus_dm.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    smoothed_minus = minus_dm.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    plus_di = 100 * smoothed_plus / smoothed_tr
    minus_di = 100 * smoothed_minus / smoothed_tr

    denominator = (plus_di + minus_di).replace(0, float("nan"))

    dx = 100 * (plus_di - minus_di).abs() / denominator

    df["ADX"] = dx.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    return df


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(initial_balance, final_balance, trades, equity_curve):
    profits = [trade["net_profit"] for trade in trades]

    wins = [p for p in profits if p > 0]
    losses = [p for p in profits if p <= 0]

    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    peak = initial_balance
    max_drawdown = 0.0

    for equity in equity_curve:
        peak = max(peak, equity)

        if peak > 0:
            drawdown = (peak - equity) / peak * 100
            max_drawdown = max(max_drawdown, drawdown)

    net_profit = final_balance - initial_balance
    return_percent = net_profit / initial_balance * 100

    return {
        "final_balance": final_balance,
        "net_profit": net_profit,
        "return_percent": return_percent,
        "trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "profit_factor": profit_factor,
        "drawdown": max_drawdown,
    }


# ============================================================
# BACKTEST ENGINE
# ============================================================

def run_backtest(
    df,
    start_index,
    end_index,
    strategy_name,
    fee_rate,
    slippage,
):
    balance = INITIAL_BALANCE
    position = None

    trades = []
    equity_curve = [balance]

    filtered_signals = 0
    skipped_min_order = 0
    skipped_balance = 0

    for i in range(start_index, end_index):
        candle = df.iloc[i]
        previous = df.iloc[i - 1]

        signal = generate_signal(df.iloc[:i])

        # ----------------------------------------------------
        # EXIT
        # ----------------------------------------------------

        if position is not None:
            exit_price = None
            exit_reason = None

            # Консервативное допущение:
            # если стоп и цель задеты одной свечой,
            # считаем, что первым сработал стоп.
            if candle["low"] <= position["stop"]:
                exit_price = min(
                    position["stop"],
                    candle["open"],
                )
                exit_reason = "STOP"

            elif candle["high"] >= position["target"]:
                exit_price = position["target"]
                exit_reason = "TAKE_PROFIT"

            if exit_price is not None:
                executed_exit = exit_price * (1 - slippage)

                gross_exit = executed_exit * position["quantity"]
                exit_fee = gross_exit * fee_rate

                net_received = gross_exit - exit_fee

                net_profit = (
                    net_received
                    - position["entry_cost"]
                )

                balance += net_received

                trades.append({
                    "entry_date": position["entry_date"],
                    "exit_date": candle["timestamp"],
                    "entry_price": position["entry_price"],
                    "exit_price": executed_exit,
                    "quantity": position["quantity"],
                    "stop": position["stop"],
                    "target": position["target"],
                    "exit_reason": exit_reason,
                    "entry_cost": position["entry_cost"],
                    "exit_fee": exit_fee,
                    "net_profit": net_profit,
                    "balance_after": balance,
                })

                position = None

        # ----------------------------------------------------
        # ENTRY
        # ----------------------------------------------------

        if position is None and signal == "BUY":

            if strategy_name == "ADX_25":
                adx_value = previous["ADX"]

                if pd.isna(adx_value) or adx_value < ADX_THRESHOLD:
                    filtered_signals += 1
                    equity_curve.append(balance)
                    continue

            atr = previous["ATR"]

            if pd.isna(atr) or atr <= 0:
                equity_curve.append(balance)
                continue

            entry_price = candle["open"]

            stop_distance = atr * ATR_MULTIPLIER
            stop_price = entry_price - stop_distance

            if stop_price <= 0:
                equity_curve.append(balance)
                continue

            target_price = (
                entry_price
                + stop_distance * REWARD_RISK
            )

            executed_entry = entry_price * (1 + slippage)

            risk_amount = balance * RISK_PER_TRADE

            # Учитываем комиссии и проскальзывание
            # при расчёте размера позиции.
            risk_per_unit = (
                executed_entry
                - stop_price * (1 - slippage)
                + executed_entry * fee_rate
                + stop_price * (1 - slippage) * fee_rate
            )

            if risk_per_unit <= 0:
                equity_curve.append(balance)
                continue

            quantity = risk_amount / risk_per_unit

            entry_value = executed_entry * quantity
            entry_fee = entry_value * fee_rate
            total_entry_cost = entry_value + entry_fee

            if entry_value < MIN_ORDER_VALUE:
                skipped_min_order += 1
                equity_curve.append(balance)
                continue

            if total_entry_cost > balance:
                skipped_balance += 1
                equity_curve.append(balance)
                continue

            balance -= total_entry_cost

            position = {
                "entry_date": candle["timestamp"],
                "entry_price": executed_entry,
                "quantity": quantity,
                "stop": stop_price,
                "target": target_price,
                "entry_cost": total_entry_cost,
            }

        # Рыночная стоимость открытой позиции
        # учитывается для расчёта просадки.
        if position is not None:
            unrealized = (
                position["quantity"] * candle["close"]
            )
            equity_curve.append(balance + unrealized)
        else:
            equity_curve.append(balance)

    # --------------------------------------------------------
    # CLOSE OPEN POSITION AT PERIOD END
    # --------------------------------------------------------

    if position is not None:
        last_candle = df.iloc[end_index - 1]

        executed_exit = last_candle["close"] * (1 - slippage)

        gross_exit = executed_exit * position["quantity"]
        exit_fee = gross_exit * fee_rate
        net_received = gross_exit - exit_fee

        net_profit = net_received - position["entry_cost"]

        balance += net_received

        trades.append({
            "entry_date": position["entry_date"],
            "exit_date": last_candle["timestamp"],
            "entry_price": position["entry_price"],
            "exit_price": executed_exit,
            "quantity": position["quantity"],
            "stop": position["stop"],
            "target": position["target"],
            "exit_reason": "PERIOD_END",
            "entry_cost": position["entry_cost"],
            "exit_fee": exit_fee,
            "net_profit": net_profit,
            "balance_after": balance,
        })

        position = None
        equity_curve.append(balance)

    metrics = calculate_metrics(
        INITIAL_BALANCE,
        balance,
        trades,
        equity_curve,
    )

    metrics["filtered_signals"] = filtered_signals
    metrics["skipped_min_order"] = skipped_min_order
    metrics["skipped_balance"] = skipped_balance
    metrics["trade_list"] = trades

    return metrics


# ============================================================
# PRINT RESULTS
# ============================================================

def print_trade_journal(trades):
    if not trades:
        print("Сделок нет.")
        return

    print("\nЖУРНАЛ СДЕЛОК")
    print("-" * 115)

    for number, trade in enumerate(trades, 1):
        print(
            f"{number:02d} | "
            f"{trade['entry_date']} -> {trade['exit_date']} | "
            f"Вход: {trade['entry_price']:.2f} | "
            f"Выход: {trade['exit_price']:.2f} | "
            f"Причина: {trade['exit_reason']} | "
            f"Результат: {trade['net_profit']:+.4f} USDT"
        )


def print_metrics(period_number, strategy, scenario, metrics):
    print("\n" + "=" * 75)
    print(
        f"ПЕРИОД {period_number} | "
        f"{strategy} | {scenario}"
    )
    print("=" * 75)

    print(f"Баланс: {metrics['final_balance']:.4f} USDT")
    print(f"Прибыль: {metrics['net_profit']:+.4f} USDT")
    print(f"Доходность: {metrics['return_percent']:+.2f}%")
    print(f"Сделок: {metrics['trades']}")
    print(f"Прибыльных: {metrics['wins']}")
    print(f"Убыточных: {metrics['losses']}")
    print(f"Profit Factor: {metrics['profit_factor']:.2f}")
    print(f"Просадка: {metrics['drawdown']:.2f}%")
    print(f"Отсеяно сигналов: {metrics['filtered_signals']}")
    print(f"Пропущено из-за минимального ордера: {metrics['skipped_min_order']}")
    print(f"Пропущено из-за баланса: {metrics['skipped_balance']}")

    print_trade_journal(metrics["trade_list"])


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 75)
    print("CLAUDE CRYPTO BOT — BACKTEST 13.0")
    print("BTC/USDT — COST ROBUSTNESS TEST")
    print("=" * 75)

    print(f"Начальный баланс: {INITIAL_BALANCE:.2f} USDT")
    print(f"Риск на сделку: {RISK_PER_TRADE * 100:.2f}%")
    print(f"ATR множитель: {ATR_MULTIPLIER}")
    print(f"Reward/Risk: {REWARD_RISK}")
    print(f"ADX фильтр: {ADX_THRESHOLD}")
    print(f"Сценарии издержек: {list(COST_SCENARIOS.keys())}")

    print("\nЗагрузка истории BTC/USDT...")

    df = get_all_market_data()

    if df is None or len(df) == 0:
        raise ValueError("Не удалось загрузить рыночные данные.")

    df = add_indicators(df)
    df = add_adx(df, ADX_PERIOD)

    # Исключаем последнюю незакрытую дневную свечу.
    df = df.iloc[:-1].copy()
    df = df.reset_index(drop=True)

    if len(df) < 200:
        raise ValueError("Недостаточно исторических свечей для теста.")

    print(f"Закрытых свечей: {len(df)}")
    print(f"Последнее значение ADX: {df['ADX'].iloc[-1]:.2f}")

    # Разделение на три последовательных периода.
    period_size = len(df) // NUMBER_OF_PERIODS

    results = []

    for period in range(NUMBER_OF_PERIODS):
        start = period * period_size

        if period == NUMBER_OF_PERIODS - 1:
            end = len(df)
        else:
            end = (period + 1) * period_size

        period_df = df.iloc[start:end].copy()

        print("\n" + "#" * 75)
        print(f"ИСТОРИЧЕСКИЙ ПЕРИОД {period + 1}")
        print("#" * 75)
        print(f"Начало: {period_df.iloc[0]['timestamp']}")
        print(f"Конец: {period_df.iloc[-1]['timestamp']}")

        for scenario_name, costs in COST_SCENARIOS.items():
            for strategy_name in STRATEGIES:

                metrics = run_backtest(
                    df=period_df,
                    start_index=1,
                    end_index=len(period_df),
                    strategy_name=strategy_name,
                    fee_rate=costs["fee"],
                    slippage=costs["slippage"],
                )

                print_metrics(
                    period + 1,
                    strategy_name,
                    scenario_name,
                    metrics,
                )

                results.append({
                    "period": period + 1,
                    "strategy": strategy_name,
                    "scenario": scenario_name,
                    "balance": metrics["final_balance"],
                    "profit": metrics["net_profit"],
                    "return": metrics["return_percent"],
                    "trades": metrics["trades"],
                    "profit_factor": metrics["profit_factor"],
                    "drawdown": metrics["drawdown"],
                })

    # --------------------------------------------------------
    # SUMMARY TABLE
    # --------------------------------------------------------

    print("\n" + "=" * 115)
    print("СВОДНАЯ ТАБЛИЦА BACKTEST 13.0")
    print("=" * 115)

    summary = pd.DataFrame(results)

    print(
        summary.to_string(
            index=False,
            formatters={
                "balance": "{:.2f}".format,
                "profit": "{:+.2f}".format,
                "return": "{:+.2f}%".format,
                "profit_factor": "{:.2f}".format,
                "drawdown": "{:.2f}%".format,
            },
        )
    )

    print("\n" + "=" * 75)
    print("BACKTEST 13.0 ЗАВЕРШЁН")
    print("BTC/USDT — ТОЛЬКО СИМУЛЯЦИЯ")
    print("РЕАЛЬНЫЕ ОРДЕРА НЕ ОТПРАВЛЯЮТСЯ")
    print("=" * 75)


if __name__ == "__main__":
    main()
