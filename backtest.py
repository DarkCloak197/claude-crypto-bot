
import pandas as pd

from data import get_historical_data


# ============================================================
# BACKTEST 14.0 — ADX THRESHOLD COMPARISON
# ============================================================

INITIAL_BALANCE = 50.0
RISK_PER_TRADE = 0.015
MIN_ORDER_VALUE = 5.0

ATR_MULTIPLIER = 1.5
REWARD_RISK = 2.0

ADX_THRESHOLDS = [15, 20, 25, 30, 35]

# Комиссия и проскальзывание указаны для одной стороны сделки.
SCENARIOS = {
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
        "slippage": 0.002,
    },
}


def get_dataframe():
    """Получаем исторические данные и приводим их к DataFrame."""

    raw_data = get_historical_data()

    if isinstance(raw_data, dict):
        if "BTC/USDT" in raw_data:
            df = raw_data["BTC/USDT"]
        elif len(raw_data) > 0:
            df = next(iter(raw_data.values()))
        else:
            raise ValueError("Словарь с историческими данными пуст.")
    else:
        df = raw_data

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Исторические данные должны быть DataFrame.")

    df = df.copy()

    required = ["open", "high", "low", "close"]
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(
            f"В данных отсутствуют необходимые столбцы: {missing}"
        )

    for column in required + (["volume"] if "volume" in df.columns else []):
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=required)
    df = df.sort_values("timestamp") if "timestamp" in df.columns else df
    df = df.drop_duplicates(
        subset=["timestamp"] if "timestamp" in df.columns else None
    )
    df = df.reset_index(drop=True)

    # Последняя дневная свеча может быть незакрытой.
    if "timestamp" in df.columns and len(df) > 1:
        now_ms = pd.Timestamp.now(tz="UTC").timestamp() * 1000
        last_timestamp = float(df.iloc[-1]["timestamp"])

        if now_ms - last_timestamp < 24 * 60 * 60 * 1000:
            df = df.iloc[:-1].reset_index(drop=True)

    if len(df) < 100:
        raise ValueError(
            f"Недостаточно закрытых свечей для теста: {len(df)}"
        )

    return df


def add_indicators(df):
    """Рассчитываем индикаторы."""

    df = df.copy()

    close = df["close"]
    high = df["high"]
    low = df["low"]

    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    df["MACD"] = ema12 - ema26
    df["MACD_SIGNAL"] = df["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    previous_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - previous_close).abs()
    tr3 = (low - previous_close).abs()

    true_range = pd.concat(
        [tr1, tr2, tr3],
        axis=1
    ).max(axis=1)

    df["ATR"] = true_range.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    # ADX по методу сглаживания Уайлдера.
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(0.0, index=df.index)
    minus_dm = pd.Series(0.0, index=df.index)

    plus_dm[(up_move > down_move) & (up_move > 0)] = (
        up_move[(up_move > down_move) & (up_move > 0)]
    )

    minus_dm[(down_move > up_move) & (down_move > 0)] = (
        down_move[(down_move > up_move) & (down_move > 0)]
    )

    atr_for_adx = true_range.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    smooth_plus = plus_dm.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    smooth_minus = minus_dm.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    plus_di = 100 * smooth_plus / atr_for_adx.replace(0, float("nan"))
    minus_di = 100 * smooth_minus / atr_for_adx.replace(0, float("nan"))

    denominator = (plus_di + minus_di).replace(0, float("nan"))

    dx = 100 * (plus_di - minus_di).abs() / denominator

    df["ADX"] = dx.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    return df


def calculate_signal(row, adx_threshold):
    """Сигнал только по уже закрытой свече."""

    values = [
        row["EMA20"],
        row["EMA50"],
        row["RSI"],
        row["MACD"],
        row["MACD_SIGNAL"],
        row["ATR"],
        row["ADX"],
    ]

    if any(pd.isna(value) for value in values):
        return False

    if row["EMA20"] <= row["EMA50"]:
        return False

    if not (50 <= row["RSI"] <= 70):
        return False

    if row["MACD"] <= row["MACD_SIGNAL"]:
        return False

    if adx_threshold is not None:
        if row["ADX"] < adx_threshold:
            return False

    return True


def run_backtest(df, adx_threshold, fee, slippage):
    """Один прогон симуляции."""

    balance = INITIAL_BALANCE
    peak_balance = INITIAL_BALANCE
    max_drawdown = 0.0

    trades = []
    position = None
    filtered_signals = 0

    start_balance = balance

    for i in range(60, len(df)):
        previous = df.iloc[i - 1]
        candle = df.iloc[i]

        # Сначала проверяем открытую позицию.
        if position is not None:
            stop_hit = candle["low"] <= position["stop"]
            target_hit = candle["high"] >= position["target"]

            exit_price = None
            exit_reason = None

            # Если стоп и цель задеты одной свечой,
            # считаем, что первым сработал стоп.
            if stop_hit:
                exit_price = position["stop"]
                exit_reason = "STOP"
            elif target_hit:
                exit_price = position["target"]
                exit_reason = "TARGET"

            if exit_price is not None:
                actual_exit = exit_price * (1 - slippage)

                exit_fee = (
                    position["quantity"] * actual_exit * fee
                )

                gross_result = (
                    position["quantity"]
                    * (actual_exit - position["entry"])
                )

                net_result = (
                    gross_result
                    - position["entry_fee"]
                    - exit_fee
                )

                balance += (
                    position["quantity"] * actual_exit
                    - exit_fee
                )

                # В балансе ранее уже была вычтена сумма покупки.
                # Возвращаем стоимость продажи и учитываем результат.
                balance = position["cash_before"] + net_result

                trades.append({
                    "result": net_result,
                    "reason": exit_reason,
                })

                position = None

                peak_balance = max(peak_balance, balance)

                if peak_balance > 0:
                    drawdown = (
                        (peak_balance - balance) / peak_balance
                    ) * 100

                    max_drawdown = max(max_drawdown, drawdown)

        # Если позиция закрылась, на этой же свече новую не открываем.
        if position is not None:
            continue

        # Сигнал формируется по предыдущей закрытой свече.
        if not calculate_signal(previous, adx_threshold):
            if (
                adx_threshold is not None
                and pd.notna(previous["ADX"])
                and previous["ADX"] < adx_threshold
                and previous["EMA20"] > previous["EMA50"]
                and 50 <= previous["RSI"] <= 70
                and previous["MACD"] > previous["MACD_SIGNAL"]
            ):
                filtered_signals += 1

            continue

        entry_price = float(candle["open"]) * (1 + slippage)

        atr = float(previous["ATR"])

        if atr <= 0 or entry_price <= 0:
            continue

        stop_distance = atr * ATR_MULTIPLIER
        stop_price = entry_price - stop_distance

        if stop_price <= 0:
            continue

        target_price = (
            entry_price + stop_distance * REWARD_RISK
        )

        risk_amount = balance * RISK_PER_TRADE

        # Учитываем комиссию при расчёте размера позиции.
        risk_per_unit = (
            stop_distance
            + entry_price * fee
            + stop_price * fee
            + entry_price * slippage
            + stop_price * slippage
        )

        if risk_per_unit <= 0:
            continue

        quantity = risk_amount / risk_per_unit

        # Спотовая торговля: нельзя потратить больше баланса.
        max_quantity = balance / (
            entry_price * (1 + fee)
        )

        quantity = min(quantity, max_quantity)

        order_value = quantity * entry_price

        if order_value < MIN_ORDER_VALUE:
            continue

        entry_fee = order_value * fee
        total_cost = order_value + entry_fee

        if total_cost > balance:
            continue

        cash_before = balance
        balance -= total_cost

        position = {
            "entry": entry_price,
            "quantity": quantity,
            "stop": stop_price,
            "target": target_price,
            "entry_fee": entry_fee,
            "cash_before": cash_before,
        }

    # Закрываем оставшуюся позицию по последней доступной цене.
    if position is not None:
        last_close = float(df.iloc[-1]["close"])
        actual_exit = last_close * (1 - slippage)

        exit_fee = position["quantity"] * actual_exit * fee

        gross_result = (
            position["quantity"]
            * (actual_exit - position["entry"])
        )

        net_result = (
            gross_result
            - position["entry_fee"]
            - exit_fee
        )

        balance = position["cash_before"] + net_result

        trades.append({
            "result": net_result,
            "reason": "END",
        })

    wins = [t["result"] for t in trades if t["result"] > 0]
    losses = [t["result"] for t in trades if t["result"] < 0]

    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    total_trades = len(trades)
    win_rate = (
        len(wins) / total_trades * 100
        if total_trades else 0.0
    )

    profit = balance - start_balance
    profit_percent = profit / start_balance * 100

    return {
        "balance": balance,
        "profit": profit,
        "profit_percent": profit_percent,
        "trades": total_trades,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "drawdown": max_drawdown,
        "filtered": filtered_signals,
    }


def main():
    print("=" * 65)
    print("CRYPTO BOT — BACKTEST 14.0")
    print("ADX THRESHOLD COMPARISON")
    print("=" * 65)

    df = get_dataframe()
    df = add_indicators(df)

    print(f"\nЗагружено закрытых свечей: {len(df)}")

    if "timestamp" in df.columns:
        first_date = pd.to_datetime(
            df.iloc[0]["timestamp"],
            unit="ms",
            utc=True
        ).strftime("%Y-%m-%d")

        last_date = pd.to_datetime(
            df.iloc[-1]["timestamp"],
            unit="ms",
            utc=True
        ).strftime("%Y-%m-%d")

        print(f"Период данных: {first_date} — {last_date}")

    print(f"Последний ADX: {df.iloc[-1]['ADX']:.2f}")

    # Три последовательных периода.
    chunk_size = len(df) // 3

    periods = [
        df.iloc[:chunk_size].reset_index(drop=True),
        df.iloc[chunk_size:chunk_size * 2].reset_index(drop=True),
        df.iloc[chunk_size * 2:].reset_index(drop=True),
    ]

    results = []

    for period_number, period_df in enumerate(periods, start=1):
        if len(period_df) < 100:
            print(f"\nПериод {period_number}: недостаточно данных.")
            continue

        if "timestamp" in period_df.columns:
            period_start = pd.to_datetime(
                period_df.iloc[0]["timestamp"],
                unit="ms",
                utc=True
            ).strftime("%Y-%m-%d")

            period_end = pd.to_datetime(
                period_df.iloc[-1]["timestamp"],
                unit="ms",
                utc=True
            ).strftime("%Y-%m-%d")
        else:
            period_start = "неизвестно"
            period_end = "неизвестно"

        print("\n" + "=" * 65)
        print(f"ПЕРИОД {period_number}: {period_start} — {period_end}")
        print("=" * 65)

        for threshold in [None] + ADX_THRESHOLDS:
            strategy_name = (
                "BASE" if threshold is None
                else f"ADX_{threshold}"
            )

            for scenario_name, costs in SCENARIOS.items():
                result = run_backtest(
                    period_df,
                    threshold,
                    costs["fee"],
                    costs["slippage"],
                )

                row = {
                    "period": period_number,
                    "strategy": strategy_name,
                    "scenario": scenario_name,
                    **result,
                }

                results.append(row)

                pf_text = (
                    "∞" if result["profit_factor"] == float("inf")
                    else f"{result['profit_factor']:.2f}"
                )

                print(
                    f"{strategy_name:8} | "
                    f"{scenario_name:8} | "
                    f"Баланс: {result['balance']:7.2f} | "
                    f"Прибыль: {result['profit_percent']:+7.2f}% | "
                    f"Сделок: {result['trades']:3} | "
                    f"Побед: {result['wins']:3} | "
                    f"Поражений: {result['losses']:3} | "
                    f"Win: {result['win_rate']:5.1f}% | "
                    f"PF: {pf_text:>5} | "
                    f"DD: {result['drawdown']:5.2f}% | "
                    f"ADX отсеял: {result['filtered']}"
                )

    print("\n" + "=" * 65)
    print("ИТОГОВАЯ СВОДКА")
    print("=" * 65)

    if not results:
        print("Нет результатов для отображения.")
        return

    summary = pd.DataFrame(results)

    for scenario_name in SCENARIOS:
        print(f"\nСЦЕНАРИЙ: {scenario_name}")
        print("-" * 65)

        scenario_df = summary[
            summary["scenario"] == scenario_name
        ]

        for strategy_name in (
            ["BASE"] + [f"ADX_{x}" for x in ADX_THRESHOLDS]
        ):
            strategy_df = scenario_df[
                scenario_df["strategy"] == strategy_name
            ]

            if strategy_df.empty:
                continue

            total_profit = strategy_df["profit"].sum()
            average_return = strategy_df["profit_percent"].mean()
            total_trades = strategy_df["trades"].sum()
            average_dd = strategy_df["drawdown"].mean()

            print(
                f"{strategy_name:8} | "
                f"Сумма прибыли: {total_profit:+7.2f} USDT | "
                f"Средняя доходность периода: {average_return:+6.2f}% | "
                f"Всего сделок: {total_trades:3} | "
                f"Средняя DD: {average_dd:5.2f}%"
            )

    print("\n" + "=" * 65)
    print("ТЕСТ ЗАВЕРШЁН")
    print("Это историческая симуляция, не реальные сделки.")
    print("Данные: OKX. Торговля на Bybit не выполнялась.")
    print("=" * 65)


if __name__ == "__main__":
    main()
