
import pandas as pd

from data import get_all_market_data
from indicators import add_indicators
from strategy import generate_signal


# ============================================================
# BACKTEST 13.2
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
    "NORMAL": {"fee": 0.001, "slippage": 0.0005},
    "ELEVATED": {"fee": 0.0015, "slippage": 0.001},
    "STRESS": {"fee": 0.002, "slippage": 0.0015},
}

STRATEGIES = ["BASE", "ADX_25"]


# ============================================================
# EXTRACT MARKET DATA
# ============================================================

def extract_market_data(raw):
    """
    Поддерживает:
    - pandas DataFrame
    - словарь с BTC/USDT
    - словарь с OHLCV колонками
    - список свечей CCXT
    - вложенные словари data/candles/ohlcv
    """

    if raw is None:
        raise ValueError("Источник вернул пустые данные.")

    if isinstance(raw, pd.DataFrame):
        return raw.copy()

    if isinstance(raw, dict):

        print("Получен словарь. Ключи:", list(raw.keys()))

        # Сначала ищем точный символ
        if "BTC/USDT" in raw:
            return extract_market_data(raw["BTC/USDT"])

        # Возможные названия контейнера с данными
        possible_keys = [
            "data",
            "candles",
            "ohlcv",
            "history",
            "result",
            "BTCUSDT",
        ]

        for key in possible_keys:
            if key in raw:
                try:
                    return extract_market_data(raw[key])
                except (ValueError, TypeError):
                    pass

        # Словарь может содержать OHLCV колонки
        lowered = {
            str(k).strip().lower(): v
            for k, v in raw.items()
        }

        if all(
            key in lowered
            for key in ["open", "high", "low", "close"]
        ):
            return pd.DataFrame(lowered)

        # Если словарь содержит один элемент,
        # пробуем извлечь его значение
        if len(raw) == 1:
            return extract_market_data(
                next(iter(raw.values()))
            )

        # Пробуем найти вложенные данные
        for value in raw.values():
            if isinstance(value, (dict, list, tuple, pd.DataFrame)):
                try:
                    return extract_market_data(value)
                except (ValueError, TypeError):
                    pass

        raise ValueError(
            "Не удалось извлечь BTC/USDT из словаря. "
            f"Ключи: {list(raw.keys())}"
        )

    if isinstance(raw, (list, tuple)):

        if len(raw) == 0:
            raise ValueError("Список свечей пустой.")

        # Одна свеча: [timestamp, open, high, low, close, volume]
        if (
            isinstance(raw[0], (list, tuple))
            and len(raw[0]) >= 6
        ):
            return pd.DataFrame(
                raw,
                columns=[
                    "timestamp",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                ] + [
                    f"extra_{i}"
                    for i in range(len(raw[0]) - 6)
                ],
            )

        raise ValueError(
            "Список имеет неизвестную структуру. "
            f"Первый элемент: {str(raw[0])[:200]}"
        )

    raise TypeError(
        f"Неподдерживаемый тип данных: {type(raw)}"
    )


# ============================================================
# NORMALIZE OHLCV
# ============================================================

def normalize_market_data(raw):
    df = extract_market_data(raw)

    df = df.copy()

    df.columns = [
        str(col).strip().lower()
        for col in df.columns
    ]

    aliases = {
        "date": "timestamp",
        "datetime": "timestamp",
        "time": "timestamp",
        "vol": "volume",
    }

    df = df.rename(columns=aliases)

    # Если DataFrame имеет стандартные числовые
    # названия колонок от CCXT
    if "timestamp" not in df.columns:
        if all(col in df.columns for col in ["0", "1", "2", "3", "4", "5"]):
            df = df.rename(columns={
                "0": "timestamp",
                "1": "open",
                "2": "high",
                "3": "low",
                "4": "close",
                "5": "volume",
            })

    # Если timestamp хранится в индексе
    if "timestamp" not in df.columns:
        df = df.reset_index()
        df.columns = [
            str(col).strip().lower()
            for col in df.columns
        ]
        df = df.rename(columns=aliases)

    # Поддержка стандартных безымянных колонок
    if not all(
        col in df.columns
        for col in ["timestamp", "open", "high", "low", "close"]
    ):
        if len(df.columns) >= 6:
            df = df.iloc[:, :6].copy()
            df.columns = [
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
            ]

    required = [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Нет колонок {missing}. "
            f"Получены: {list(df.columns)}"
        )

    if "volume" not in df.columns:
        df["volume"] = 0.0

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    df = df.dropna(
        subset=["open", "high", "low", "close"]
    )

    # Timestamp: миллисекунды, секунды или дата
    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        median_timestamp = df["timestamp"].median()

        if median_timestamp > 1e14:
            unit = "us"
        elif median_timestamp > 1e11:
            unit = "ms"
        else:
            unit = "s"

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            unit=unit,
            utc=True,
            errors="coerce",
        )
    else:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            utc=True,
            errors="coerce",
        )

    df = df.dropna(subset=["timestamp"])
    df = df.sort_values("timestamp")
    df = df.drop_duplicates(subset=["timestamp"])
    df = df.reset_index(drop=True)

    print("\nФОРМАТ ДАННЫХ:")
    print("Колонки:", list(df.columns))
    print("Количество свечей:", len(df))
    print("Первая свеча:", df.iloc[0]["timestamp"])
    print("Последняя свеча:", df.iloc[-1]["timestamp"])

    return df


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

    plus_condition = (
        (up_move > down_move) &
        (up_move > 0)
    )

    minus_condition = (
        (down_move > up_move) &
        (down_move > 0)
    )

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

    denominator = (
        plus_di + minus_di
    ).replace(0, float("nan"))

    dx = (
        100 *
        (plus_di - minus_di).abs() /
        denominator
    )

    df["ADX"] = dx.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    return df


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    initial_balance,
    final_balance,
    trades,
    equity_curve,
):
    profits = [
        trade["net_profit"]
        for trade in trades
    ]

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
            drawdown = (
                (peak - equity) / peak
            ) * 100

            max_drawdown = max(
                max_drawdown,
                drawdown,
            )

    net_profit = final_balance - initial_balance

    return {
        "final_balance": final_balance,
        "net_profit": net_profit,
        "return_percent": (
            net_profit / initial_balance
        ) * 100,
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

    for i in range(1, len(df)):
        candle = df.iloc[i]
        previous = df.iloc[i - 1]

        signal = generate_signal(df.iloc[:i])

        # ----------------------------------------------------
        # EXIT
        # ----------------------------------------------------

        if position is not None:
            exit_price = None
            exit_reason = None

            # Если стоп и цель задеты одной свечой,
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
                executed_exit = (
                    exit_price * (1 - slippage)
                )

                gross_exit = (
                    executed_exit *
                    position["quantity"]
                )

                exit_fee = gross_exit * fee_rate
                net_received = gross_exit - exit_fee

                net_profit = (
                    net_received -
                    position["entry_cost"]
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

                if (
                    pd.isna(adx_value) or
                    adx_value < ADX_THRESHOLD
                ):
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
                entry_price +
                stop_distance * REWARD_RISK
            )

            executed_entry = (
                entry_price * (1 + slippage)
            )

            risk_amount = balance * RISK_PER_TRADE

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

        # Оценка капитала с учётом открытой позиции
        if position is not None:
            unrealized = (
                position["quantity"] *
                candle["close"]
            )

            equity_curve.append(
                balance + unrealized
            )
        else:
            equity_curve.append(balance)

    # --------------------------------------------------------
    # CLOSE OPEN POSITION AT PERIOD END
    # --------------------------------------------------------

    if position is not None:
        last_candle = df.iloc[-1]

        executed_exit = (
            last_candle["close"] * (1 - slippage)
        )

        gross_exit = (
            executed_exit *
            position["quantity"]
        )

        exit_fee = gross_exit * fee_rate
        net_received = gross_exit - exit_fee

        net_profit = (
            net_received -
            position["entry_cost"]
        )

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
            "net_profit": net_profit,
            "balance_after": balance,
        })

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
# OUTPUT
# ============================================================

def print_trade_journal(trades):
    print("\nЖУРНАЛ СДЕЛОК")
    print("-" * 110)

    if not trades:
        print("Сделок нет.")
        return

    for number, trade in enumerate(trades, 1):
        print(
            f"{number:02d} | "
            f"{trade['entry_date']} -> "
            f"{trade['exit_date']} | "
            f"Вход: {trade['entry_price']:.2f} | "
            f"Выход: {trade['exit_price']:.2f} | "
            f"{trade['exit_reason']} | "
            f"{trade['net_profit']:+.4f} USDT"
        )


def print_metrics(period, strategy, scenario, metrics):
    print("\n" + "=" * 75)
    print(
        f"ПЕРИОД {period} | "
        f"{strategy} | {scenario}"
    )
    print("=" * 75)

    print(
        f"Баланс: {metrics['final_balance']:.4f} USDT"
    )

    print(
        f"Прибыль: {metrics['net_profit']:+.4f} USDT"
    )

    print(
        f"Доходность: {metrics['return_percent']:+.2f}%"
    )

    print(f"Сделок: {metrics['trades']}")
    print(f"Прибыльных: {metrics['wins']}")
    print(f"Убыточных: {metrics['losses']}")

    print(
        f"Profit Factor: {metrics['profit_factor']:.2f}"
    )

    print(
        f"Просадка: {metrics['drawdown']:.2f}%"
    )

    print(
        f"Отсеяно ADX: {metrics['filtered_signals']}"
    )

    print(
        f"Пропущено: минимальный ордер = "
        f"{metrics['skipped_min_order']}"
    )

    print(
        f"Пропущено: недостаток баланса = "
        f"{metrics['skipped_balance']}"
    )

    print_trade_journal(metrics["trade_list"])


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 75)
    print("CLAUDE CRYPTO BOT — BACKTEST 13.2")
    print("BTC/USDT — COST ROBUSTNESS TEST")
    print("=" * 75)

    print(f"Баланс: {INITIAL_BALANCE:.2f} USDT")
    print(f"Риск: {RISK_PER_TRADE * 100:.2f}%")
    print(f"ATR множитель: {ATR_MULTIPLIER}")
    print(f"Reward/Risk: {REWARD_RISK}")
    print(f"ADX фильтр: {ADX_THRESHOLD}")

    print("\nЗагрузка истории BTC/USDT...")

    raw_data = get_all_market_data()

    if raw_data is None:
        raise ValueError("Источник не вернул данные.")

    df = normalize_market_data(raw_data)

    if len(df) < 200:
        raise ValueError(
            f"Недостаточно свечей: {len(df)}"
        )

    print("\nРасчёт индикаторов...")

    df = add_indicators(df)

    if "ATR" not in df.columns:
        raise ValueError(
            "indicators.py не создал колонку ATR. "
            f"Колонки: {list(df.columns)}"
        )

    df = add_adx(df, ADX_PERIOD)

    # Исключаем последнюю потенциально незакрытую свечу
    df = df.iloc[:-1].copy()
    df = df.reset_index(drop=True)

    if len(df) < 200:
        raise ValueError(
            "Недостаточно закрытых свечей."
        )

    print(f"\nЗакрытых свечей: {len(df)}")
    print(
        f"Последнее значение ADX: "
        f"{df['ADX'].iloc[-1]:.2f}"
    )

    period_size = len(df) // NUMBER_OF_PERIODS

    results = []

    for period in range(NUMBER_OF_PERIODS):

        start = period * period_size

        if period == NUMBER_OF_PERIODS - 1:
            end = len(df)
        else:
            end = (period + 1) * period_size

        period_df = df.iloc[start:end].copy()
        period_df = period_df.reset_index(drop=True)

        print("\n" + "#" * 75)
        print(f"ИСТОРИЧЕСКИЙ ПЕРИОД {period + 1}")
        print("#" * 75)

        print(
            f"Начало: {period_df.iloc[0]['timestamp']}"
        )

        print(
            f"Конец: {period_df.iloc[-1]['timestamp']}"
        )

        for scenario_name, costs in COST_SCENARIOS.items():

            for strategy_name in STRATEGIES:

                metrics = run_backtest(
                    df=period_df,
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

    print("\n" + "=" * 115)
    print("СВОДНАЯ ТАБЛИЦА BACKTEST 13.2")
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
    print("BACKTEST 13.2 ЗАВЕРШЁН")
    print("BTC/USDT — ТОЛЬКО СИМУЛЯЦИЯ")
    print("РЕАЛЬНЫЕ ОРДЕРА НЕ ОТПРАВЛЯЮТСЯ")
    print("=" * 75)


if __name__ == "__main__":
    main()
