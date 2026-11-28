import os

import numpy as np
import pandas as pd

from data import get_all_market_data

# ============================================================
# BACKTEST 14.2 — ДОСТОВЕРНОСТЬ ИСТОРИЧЕСКОГО ТЕСТА
# Стратегия и параметры те же, что в 14.1.
# Исправлены: просадка по equity, свеча входа, гэпы стопа,
# последняя позиция, ADX (Уайлдер), вход в свечу выхода.
# ============================================================

VERSION = "14.2"

# ---------- Параметры стратегии (НЕ менялись) ----------
INITIAL_BALANCE = 50.0
RISK_PER_TRADE = 0.015
MIN_ORDER_VALUE = 5.0

ATR_MULTIPLIER = 1.5
REWARD_RISK = 2.0

ADX_THRESHOLDS = [15, 20, 25, 30, 35]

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

# ---------- Настройки теста 14.2 ----------
TEST_YEARS = 3          # длина непрерывного теста
MIN_START_INDEX = 60    # прогрев индикаторов (как в 14.1)
ADX_PERIOD = 14
RUN_SELF_TESTS = True   # автопроверки перед основным тестом
OUTPUT_DIR = "backtest_output"


# ============================================================
# ДАННЫЕ
# ============================================================

def get_dataframe():
    """Получаем данные через реальную функцию из data.py."""

    market_data = get_all_market_data()

    if not isinstance(market_data, dict):
        raise TypeError("get_all_market_data() должен вернуть словарь.")

    if "BTC/USDT" not in market_data:
        raise ValueError(
            "BTC/USDT отсутствует в данных. "
            f"Полученные символы: {list(market_data.keys())}"
        )

    df = market_data["BTC/USDT"].copy()

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Данные BTC/USDT должны быть DataFrame.")

    required = ["timestamp", "open", "high", "low", "close"]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Отсутствуют столбцы: {missing}")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="coerce"
    )

    for column in ["open", "high", "low", "close"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(subset=required)

    df = df.sort_values("timestamp")
    df = df.drop_duplicates(subset=["timestamp"])
    df = df.reset_index(drop=True)

    # Убираем последнюю незакрытую дневную свечу.
    now = pd.Timestamp.now(tz="UTC")

    if len(df) > 0:
        last_timestamp = df.iloc[-1]["timestamp"]
        candle_end = last_timestamp + pd.Timedelta(days=1)

        if candle_end > now:
            df = df.iloc[:-1].reset_index(drop=True)

    if len(df) < 100:
        raise ValueError(
            f"Недостаточно закрытых свечей: {len(df)}"
        )

    # Проверка пропусков в датах (дыры в данных искажают тест).
    day_gaps = df["timestamp"].diff().dropna()
    holes = int((day_gaps > pd.Timedelta(days=1)).sum())

    if holes > 0:
        print(
            f"ВНИМАНИЕ: в данных найдено пропусков между свечами: "
            f"{holes}. Результаты могут быть неточными."
        )

    return df


# ============================================================
# ИНДИКАТОРЫ
# ============================================================

def calculate_adx(high, low, close, period=ADX_PERIOD):
    """
    ADX по Уайлдеру (Wilder).

    1. TR, +DM, -DM считаются со 2-й свечи (нужна предыдущая).
    2. Первое сглаженное значение = СУММА первых `period` значений.
    3. Дальше: S = S - S/period + новое значение.
    4. +DI = 100 * S(+DM) / S(TR), -DI = 100 * S(-DM) / S(TR).
    5. DX = 100 * |+DI - -DI| / (+DI + -DI).
    6. Первый ADX = среднее первых `period` значений DX.
    7. Дальше: ADX = (ADX_пред * (period-1) + DX) / period.

    Первый ADX появляется на индексе 2*period - 1 (для 14 — это 27).
    """

    h = high.to_numpy(dtype=float)
    l = low.to_numpy(dtype=float)
    c = close.to_numpy(dtype=float)
    n = len(h)

    nan_array = lambda: np.full(n, np.nan)

    plus_di = nan_array()
    minus_di = nan_array()
    dx = nan_array()
    adx = nan_array()

    if n < 2 * period + 1:
        return pd.DataFrame(
            {
                "PLUS_DI": plus_di,
                "MINUS_DI": minus_di,
                "DX": dx,
                "ADX": adx,
            },
            index=high.index,
        )

    tr = np.zeros(n)
    plus_dm = np.zeros(n)
    minus_dm = np.zeros(n)

    for i in range(1, n):
        up_move = h[i] - h[i - 1]
        down_move = l[i - 1] - l[i]

        if up_move > down_move and up_move > 0:
            plus_dm[i] = up_move

        if down_move > up_move and down_move > 0:
            minus_dm[i] = down_move

        tr[i] = max(
            h[i] - l[i],
            abs(h[i] - c[i - 1]),
            abs(l[i] - c[i - 1]),
        )

    smooth_tr = tr[1:period + 1].sum()
    smooth_plus = plus_dm[1:period + 1].sum()
    smooth_minus = minus_dm[1:period + 1].sum()

    for i in range(period, n):
        if i > period:
            smooth_tr = smooth_tr - smooth_tr / period + tr[i]
            smooth_plus = smooth_plus - smooth_plus / period + plus_dm[i]
            smooth_minus = smooth_minus - smooth_minus / period + minus_dm[i]

        if smooth_tr > 0:
            plus_di[i] = 100 * smooth_plus / smooth_tr
            minus_di[i] = 100 * smooth_minus / smooth_tr
        else:
            plus_di[i] = 0.0
            minus_di[i] = 0.0

        di_sum = plus_di[i] + minus_di[i]

        if di_sum > 0:
            dx[i] = 100 * abs(plus_di[i] - minus_di[i]) / di_sum
        else:
            dx[i] = 0.0

    first_adx = 2 * period - 1
    adx[first_adx] = dx[period:first_adx + 1].mean()

    for i in range(first_adx + 1, n):
        adx[i] = (adx[i - 1] * (period - 1) + dx[i]) / period

    return pd.DataFrame(
        {
            "PLUS_DI": plus_di,
            "MINUS_DI": minus_di,
            "DX": dx,
            "ADX": adx,
        },
        index=high.index,
    )


def add_indicators(df):
    """Рассчитываем технические индикаторы."""

    df = df.copy()

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # --- EMA, RSI, MACD, ATR: без изменений относительно 14.1 ---

    df["EMA20"] = close.ewm(
        span=20,
        adjust=False
    ).mean()

    df["EMA50"] = close.ewm(
        span=50,
        adjust=False
    ).mean()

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

    ema12 = close.ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = close.ewm(
        span=26,
        adjust=False
    ).mean()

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

    # --- ADX: исправлен (настоящее сглаживание Уайлдера) ---
    adx_frame = calculate_adx(high, low, close, ADX_PERIOD)

    for column in ["PLUS_DI", "MINUS_DI", "DX", "ADX"]:
        df[column] = adx_frame[column]

    return df


def calculate_signal(row, adx_threshold):
    """Проверяем условия входа по закрытой свече (без изменений)."""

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

    if not 50 <= row["RSI"] <= 70:
        return False

    if row["MACD"] <= row["MACD_SIGNAL"]:
        return False

    if adx_threshold is not None:
        if row["ADX"] < adx_threshold:
            return False

    return True


def blocked_only_by_adx(row, adx_threshold):
    """Сигнал был бы, но его отсёк только фильтр ADX."""

    return (
        adx_threshold is not None
        and pd.notna(row["ADX"])
        and row["ADX"] < adx_threshold
        and row["EMA20"] > row["EMA50"]
        and 50 <= row["RSI"] <= 70
        and row["MACD"] > row["MACD_SIGNAL"]
    )


# ============================================================
# ДВИЖОК ТЕСТА
# ============================================================

def find_exit(position, candle, check_gap):
    """
    Ищем выход внутри свечи. Порядок проверки консервативный:

    1. Гэп: свеча открылась НИЖЕ стопа -> выход по цене открытия.
    2. Low достиг стопа -> выход по стопу.
    3. High достиг цели -> выход по цели.

    Если в одной свече достигнуты и стоп, и цель — побеждает стоп.
    Цель исполняется ровно по цене цели (гэп вверх в плюс не
    засчитывается — это сознательно осторожное допущение).
    """

    if check_gap and candle["open"] <= position["stop"]:
        return float(candle["open"]), "STOP_GAP"

    if candle["low"] <= position["stop"]:
        return position["stop"], "STOP"

    if candle["high"] >= position["target"]:
        return position["target"], "TARGET"

    return None, None


def open_position(previous, candle, index, cash, fee, slippage):
    """Открываем позицию по цене открытия свечи `index`."""

    open_price = float(candle["open"])
    entry_price = open_price * (1 + slippage)
    atr = float(previous["ATR"])

    if atr <= 0 or entry_price <= 0:
        return None

    stop_distance = atr * ATR_MULTIPLIER
    stop_price = entry_price - stop_distance

    if stop_price <= 0:
        return None

    target_price = entry_price + stop_distance * REWARD_RISK

    risk_amount = cash * RISK_PER_TRADE

    risk_per_unit = (
        stop_distance +
        entry_price * fee +
        stop_price * fee +
        entry_price * slippage +
        stop_price * slippage
    )

    if risk_per_unit <= 0:
        return None

    quantity = risk_amount / risk_per_unit

    # Только спот: не тратим больше доступного баланса.
    max_quantity = cash / (entry_price * (1 + fee))
    quantity = min(quantity, max_quantity)

    order_value = quantity * entry_price

    if order_value < MIN_ORDER_VALUE:
        return None

    entry_fee = order_value * fee
    total_cost = order_value + entry_fee

    if total_cost > cash + 1e-9:
        return None

    return {
        "entry_index": index,
        "entry_time": candle["timestamp"],
        "entry_open": open_price,
        "entry": entry_price,
        "quantity": quantity,
        "stop": stop_price,
        "target": target_price,
        "entry_fee": entry_fee,
        "entry_total_cost": total_cost,
        "planned_risk": quantity * risk_per_unit,
    }


def close_position(position, raw_exit_price, reason,
                   index, candle, fee, slippage, cash):
    """Закрываем позицию. Возвращаем новый баланс и запись о сделке."""

    actual_exit = raw_exit_price * (1 - slippage)

    proceeds = position["quantity"] * actual_exit
    exit_fee = proceeds * fee

    new_cash = cash + proceeds - exit_fee

    net_result = (
        proceeds - exit_fee - position["entry_total_cost"]
    )

    slippage_cost = position["quantity"] * (
        (position["entry"] - position["entry_open"]) +
        (raw_exit_price - actual_exit)
    )

    planned_risk = position["planned_risk"]

    trade = {
        "entry_index": position["entry_index"],
        "exit_index": index,
        "entry_time": position["entry_time"],
        "exit_time": candle["timestamp"],
        "entry_price": position["entry"],
        "exit_price": actual_exit,
        "quantity": position["quantity"],
        "net_result": net_result,
        "r_multiple": (
            net_result / planned_risk if planned_risk > 0 else 0.0
        ),
        "fees": position["entry_fee"] + exit_fee,
        "slippage_cost": slippage_cost,
        "candles_held": index - position["entry_index"] + 1,
        "reason": reason,
    }

    return new_cash, trade


def run_backtest(df, adx_threshold, fee, slippage,
                 start_index=MIN_START_INDEX, signal_fn=None):
    """
    Одна непрерывная симуляция. Баланс не сбрасывается.

    Порядок внутри каждой свечи i:
      1. Если есть открытая позиция — проверяем выход по свече i.
      2. Если позиции нет И выхода на этой свече не было —
         смотрим сигнал по ЗАКРЫТОЙ свече i-1 и входим по open свечи i.
      3. Сразу проверяем High/Low свечи входа (стоп важнее цели).
      4. Записываем equity на закрытии свечи.
    """

    if signal_fn is None:
        signal_fn = calculate_signal

    rows = df.to_dict("records")

    cash = INITIAL_BALANCE
    position = None
    trades = []

    equity_time = []
    equity_close = []
    equity_low = []

    filtered_signals = 0

    for i in range(start_index, len(rows)):
        candle = rows[i]
        previous = rows[i - 1]
        exited_now = False

        # 1. Позиция, открытая на прошлых свечах.
        if position is not None:
            exit_price, reason = find_exit(
                position, candle, check_gap=True
            )

            if exit_price is not None:
                cash, trade = close_position(
                    position, exit_price, reason,
                    i, candle, fee, slippage, cash,
                )
                trades.append(trade)
                position = None
                exited_now = True

        # 2. Новый вход: только если свободны и не выходили на этой свече.
        if position is None and not exited_now:
            if signal_fn(previous, adx_threshold):
                signal_index = i - 1
                new_position = open_position(
                    previous, candle, i, cash, fee, slippage
                )

                if new_position is not None:
                    assert new_position["entry_index"] > signal_index

                    position = new_position
                    cash -= position["entry_total_cost"]

                    # 3. Свеча входа: проверяем её High и Low.
                    exit_price, reason = find_exit(
                        position, candle, check_gap=False
                    )

                    if exit_price is not None:
                        cash, trade = close_position(
                            position, exit_price, reason,
                            i, candle, fee, slippage, cash,
                        )
                        trades.append(trade)
                        position = None

            elif blocked_only_by_adx(previous, adx_threshold):
                filtered_signals += 1

        # 4. Equity на закрытии свечи (с учётом открытой позиции).
        if position is not None:
            value_close = cash + position["quantity"] * float(candle["close"])
            value_low = cash + position["quantity"] * float(candle["low"])
        else:
            value_close = cash
            value_low = cash

        equity_time.append(candle["timestamp"])
        equity_close.append(value_close)
        equity_low.append(value_low)

    # Позиция осталась открытой: закрываем по последнему Close.
    # (Стоп и цель последней свечи уже проверены в основном цикле.)
    if position is not None:
        last_index = len(rows) - 1
        last_candle = rows[last_index]

        cash, trade = close_position(
            position, float(last_candle["close"]), "END",
            last_index, last_candle, fee, slippage, cash,
        )
        trades.append(trade)
        position = None

        equity_close[-1] = cash
        equity_low[-1] = min(equity_low[-1], cash)

    metrics = calculate_metrics(
        trades, cash, equity_close, equity_low, filtered_signals
    )

    equity_frame = pd.DataFrame({
        "timestamp": equity_time,
        "equity": equity_close,
        "equity_low": equity_low,
    })

    return {
        "metrics": metrics,
        "trades": trades,
        "equity": equity_frame,
        "final_cash": cash,
    }


# ============================================================
# СТАТИСТИКА
# ============================================================

def calculate_drawdown(equity_close, equity_low):
    """
    Максимальная просадка по equity на каждой свече.

    DD по закрытиям: от максимума equity (включая стартовые 50 USDT).
    DD внутри свечи: оценка по Low свечи (самый осторожный вариант).
    """

    if len(equity_close) == 0:
        return 0.0, 0.0

    closes = np.array(equity_close, dtype=float)
    lows = np.array(equity_low, dtype=float)

    peaks_all = np.maximum.accumulate(
        np.concatenate(([INITIAL_BALANCE], closes))
    )

    peak_now = peaks_all[1:]
    peak_before = peaks_all[:-1]

    dd_close = (peak_now - closes) / peak_now * 100
    dd_low = (peak_before - lows) / peak_before * 100

    max_dd_close = float(max(dd_close.max(), 0.0))
    max_dd_low = float(max(dd_low.max(), max_dd_close))

    return max_dd_close, max_dd_low


def max_losing_streak(results):
    longest = 0
    current = 0

    for value in results:
        if value < 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0

    return longest


def calculate_metrics(trades, final_cash, equity_close,
                      equity_low, filtered_signals):

    results = [trade["net_result"] for trade in trades]

    wins = [value for value in results if value > 0]
    losses = [value for value in results if value < 0]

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

    average_win = float(np.mean(wins)) if wins else 0.0
    average_loss = float(np.mean(losses)) if losses else 0.0

    expectancy = (
        float(np.mean(results)) if results else 0.0
    )

    expectancy_r = (
        float(np.mean([trade["r_multiple"] for trade in trades]))
        if trades else 0.0
    )

    average_days = (
        float(np.mean([trade["candles_held"] for trade in trades]))
        if trades else 0.0
    )

    total_fees = sum(trade["fees"] for trade in trades)
    total_slippage = sum(trade["slippage_cost"] for trade in trades)

    net_profit = final_cash - INITIAL_BALANCE

    dd_close, dd_low = calculate_drawdown(
        equity_close, equity_low
    )

    return {
        "balance": final_cash,
        "net_profit": net_profit,
        "return_percent": net_profit / INITIAL_BALANCE * 100,
        "gross_before_costs": net_profit + total_fees + total_slippage,
        "fees": total_fees,
        "slippage_cost": total_slippage,
        "trades": total_trades,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "average_win": average_win,
        "average_loss": average_loss,
        "expectancy": expectancy,
        "expectancy_r": expectancy_r,
        "average_days": average_days,
        "max_losing_streak": max_losing_streak(results),
        "max_drawdown": dd_close,
        "max_drawdown_intrabar": dd_low,
        "filtered": filtered_signals,
    }


def segment_returns(equity_values, segments=3):
    """Доходность частей ОДНОЙ непрерывной кривой (без сброса баланса)."""

    values = list(equity_values)
    n = len(values)

    if n < segments:
        return []

    bounds = [round(n * k / segments) for k in range(segments + 1)]

    previous_value = INITIAL_BALANCE
    output = []

    for k in range(segments):
        end_value = values[bounds[k + 1] - 1]
        output.append((end_value / previous_value - 1) * 100)
        previous_value = end_value

    return output


# ============================================================
# АВТОПРОВЕРКИ
# ============================================================

def check(name, condition, details=""):
    status = "OK  " if condition else "FAIL"
    suffix = f" — {details}" if (details and not condition) else ""
    print(f"  [{status}] {name}{suffix}")
    return bool(condition)


def make_test_frame(rows):
    """rows: (open, high, low, close, ATR)."""

    frame = pd.DataFrame(
        rows,
        columns=["open", "high", "low", "close", "ATR"],
    )

    frame["timestamp"] = pd.date_range(
        "2024-01-01", periods=len(frame), freq="D", tz="UTC"
    )

    return frame


def test_engine_rules():
    """Маленькие искусственные сценарии: проверяем правила исполнения."""

    print("\nПроверка правил исполнения (искусственные свечи):")

    always = lambda row, threshold: True
    ok = True

    # A. На свече входа достигнуты и стоп, и цель -> STOP.
    frame = make_test_frame([
        (100, 100, 100, 100, 1.0),
        (100, 104, 98, 100, 1.0),
    ])
    result = run_backtest(frame, None, 0.0, 0.0,
                          start_index=1, signal_fn=always)
    trade = result["trades"][0]
    ok &= check(
        "A. Свеча входа: стоп и цель вместе -> выход по STOP",
        trade["reason"] == "STOP"
        and abs(trade["exit_price"] - 98.5) < 1e-9
        and trade["exit_index"] == 1,
        str(trade["reason"]),
    )

    # B. Гэп вниз за стоп -> выход по цене открытия, не по стопу.
    #    + C. Новый вход не на свече выхода.
    frame = make_test_frame([
        (100, 100, 100, 100, 1.0),
        (100, 100.5, 99.5, 100, 1.0),
        (97, 98, 96, 97, 1.0),
        (97, 98, 96, 97, 1.0),
    ])
    result = run_backtest(frame, None, 0.0, 0.0,
                          start_index=1, signal_fn=always)
    first = result["trades"][0]
    ok &= check(
        "B. Гэп вниз: выход по открытию (97), а не по стопу (98.5)",
        first["reason"] == "STOP_GAP"
        and abs(first["exit_price"] - 97.0) < 1e-9,
        f"{first['reason']} @ {first['exit_price']}",
    )
    second = result["trades"][1]
    ok &= check(
        "C. Новый вход не на свече закрытия прошлой сделки",
        second["entry_index"] == 3 and first["exit_index"] == 2,
        f"вход #2 на свече {second['entry_index']}",
    )

    # D. Цель достигнута на последней свече -> TARGET, а не END.
    frame = make_test_frame([
        (100, 100, 100, 100, 1.0),
        (100, 100.5, 99.5, 100, 1.0),
        (100, 103.5, 99.9, 103, 1.0),
    ])
    result = run_backtest(frame, None, 0.0, 0.0,
                          start_index=1, signal_fn=always)
    trade = result["trades"][0]
    ok &= check(
        "D. Последняя свеча проверяется на цель (TARGET, не END)",
        trade["reason"] == "TARGET"
        and abs(trade["exit_price"] - 103.0) < 1e-9,
        str(trade["reason"]),
    )

    # E. Вход на последней свече без выхода -> END по Close.
    frame = make_test_frame([
        (100, 100, 100, 100, 1.0),
        (100, 100.5, 99.5, 100.2, 1.0),
    ])
    result = run_backtest(frame, None, 0.0, 0.0,
                          start_index=1, signal_fn=always)
    trade = result["trades"][0]
    ok &= check(
        "E. Остаток позиции закрывается по последнему Close (END)",
        trade["reason"] == "END"
        and abs(trade["exit_price"] - 100.2) < 1e-9,
        str(trade["reason"]),
    )

    # F. Комиссия и проскальзывание реально уменьшают результат.
    frame = make_test_frame([
        (100, 100, 100, 100, 1.0),
        (100, 100.5, 99.5, 100, 1.0),
        (100, 103.5, 99.9, 103, 1.0),
    ])
    free = run_backtest(frame, None, 0.0, 0.0,
                        start_index=1, signal_fn=always)
    costly = run_backtest(frame, None, 0.002, 0.002,
                          start_index=1, signal_fn=always)
    ok &= check(
        "F. Расходы уменьшают прибыль сделки",
        costly["trades"][0]["net_result"]
        < free["trades"][0]["net_result"],
    )

    return ok


def reference_adx(high, low, close, period=ADX_PERIOD):
    """
    Независимая проверочная реализация ADX: чистый Python,
    «средняя» форма Уайлдера (SMA-затравка, затем (prev*13+x)/14).
    Основной код использует «суммарную» форму. Цифры должны совпасть.
    """

    n = len(high)
    tr = [0.0] * n
    pdm = [0.0] * n
    mdm = [0.0] * n

    for i in range(1, n):
        up = high[i] - high[i - 1]
        down = low[i - 1] - low[i]
        pdm[i] = up if (up > down and up > 0) else 0.0
        mdm[i] = down if (down > up and down > 0) else 0.0
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )

    nan = float("nan")
    plus_di = [nan] * n
    minus_di = [nan] * n
    dx = [nan] * n
    adx = [nan] * n

    avg_tr = sum(tr[1:period + 1]) / period
    avg_p = sum(pdm[1:period + 1]) / period
    avg_m = sum(mdm[1:period + 1]) / period

    for i in range(period, n):
        if i > period:
            avg_tr = (avg_tr * (period - 1) + tr[i]) / period
            avg_p = (avg_p * (period - 1) + pdm[i]) / period
            avg_m = (avg_m * (period - 1) + mdm[i]) / period

        p = 100 * avg_p / avg_tr if avg_tr else 0.0
        m = 100 * avg_m / avg_tr if avg_tr else 0.0
        plus_di[i] = p
        minus_di[i] = m
        dx[i] = 100 * abs(p - m) / (p + m) if (p + m) else 0.0

    adx[2 * period - 1] = sum(dx[period:2 * period]) / period

    for i in range(2 * period, n):
        adx[i] = (adx[i - 1] * (period - 1) + dx[i]) / period

    return plus_di, minus_di, dx, adx


def arrays_match(a, b):
    return np.allclose(
        np.asarray(a, dtype=float),
        np.asarray(b, dtype=float),
        rtol=1e-9, atol=1e-9, equal_nan=True,
    )


def test_adx(df):
    print("\nПроверка ADX (Уайлдер):")

    ok = True

    reference = reference_adx(
        df["high"].tolist(),
        df["low"].tolist(),
        df["close"].tolist(),
    )

    names = ["PLUS_DI", "MINUS_DI", "DX", "ADX"]

    for name, ref_values in zip(names, reference):
        ok &= check(
            f"{name} совпадает с независимой реализацией",
            arrays_match(df[name].to_numpy(), ref_values),
        )

    first_valid = int(df["ADX"].first_valid_index())
    ok &= check(
        "Первый ADX на свече №27 (2*14-1), раньше — пусто",
        first_valid == 2 * ADX_PERIOD - 1,
        f"первый индекс {first_valid}",
    )

    inside = (
        df["ADX"].dropna().between(0, 100).all()
        and df["PLUS_DI"].dropna().between(0, 100).all()
        and df["MINUS_DI"].dropna().between(0, 100).all()
        and df["DX"].dropna().between(0, 100).all()
    )
    ok &= check("Все значения DI, DX, ADX в диапазоне 0–100", inside)

    # Контрольный пример: идеальный рост -> -DI = 0, DX = 100, ADX = 100.
    steps = pd.Series(np.arange(80, dtype=float))
    low = 100 + steps
    high = low + 1
    close = low + 0.5
    trend = calculate_adx(high, low, close)
    ok &= check(
        "Идеальный рост: -DI = 0 и ADX = 100",
        abs(trend["MINUS_DI"].iloc[-1]) < 1e-9
        and abs(trend["ADX"].iloc[-1] - 100) < 1e-9,
    )

    return ok


def test_no_lookahead(df):
    print("\nПроверка отсутствия заглядывания в будущее (Look-Ahead):")

    ok = True

    raw_columns = ["timestamp", "open", "high", "low", "close"]
    raw = df[raw_columns]
    n = len(df)

    cuts = sorted({int(n * 0.5), int(n * 0.75), n - 1})
    cuts = [cut for cut in cuts if cut >= 120]

    indicator_columns = [
        "EMA20", "EMA50", "RSI", "MACD", "MACD_SIGNAL",
        "ATR", "PLUS_DI", "MINUS_DI", "DX", "ADX",
    ]

    # 1. Индикаторы на обрезанных данных = индикаторы на полных данных.
    causal = True
    for cut in cuts:
        part = add_indicators(raw.iloc[:cut].reset_index(drop=True))

        for column in indicator_columns:
            if not arrays_match(
                part[column].to_numpy(),
                df[column].iloc[:cut].to_numpy(),
            ):
                causal = False

    ok &= check(
        "Индикаторы не зависят от будущих свечей "
        "(обрезка данных не меняет прошлые значения)",
        causal,
    )

    # 2. Сделки не меняются, если отрезать будущее.
    fee = SCENARIOS["NORMAL"]["fee"]
    slippage = SCENARIOS["NORMAL"]["slippage"]

    consistent = True
    compared = 0

    for threshold in [None, 25]:
        full = run_backtest(df, threshold, fee, slippage)

        full_closed = {
            (
                t["entry_index"], t["exit_index"],
                round(t["entry_price"], 6),
                round(t["exit_price"], 6),
                round(t["net_result"], 6),
            )
            for t in full["trades"]
        }

        full_entries = {
            t["entry_index"]: t for t in full["trades"]
        }

        for cut in cuts:
            part_df = add_indicators(raw.iloc[:cut].reset_index(drop=True))
            part = run_backtest(part_df, threshold, fee, slippage)

            for t in part["trades"]:
                compared += 1

                if t["reason"] == "END":
                    other = full_entries.get(t["entry_index"])
                    same = (
                        other is not None
                        and abs(other["entry_price"] - t["entry_price"]) < 1e-6
                        and abs(other["quantity"] - t["quantity"]) < 1e-9
                    )
                else:
                    same = (
                        t["entry_index"], t["exit_index"],
                        round(t["entry_price"], 6),
                        round(t["exit_price"], 6),
                        round(t["net_result"], 6),
                    ) in full_closed

                if not same:
                    consistent = False

    ok &= check(
        f"Решения о сделках не меняются при отрезании будущего "
        f"(сверено сделок: {compared})",
        consistent,
    )

    # 3. Решение о входе не зависит от High/Low/Close самой свечи входа.
    #    Портим эти значения у свечи входа (open не трогаем):
    #    вход на этой свече должен остаться прежним.
    unchanged = True
    checked = 0

    for threshold in [None, 25]:
        base = run_backtest(df, threshold, fee, slippage)
        trades = base["trades"]

        if not trades:
            continue

        step = max(1, len(trades) // 8)

        for trade in trades[::step][:8]:
            e = trade["entry_index"]

            for factor in (0.85, 1.15):
                mod = raw.copy()
                new_close = float(mod.at[e, "close"]) * factor
                mod.at[e, "close"] = new_close
                mod.at[e, "low"] = min(float(mod.at[e, "low"]), new_close)
                mod.at[e, "high"] = max(float(mod.at[e, "high"]), new_close)

                changed = run_backtest(
                    add_indicators(mod), threshold, fee, slippage
                )

                old_entries = {
                    (t["entry_index"], round(t["entry_price"], 6),
                     round(t["quantity"], 9))
                    for t in base["trades"] if t["entry_index"] <= e
                }
                new_entries = {
                    (t["entry_index"], round(t["entry_price"], 6),
                     round(t["quantity"], 9))
                    for t in changed["trades"] if t["entry_index"] <= e
                }

                checked += 1

                if old_entries != new_entries:
                    unchanged = False

    ok &= check(
        f"Вход не зависит от High/Low/Close свечи входа "
        f"(проверок: {checked})",
        unchanged,
    )

    return ok


def verify_run(result, label):
    """Бухгалтерские проверки каждого прогона."""

    trades = result["trades"]
    equity = result["equity"]

    expected = INITIAL_BALANCE + sum(t["net_result"] for t in trades)

    problems = []

    if abs(expected - result["final_cash"]) > 1e-6:
        problems.append("баланс не равен 50 + сумма сделок")

    if len(equity) and abs(equity["equity"].iloc[-1] - result["final_cash"]) > 1e-6:
        problems.append("последний equity не равен итоговому балансу")

    if len(equity) and equity["equity"].min() < -1e-9:
        problems.append("отрицательный equity")

    for t in trades:
        if t["exit_index"] < t["entry_index"]:
            problems.append("выход раньше входа")
            break

    if problems:
        raise AssertionError(f"{label}: " + "; ".join(problems))


def run_self_tests(df):
    print("\n" + "=" * 75)
    print("АВТОПРОВЕРКИ")
    print("=" * 75)

    ok = True
    ok &= test_engine_rules()
    ok &= test_adx(df)
    ok &= test_no_lookahead(df)

    print("\nИтог автопроверок:", "ВСЕ ПРОЙДЕНЫ" if ok else "ЕСТЬ ОШИБКИ")

    return ok


# ============================================================
# ВЫВОД
# ============================================================

def format_pf(value):
    if value == float("inf"):
        return "∞"

    return f"{value:.2f}"


def select_test_window(df):
    last_timestamp = df.iloc[-1]["timestamp"]
    window_start = last_timestamp - pd.DateOffset(years=TEST_YEARS)

    later = df.index[df["timestamp"] > window_start]
    first = int(later[0]) if len(later) else MIN_START_INDEX

    start_index = max(first, MIN_START_INDEX)

    days = (
        last_timestamp - df.iloc[start_index]["timestamp"]
    ).days + 1

    full_length = df.iloc[0]["timestamp"] <= window_start

    return start_index, days, full_length


def print_scenario(scenario_name, costs, entries):
    print("\n" + "=" * 75)
    print(
        f"СЦЕНАРИЙ {scenario_name}: комиссия {costs['fee'] * 100:.2f}%, "
        f"проскальзывание {costs['slippage'] * 100:.2f}%"
    )
    print("=" * 75)

    print("\nИтог (непрерывный тест, баланс не сбрасывался):")
    print(
        f"{'Стратегия':9}| {'Баланс':>8} | {'Чист.приб.':>10} | "
        f"{'Доходн.':>8} | {'DD экв.':>7} | {'DD св.':>6} | "
        f"{'Сделок':>6} | {'Отсеяно':>7}"
    )
    print("-" * 75)

    for name, metrics, _ in entries:
        print(
            f"{name:9}| "
            f"{metrics['balance']:8.2f} | "
            f"{metrics['net_profit']:+10.2f} | "
            f"{metrics['return_percent']:+7.1f}% | "
            f"{metrics['max_drawdown']:6.1f}% | "
            f"{metrics['max_drawdown_intrabar']:5.1f}% | "
            f"{metrics['trades']:6d} | "
            f"{metrics['filtered']:7d}"
        )

    print("\nКачество сделок:")
    print(
        f"{'Стратегия':9}| {'Win%':>5} | {'PF':>5} | "
        f"{'Ср.приб.':>8} | {'Ср.убыт.':>8} | {'Expect.':>8} | "
        f"{'Exp.R':>6} | {'Дней':>5} | {'Серия-':>6}"
    )
    print("-" * 75)

    for name, metrics, _ in entries:
        print(
            f"{name:9}| "
            f"{metrics['win_rate']:5.1f} | "
            f"{format_pf(metrics['profit_factor']):>5} | "
            f"{metrics['average_win']:+8.3f} | "
            f"{metrics['average_loss']:+8.3f} | "
            f"{metrics['expectancy']:+8.3f} | "
            f"{metrics['expectancy_r']:+6.2f} | "
            f"{metrics['average_days']:5.1f} | "
            f"{metrics['max_losing_streak']:6d}"
        )

    print("\nРасходы и доходность по частям (одна кривая equity):")
    print(
        f"{'Стратегия':9}| {'Комисс.':>8} | {'Проскальз.':>10} | "
        f"{'До расходов':>11} | {'Часть 1':>8} | {'Часть 2':>8} | "
        f"{'Часть 3':>8}"
    )
    print("-" * 75)

    for name, metrics, equity in entries:
        parts = segment_returns(equity["equity"])
        part_text = " | ".join(f"{value:+7.1f}%" for value in parts)

        print(
            f"{name:9}| "
            f"{metrics['fees']:8.2f} | "
            f"{metrics['slippage_cost']:10.2f} | "
            f"{metrics['gross_before_costs']:+11.2f} | "
            f"{part_text}"
        )


def save_outputs(results_rows, trade_rows, equity_columns):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    pd.DataFrame(results_rows).to_csv(
        os.path.join(OUTPUT_DIR, "backtest_14_2_results.csv"),
        index=False,
    )

    pd.DataFrame(trade_rows).to_csv(
        os.path.join(OUTPUT_DIR, "backtest_14_2_trades.csv"),
        index=False,
    )

    equity_frame = pd.DataFrame(equity_columns)
    equity_frame.index.name = "timestamp"
    equity_frame.to_csv(
        os.path.join(OUTPUT_DIR, "backtest_14_2_equity.csv")
    )


def main():
    print("=" * 75)
    print(f"CRYPTO BOT — BACKTEST {VERSION}")
    print("НЕПРЕРЫВНЫЙ ТЕСТ + СРАВНЕНИЕ ADX")
    print("=" * 75)

    df = get_dataframe()
    df = add_indicators(df)

    first_date = df.iloc[0]["timestamp"].strftime("%Y-%m-%d")
    last_date = df.iloc[-1]["timestamp"].strftime("%Y-%m-%d")

    print(f"\nЗагружено закрытых свечей: {len(df)}")
    print(f"Период данных: {first_date} — {last_date}")
    print(f"Последний ADX: {df.iloc[-1]['ADX']:.2f}")

    if RUN_SELF_TESTS:
        if not run_self_tests(df):
            raise SystemExit(
                "Автопроверки не пройдены. Тест остановлен: "
                "результатам доверять нельзя."
            )

    start_index, days, full_length = select_test_window(df)

    test_start = df.iloc[start_index]["timestamp"].strftime("%Y-%m-%d")

    print("\n" + "=" * 75)
    print(
        f"НЕПРЕРЫВНЫЙ ТЕСТ: {test_start} — {last_date} "
        f"({days} дн., стартовый капитал {INITIAL_BALANCE:.0f} USDT)"
    )

    if not full_length or days < 365 * TEST_YEARS - 10:
        print(
            f"ВНИМАНИЕ: данных меньше, чем нужно для {TEST_YEARS} лет "
            f"теста. Сейчас тест идёт {days} дн. Увеличьте глубину "
            f"загрузки истории в data.py."
        )

    print("=" * 75)

    strategies = [("BASE", None)] + [
        (f"ADX_{value}", value) for value in ADX_THRESHOLDS
    ]

    results_rows = []
    trade_rows = []
    equity_columns = {}

    for scenario_name, costs in SCENARIOS.items():
        entries = []

        for strategy_name, threshold in strategies:
            result = run_backtest(
                df,
                threshold,
                costs["fee"],
                costs["slippage"],
                start_index=start_index,
            )

            verify_run(result, f"{scenario_name}/{strategy_name}")

            metrics = result["metrics"]
            entries.append((strategy_name, metrics, result["equity"]))

            results_rows.append({
                "scenario": scenario_name,
                "strategy": strategy_name,
                **metrics,
            })

            for trade in result["trades"]:
                trade_rows.append({
                    "scenario": scenario_name,
                    "strategy": strategy_name,
                    **trade,
                })

            equity = result["equity"].set_index("timestamp")
            equity_columns[f"{scenario_name}|{strategy_name}"] = (
                equity["equity"]
            )

        print_scenario(scenario_name, costs, entries)

    save_outputs(results_rows, trade_rows, equity_columns)

    print("\n" + "=" * 75)
    print("Файлы сохранены в папке:", OUTPUT_DIR)
    print("  backtest_14_2_results.csv — сводка")
    print("  backtest_14_2_trades.csv  — все сделки")
    print("  backtest_14_2_equity.csv  — equity на каждой свече")
    print("\nDD экв. — максимальная просадка по equity на закрытиях свечей.")
    print("DD св.  — осторожная оценка с учётом Low свечи.")
    print("Мало сделок = низкая статистическая надёжность выводов.")
    print(f"\nBACKTEST {VERSION} ЗАВЕРШЁН")
    print("Историческая симуляция. Реальные сделки не выполнялись.")
    print("Источник данных: OKX.")
    print("=" * 75)


if __name__ == "__main__":
    main()
