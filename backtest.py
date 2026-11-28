import os

import numpy as np
import pandas as pd

from data import get_all_market_data

# ============================================================
# BACKTEST 14.3.1 — ПРОСАДКА High→Low, ADX, ПРОВЕРКА OHLC
# Стратегия, индикаторы и торговые параметры — как в 14.3.
# Изменено: дополнительная оценка внутрисвечной просадки
# (максимум equity по High, затем падение к Low), граница ADX
# на 28 свечах, проверка корректности OHLC перед индикаторами.
# ============================================================

VERSION = "14.3.1"

# ---------- Параметры стратегии (НЕ менялись) ----------
INITIAL_BALANCE = 50.0
RISK_PER_TRADE = 0.015
MIN_ORDER_VALUE = 5.0

ATR_MULTIPLIER = 1.5
REWARD_RISK = 2.0

ADX_THRESHOLDS = [15, 20, 25, 30, 35]

# Значения расходов те же, что в 14.2. Проскальзывание теперь
# задано отдельно для входа и для выхода.
SCENARIOS = {
    "NORMAL": {
        "fee": 0.001,
        "entry_slippage": 0.0005,
        "exit_slippage": 0.0005,
    },
    "ELEVATED": {
        "fee": 0.0015,
        "entry_slippage": 0.001,
        "exit_slippage": 0.001,
    },
    "STRESS": {
        "fee": 0.002,
        "entry_slippage": 0.002,
        "exit_slippage": 0.002,
    },
}

# ---------- Настройки теста ----------
TEST_YEARS = 3
MIN_START_INDEX = 60
ADX_PERIOD = 14
RUN_SELF_TESTS = True
OUTPUT_DIR = "backtest_output"
TOLERANCE = 1e-7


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

    Первый ADX появляется на индексе 2*period - 1 (для 14 — это 27),
    то есть при ровно 28 свечах ADX уже есть (на последней свече).
    При 27 свечах ADX ещё нет, но DI и DX считаются с индекса 14.
    """

    h = high.to_numpy(dtype=float)
    l = low.to_numpy(dtype=float)
    c = close.to_numpy(dtype=float)
    n = len(h)

    plus_di = np.full(n, np.nan)
    minus_di = np.full(n, np.nan)
    dx = np.full(n, np.nan)
    adx = np.full(n, np.nan)

    if n < period + 1:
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

    # Нужно минимум 2*period свечей (индексы 0..2*period-1).
    if n >= 2 * period:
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


def validate_ohlc(df):
    """
    Проверка корректности свечей ДО расчёта индикаторов.

    Для каждой свечи:
      - Open, High, Low, Close — конечные числа и строго > 0;
      - High >= Open, Close и Low;
      - Low  <= Open, Close и High.

    При ошибке бросает ValueError: номер свечи, индекс, дата и причина.
    """

    required = ["open", "high", "low", "close"]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Отсутствуют столбцы OHLC: {missing}")

    has_time = "timestamp" in df.columns
    problems = []

    for pos in range(len(df)):
        row = df.iloc[pos]

        try:
            o = float(row["open"])
            h = float(row["high"])
            l = float(row["low"])
            c = float(row["close"])
        except (TypeError, ValueError):
            problems.append((pos, "цена не является числом"))
            continue

        reasons = []

        for name, value in (("Open", o), ("High", h),
                            ("Low", l), ("Close", c)):
            if not np.isfinite(value):
                reasons.append(f"{name} не число (NaN/inf)")
            elif value <= 0:
                reasons.append(
                    f"{name} = {value} — цена должна быть строго больше 0"
                )

        if not reasons:
            if h < o:
                reasons.append(f"High ({h}) меньше Open ({o})")
            if h < c:
                reasons.append(f"High ({h}) меньше Close ({c})")
            if h < l:
                reasons.append(f"High ({h}) меньше Low ({l})")
            if l > o:
                reasons.append(f"Low ({l}) больше Open ({o})")
            if l > c:
                reasons.append(f"Low ({l}) больше Close ({c})")

        for reason in reasons:
            problems.append((pos, reason))

    if not problems:
        return

    lines = []

    for pos, reason in problems[:10]:
        label = df.index[pos]
        when = ""

        if has_time:
            when = f", дата {df.iloc[pos]['timestamp']}"

        lines.append(f"  - Свеча №{pos} (индекс {label}{when}): {reason}")

    extra = ""

    if len(problems) > 10:
        extra = f"\n  ... и ещё проблем: {len(problems) - 10}"

    raise ValueError(
        f"Некорректные данные OHLC (проблем: {len(problems)}):\n"
        + "\n".join(lines) + extra
    )


def add_indicators(df):
    """Рассчитываем технические индикаторы."""

    validate_ohlc(df)

    df = df.copy()

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # --- EMA, RSI, MACD, ATR: без изменений ---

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

    # --- ADX (Уайлдер) ---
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

def liquidation_value(quantity, price, fee, exit_slippage):
    """
    Сколько USDT мы получили бы, продав позицию по `price`
    прямо сейчас: с проскальзыванием выхода и комиссией.
    """

    return quantity * price * (1 - exit_slippage) * (1 - fee)


def current_equity(cash, position, price, fee, exit_slippage):
    """
    Equity = свободные деньги + стоимость открытой позиции
    (с учётом расходов на гипотетическое закрытие).
    """

    if position is None:
        return cash

    return cash + liquidation_value(
        position["quantity"], price, fee, exit_slippage
    )


def find_exit(position, candle, check_gap):
    """
    Ищем выход внутри свечи. Порядок проверки (консервативный):

    1. Гэп вниз: свеча открылась НИЖЕ или на уровне стопа
       -> STOP_GAP, исполнение по цене открытия (хуже стопа).
    2. Гэп вверх: свеча открылась ВЫШЕ или на уровне цели
       -> TARGET_GAP, исполнение по цене открытия (лучше цели).
       Открытие — первая цена свечи, поэтому гэп вверх
       исполняется раньше любого падения внутри свечи.
    3. Low достиг стопа -> STOP по цене стопа.
    4. High достиг цели -> TARGET по цене цели.

    Если внутри одной свечи (без гэпа) достигнуты и стоп, и цель,
    первым считается стоп: порядок движения цены внутри свечи
    по OHLC неизвестен.
    """

    if check_gap:
        if candle["open"] <= position["stop"]:
            return float(candle["open"]), "STOP_GAP"

        if candle["open"] >= position["target"]:
            return float(candle["open"]), "TARGET_GAP"

    if candle["low"] <= position["stop"]:
        return position["stop"], "STOP"

    if candle["high"] >= position["target"]:
        return position["target"], "TARGET"

    return None, None


def open_position(previous, candle, index, cash, equity,
                  fee, entry_slippage, exit_slippage):
    """Открываем позицию по цене открытия свечи `index`."""

    open_price = float(candle["open"])
    entry_price = open_price * (1 + entry_slippage)
    atr = float(previous["ATR"])

    if atr <= 0 or entry_price <= 0:
        return None

    stop_distance = atr * ATR_MULTIPLIER
    stop_price = entry_price - stop_distance

    if stop_price <= 0:
        return None

    target_price = entry_price + stop_distance * REWARD_RISK

    # Риск = 1,5% от ТЕКУЩЕГО equity.
    risk_amount = equity * RISK_PER_TRADE

    # Точный убыток на 1 единицу, если сделка закроется по стопу:
    # заплатили entry_price + комиссия входа,
    # получили stop_price с проскальзыванием выхода минус комиссия.
    # Проскальзывание входа уже внутри entry_price (не считаем дважды).
    risk_per_unit = (
        entry_price * (1 + fee)
        - stop_price * (1 - exit_slippage) * (1 - fee)
    )

    if risk_per_unit <= 0:
        return None

    quantity = risk_amount / risk_per_unit

    # Только спот: стоимость покупки вместе с комиссией <= свободных денег.
    max_quantity = cash / (entry_price * (1 + fee)) * (1 - 1e-12)
    quantity = min(quantity, max_quantity)

    if quantity <= 0:
        return None

    order_value = quantity * entry_price

    if order_value < MIN_ORDER_VALUE:
        return None

    entry_fee = order_value * fee
    total_cost = order_value + entry_fee

    if total_cost > cash:
        return None

    return {
        "entry_index": index,
        "entry_time": candle["timestamp"],
        "entry_open": open_price,
        "entry": entry_price,
        "quantity": quantity,
        "order_value": order_value,
        "stop": stop_price,
        "target": target_price,
        "entry_fee": entry_fee,
        "entry_total_cost": total_cost,
        "cash_before_entry": cash,
        "planned_risk": quantity * risk_per_unit,
    }


def close_position(position, raw_exit_price, reason,
                   index, candle, fee, exit_slippage, cash):
    """Закрываем позицию. Возвращаем новый баланс и запись о сделке."""

    exit_fill = raw_exit_price * (1 - exit_slippage)

    proceeds = position["quantity"] * exit_fill
    exit_fee = proceeds * fee

    new_cash = cash + proceeds - exit_fee

    net_result = (
        proceeds - exit_fee - position["entry_total_cost"]
    )

    entry_slippage_cost = position["quantity"] * (
        position["entry"] - position["entry_open"]
    )
    exit_slippage_cost = position["quantity"] * (
        raw_exit_price - exit_fill
    )

    planned_risk = position["planned_risk"]

    trade = {
        "entry_index": position["entry_index"],
        "exit_index": index,
        "entry_time": position["entry_time"],
        "exit_time": candle["timestamp"],
        "entry_open": position["entry_open"],
        "entry_price": position["entry"],
        "raw_exit_price": raw_exit_price,
        "exit_price": exit_fill,
        "quantity": position["quantity"],
        "order_value": position["order_value"],
        "cash_before_entry": position["cash_before_entry"],
        "entry_total_cost": position["entry_total_cost"],
        "planned_risk": planned_risk,
        "net_result": net_result,
        "r_multiple": (
            net_result / planned_risk if planned_risk > 0 else 0.0
        ),
        "entry_fee": position["entry_fee"],
        "exit_fee": exit_fee,
        "fees": position["entry_fee"] + exit_fee,
        "entry_slippage_cost": entry_slippage_cost,
        "exit_slippage_cost": exit_slippage_cost,
        "slippage_cost": entry_slippage_cost + exit_slippage_cost,
        "candles_held": index - position["entry_index"] + 1,
        "reason": reason,
    }

    return new_cash, trade


def run_backtest(df, adx_threshold, fee, entry_slippage, exit_slippage,
                 start_index=MIN_START_INDEX, signal_fn=None,
                 initial_balance=INITIAL_BALANCE):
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

    cash = initial_balance
    min_cash = cash
    position = None
    trades = []

    equity_time = []
    equity_close = []
    equity_low = []
    equity_high = []

    filtered_signals = 0

    for i in range(start_index, len(rows)):
        candle = rows[i]
        previous = rows[i - 1]

        exited_now = False
        held = None              # позиция, державшаяся в этой свече
        cash_while_held = None   # свободные деньги, пока она была открыта
        exit_reason_now = None

        # 1. Позиция, открытая на прошлых свечах.
        if position is not None:
            held = position
            cash_while_held = cash

            exit_price, reason = find_exit(
                position, candle, check_gap=True
            )

            if exit_price is not None:
                cash, trade = close_position(
                    position, exit_price, reason,
                    i, candle, fee, exit_slippage, cash,
                )
                trades.append(trade)
                position = None
                exited_now = True
                exit_reason_now = reason

        # 2. Новый вход: только если свободны и не выходили на этой свече.
        if position is None and not exited_now:
            if signal_fn(previous, adx_threshold):
                signal_index = i - 1

                equity_now = current_equity(
                    cash, None, None, fee, exit_slippage
                )

                new_position = open_position(
                    previous, candle, i, cash, equity_now,
                    fee, entry_slippage, exit_slippage,
                )

                if new_position is not None:
                    assert new_position["entry_index"] > signal_index

                    position = new_position
                    cash -= position["entry_total_cost"]
                    min_cash = min(min_cash, cash)

                    held = position
                    cash_while_held = cash

                    # 3. Свеча входа: проверяем её High и Low.
                    exit_price, reason = find_exit(
                        position, candle, check_gap=False
                    )

                    if exit_price is not None:
                        cash, trade = close_position(
                            position, exit_price, reason,
                            i, candle, fee, exit_slippage, cash,
                        )
                        trades.append(trade)
                        position = None
                        exit_reason_now = reason

            elif blocked_only_by_adx(previous, adx_threshold):
                filtered_signals += 1

        # 4. Equity на закрытии свечи и границы внутри свечи (оценка).
        #    Порядок движения цены внутри свечи по OHLC неизвестен.
        if position is not None:
            value_close = current_equity(
                cash, position, float(candle["close"]),
                fee, exit_slippage,
            )
            value_low = current_equity(
                cash, position, float(candle["low"]),
                fee, exit_slippage,
            )
            value_high = current_equity(
                cash, position, float(candle["high"]),
                fee, exit_slippage,
            )
        else:
            value_close = cash
            value_low = cash
            value_high = cash

            if held is not None and exit_reason_now == "TARGET":
                # Закрытие по цели внутри свечи: до цели цена могла
                # успеть сходить к Low (берём худшее).
                value_low = min(
                    cash,
                    cash_while_held + liquidation_value(
                        held["quantity"], float(candle["low"]),
                        fee, exit_slippage,
                    ),
                )

            elif held is not None and exit_reason_now == "STOP":
                # Закрытие по стопу внутри свечи: до стопа цена могла
                # успеть подняться к High (но не выше цели — иначе
                # сработала бы цель).
                peak_price = min(float(candle["high"]), held["target"])

                value_high = max(
                    cash,
                    cash_while_held + liquidation_value(
                        held["quantity"], peak_price,
                        fee, exit_slippage,
                    ),
                )

        equity_time.append(candle["timestamp"])
        equity_close.append(value_close)
        equity_low.append(value_low)
        equity_high.append(value_high)

    # Позиция осталась открытой: закрываем по последнему Close.
    # (Стоп и цель последней свечи уже проверены в основном цикле.)
    if position is not None:
        last_index = len(rows) - 1
        last_candle = rows[last_index]

        cash, trade = close_position(
            position, float(last_candle["close"]), "END",
            last_index, last_candle, fee, exit_slippage, cash,
        )
        trades.append(trade)
        position = None

        equity_close[-1] = cash
        equity_low[-1] = min(equity_low[-1], cash)
        equity_high[-1] = max(equity_high[-1], cash)

    metrics = calculate_metrics(
        trades, cash, equity_close, equity_low, equity_high,
        filtered_signals, initial_balance,
    )

    equity_frame = pd.DataFrame({
        "timestamp": equity_time,
        "equity": equity_close,
        "equity_low": equity_low,
        "equity_high": equity_high,
    })

    return {
        "metrics": metrics,
        "trades": trades,
        "equity": equity_frame,
        "final_cash": cash,
        "min_cash": min_cash,
        "initial_balance": initial_balance,
        "costs": {
            "fee": fee,
            "entry_slippage": entry_slippage,
            "exit_slippage": exit_slippage,
        },
    }


# ============================================================
# СТАТИСТИКА
# ============================================================

def calculate_drawdown(equity_close, equity_low,
                       initial_balance=INITIAL_BALANCE,
                       equity_high=None):
    """
    Три РАЗНЫЕ величины (в процентах). Только первая — точная.

    1. DD по закрытым свечам (ТОЧНАЯ для данных на закрытиях):
       от максимума equity на закрытиях свечей (включая стартовый
       капитал) до equity на закрытии.

    2. DD~Low (ОЦЕНКА): от максимума по закрытиям ПРЕДЫДУЩИХ свечей
       до equity по Low текущей свечи.

    3. DD~H→L (ОЦЕНКА, осторожная): допускаем, что внутри свечи цена
       сначала дошла до High (новый возможный максимум equity), а
       затем упала к Low. Максимум берётся по всем High (прошлых свечей
       и текущей). OHLC не показывает, что было раньше — High или Low,
       поэтому это не точная просадка, а оценка «в худшем случае».

    equity_high: equity открытой позиции по High свечи (с расходами на
    гипотетическое закрытие). Если не передан, берутся закрытия.
    Возвращает: (dd_closed, dd_low_estimate, dd_high_low_estimate).
    """

    if len(equity_close) == 0:
        return 0.0, 0.0, 0.0

    closes = np.array(equity_close, dtype=float)
    lows = np.minimum(np.array(equity_low, dtype=float), closes)

    if equity_high is None:
        highs = closes.copy()
    else:
        highs = np.maximum(np.array(equity_high, dtype=float), closes)

    # 1 и 2: максимум по закрытиям.
    peaks_all = np.maximum.accumulate(
        np.concatenate(([initial_balance], closes))
    )

    peak_now = peaks_all[1:]
    peak_before = peaks_all[:-1]

    dd_close = (peak_now - closes) / peak_now * 100
    dd_low = (peak_before - lows) / peak_before * 100

    # 3: максимум по High (включая текущую свечу) -> падение к Low.
    peaks_high = np.maximum.accumulate(
        np.concatenate(([initial_balance], highs))
    )[1:]

    dd_high_low = (peaks_high - lows) / peaks_high * 100

    max_dd_close = float(max(dd_close.max(), 0.0))
    max_dd_low = float(max(dd_low.max(), max_dd_close))
    max_dd_high_low = float(max(dd_high_low.max(), max_dd_low))

    return max_dd_close, max_dd_low, max_dd_high_low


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


def calculate_metrics(trades, final_cash, equity_close, equity_low,
                      equity_high, filtered_signals,
                      initial_balance=INITIAL_BALANCE):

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

    r_values = [trade["r_multiple"] for trade in trades]

    expectancy_r = float(np.mean(r_values)) if r_values else 0.0
    worst_r = float(min(r_values)) if r_values else 0.0

    average_days = (
        float(np.mean([trade["candles_held"] for trade in trades]))
        if trades else 0.0
    )

    entry_fees = sum(trade["entry_fee"] for trade in trades)
    exit_fees = sum(trade["exit_fee"] for trade in trades)
    entry_slip = sum(trade["entry_slippage_cost"] for trade in trades)
    exit_slip = sum(trade["exit_slippage_cost"] for trade in trades)

    total_fees = entry_fees + exit_fees
    total_slippage = entry_slip + exit_slip

    net_profit = final_cash - initial_balance

    dd_close, dd_low, dd_high_low = calculate_drawdown(
        equity_close, equity_low, initial_balance, equity_high
    )

    return {
        "balance": final_cash,
        "net_profit": net_profit,
        "return_percent": net_profit / initial_balance * 100,
        "gross_before_costs": net_profit + total_fees + total_slippage,
        "fees": total_fees,
        "entry_fees": entry_fees,
        "exit_fees": exit_fees,
        "slippage_cost": total_slippage,
        "entry_slippage_cost": entry_slip,
        "exit_slippage_cost": exit_slip,
        "trades": total_trades,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "average_win": average_win,
        "average_loss": average_loss,
        "expectancy": expectancy,
        "expectancy_r": expectancy_r,
        "worst_r": worst_r,
        "average_days": average_days,
        "max_losing_streak": max_losing_streak(results),
        "gap_stops": sum(1 for t in trades if t["reason"] == "STOP_GAP"),
        "gap_targets": sum(1 for t in trades if t["reason"] == "TARGET_GAP"),
        "max_drawdown_closed": dd_close,
        "max_drawdown_intrabar_estimate": dd_low,
        "max_drawdown_intrabar_high_low_estimate": dd_high_low,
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
# БУХГАЛТЕРСКИЕ ПРОВЕРКИ
# ============================================================

def verify_run(result, label):
    """
    Проверяет каждый прогон. При любой ошибке — AssertionError.
    Все суммы пересчитываются заново из цен и количеств.
    """

    initial = result["initial_balance"]
    fee = result["costs"]["fee"]
    entry_slip = result["costs"]["entry_slippage"]
    exit_slip = result["costs"]["exit_slippage"]

    trades = result["trades"]
    metrics = result["metrics"]
    equity = result["equity"]

    problems = []

    # 1. Начальный баланс + чистые результаты = конечный баланс.
    expected_cash = initial + sum(t["net_result"] for t in trades)

    if abs(expected_cash - result["final_cash"]) > TOLERANCE:
        problems.append("баланс != начальный + сумма сделок")

    if len(equity) and abs(
        equity["equity"].iloc[-1] - result["final_cash"]
    ) > TOLERANCE:
        problems.append("последний equity != итоговому балансу")

    # 2. Комиссии и проскальзывание — пересчёт из цен.
    recomputed_fees = 0.0
    recomputed_slippage = 0.0

    for t in trades:
        q = t["quantity"]

        entry_value = q * t["entry_price"]
        exit_value = q * t["exit_price"]

        e_fee = entry_value * fee
        x_fee = exit_value * fee
        e_slip = q * (t["entry_price"] - t["entry_open"])
        x_slip = q * (t["raw_exit_price"] - t["exit_price"])

        recomputed_fees += e_fee + x_fee
        recomputed_slippage += e_slip + x_slip

        if abs(t["entry_fee"] - e_fee) > TOLERANCE:
            problems.append("комиссия входа не сходится")

        if abs(t["exit_fee"] - x_fee) > TOLERANCE:
            problems.append("комиссия выхода не сходится")

        if abs(t["entry_slippage_cost"] - e_slip) > TOLERANCE:
            problems.append("проскальзывание входа не сходится")

        if abs(t["exit_slippage_cost"] - x_slip) > TOLERANCE:
            problems.append("проскальзывание выхода не сходится")

        if abs(t["entry_price"] - t["entry_open"] * (1 + entry_slip)) > TOLERANCE:
            problems.append("цена входа != open * (1 + проскальз.)")

        if abs(t["exit_price"] - t["raw_exit_price"] * (1 - exit_slip)) > TOLERANCE:
            problems.append("цена выхода != цена * (1 - проскальз.)")

        # Итог сделки = валовый результат минус все расходы.
        identity = (
            q * (t["raw_exit_price"] - t["entry_open"])
            - e_fee - x_fee - e_slip - x_slip
        )

        if abs(t["net_result"] - identity) > TOLERANCE:
            problems.append("результат сделки != валовый - расходы")

        # Спот, без плеча, минимальный ордер.
        if t["order_value"] < MIN_ORDER_VALUE - 1e-9:
            problems.append("ордер меньше минимального")

        if t["entry_total_cost"] > t["cash_before_entry"] + 1e-9:
            problems.append("покупка больше свободного баланса (плечо)")

        # Риск не больше 1,5% от equity перед входом.
        if t["planned_risk"] > RISK_PER_TRADE * t["cash_before_entry"] + 1e-9:
            problems.append("planned_risk больше 1,5% equity")

        # Плановый риск = реальный убыток при исполнении стопа.
        if t["reason"] == "STOP":
            if abs(t["net_result"] + t["planned_risk"]) > TOLERANCE:
                problems.append("убыток по стопу != planned_risk")

        # Гэп вниз может быть только хуже планового риска.
        if t["reason"] == "STOP_GAP":
            if t["net_result"] > -t["planned_risk"] + TOLERANCE:
                problems.append("убыток при гэпе меньше planned_risk")

        if t["exit_index"] < t["entry_index"]:
            problems.append("выход раньше входа")

    if abs(metrics["fees"] - recomputed_fees) > TOLERANCE:
        problems.append("сумма комиссий != пересчёту")

    if abs(metrics["slippage_cost"] - recomputed_slippage) > TOLERANCE:
        problems.append("сумма проскальзывания != пересчёту")

    # 3. Максимум одна позиция; нет входа на свече выхода.
    for first, second in zip(trades, trades[1:]):
        if second["entry_index"] <= first["exit_index"]:
            problems.append(
                "позиции пересекаются или вход на свече выхода"
            )
            break

    # 4. Свободный баланс не уходил в минус.
    if result["min_cash"] < -1e-9:
        problems.append("свободный баланс был отрицательным")

    if len(equity) and (equity["equity"].min() < -1e-9):
        problems.append("отрицательный equity")

    if len(equity):
        low_values = equity["equity_low"].to_numpy()
        close_values = equity["equity"].to_numpy()
        high_values = equity["equity_high"].to_numpy()

        if (
            (low_values > close_values + 1e-9).any()
            or (close_values > high_values + 1e-9).any()
        ):
            problems.append("нарушен порядок equity: Low <= Close <= High")

    if problems:
        unique = sorted(set(problems))
        raise AssertionError(f"{label}: " + "; ".join(unique))


def accounting_ok(result):
    try:
        verify_run(result, "unit")
        return True
    except AssertionError:
        return False


# ============================================================
# АВТОТЕСТЫ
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


def always_signal(row, threshold):
    return True


def run_unit(rows, fee=0.0, entry_slippage=0.0, exit_slippage=0.0,
             initial_balance=INITIAL_BALANCE):
    frame = make_test_frame(rows)

    return run_backtest(
        frame, None, fee, entry_slippage, exit_slippage,
        start_index=1, signal_fn=always_signal,
        initial_balance=initial_balance,
    )


def near(a, b, tolerance=1e-6):
    return abs(a - b) <= tolerance


def test_engine_rules():
    """Искусственные свечи: проверяем правила исполнения и расчёты."""

    print("\nПравила исполнения (искусственные свечи):")

    ok = True

    prev = (100, 100, 100, 100, 1.0)
    entry = (100, 100.5, 99.5, 100, 1.0)

    # A. Свеча входа: достигнуты и стоп, и цель -> STOP.
    result = run_unit([prev, (100, 104, 98, 100, 1.0)])
    t = result["trades"][0]
    ok &= check(
        "A. Свеча входа: стоп и цель вместе -> STOP",
        t["reason"] == "STOP" and near(t["exit_price"], 98.5)
        and t["exit_index"] == 1,
        str(t["reason"]),
    )

    # I. То же на следующей свече (без гэпа) -> STOP.
    result = run_unit([prev, entry, (100, 104, 98, 100, 1.0)])
    t = result["trades"][0]
    ok &= check(
        "I. Обычная свеча: стоп и цель вместе -> STOP",
        t["reason"] == "STOP" and near(t["exit_price"], 98.5),
        str(t["reason"]),
    )

    # B. Гэп вниз ниже стопа: убыток больше планового риска.
    result = run_unit([
        prev, entry,
        (97, 98, 96, 97, 1.0),
        (97, 98, 96, 97, 1.0),
    ])
    first = result["trades"][0]
    ok &= check(
        "B. Гэп вниз: выход по открытию (97), не по стопу (98.5)",
        first["reason"] == "STOP_GAP" and near(first["exit_price"], 97.0),
        f"{first['reason']} @ {first['exit_price']}",
    )
    ok &= check(
        "B2. Убыток при гэпе больше planned_risk "
        f"({first['r_multiple']:.2f}R)",
        first["net_result"] < -first["planned_risk"] - 1e-9,
    )

    second = result["trades"][1]
    ok &= check(
        "C. Новый вход не на свече закрытия прошлой сделки",
        second["entry_index"] == 3 and first["exit_index"] == 2,
        f"вход #2 на свече {second['entry_index']}",
    )

    # G. Выгодный гэп выше цели: исполнение по открытию + проскальзывание.
    result = run_unit(
        [prev, entry, (105, 106, 104, 105.5, 1.0)],
        exit_slippage=0.001,
    )
    t = result["trades"][0]
    ok &= check(
        "G. Гэп выше цели: TARGET_GAP по открытию с проскальзыванием",
        t["reason"] == "TARGET_GAP"
        and near(t["raw_exit_price"], 105.0)
        and near(t["exit_price"], 105.0 * 0.999),
        f"{t['reason']} @ {t['raw_exit_price']}",
    )

    # H. Гэп выше цели и в той же свече падение ниже стопа: цель первая.
    result = run_unit([prev, entry, (105, 106, 90, 100, 1.0)])
    t = result["trades"][0]
    ok &= check(
        "H. Гэп выше цели, затем падение ниже стопа -> TARGET_GAP",
        t["reason"] == "TARGET_GAP" and near(t["raw_exit_price"], 105.0),
        str(t["reason"]),
    )

    # D. Цель на последней свече.
    result = run_unit([prev, entry, (100, 103.5, 99.9, 103, 1.0)])
    t = result["trades"][0]
    ok &= check(
        "D. Последняя свеча проверяется на цель (TARGET, не END)",
        t["reason"] == "TARGET" and near(t["exit_price"], 103.0),
        str(t["reason"]),
    )

    # E. Вход на последней свече -> END по Close.
    result = run_unit([prev, (100, 100.5, 99.5, 100.2, 1.0)])
    t = result["trades"][0]
    ok &= check(
        "E. Остаток позиции закрывается по последнему Close (END)",
        t["reason"] == "END" and near(t["exit_price"], 100.2),
        str(t["reason"]),
    )

    # J. Слишком маленький ордер (большой ATR -> маленькая позиция).
    result = run_unit([
        (100, 100, 100, 100, 20.0),
        (100, 101, 99, 100, 20.0),
    ])
    ok &= check(
        "J. Ордер меньше 5 USDT не открывается",
        len(result["trades"]) == 0,
        f"сделок: {len(result['trades'])}",
    )

    # K. Баланс 4 USDT: даже на весь баланс ордер < 5 USDT.
    result = run_unit(
        [prev, (100, 100.5, 99.5, 100, 1.0)],
        initial_balance=4.0,
    )
    ok &= check(
        "K. Недостаточно денег для минимального ордера -> нет сделки",
        len(result["trades"]) == 0,
    )

    # L. Позиция больше баланса не открывается (нет плеча).
    result = run_unit(
        [
            (100, 100, 100, 100, 0.01),
            (100, 100.2, 99.9, 100, 0.01),
        ],
        fee=0.001,
    )
    t = result["trades"][0]
    ok &= check(
        "L. Покупка ограничена балансом (спот, без плеча, баланс >= 0)",
        t["entry_total_cost"] <= 50.0 + 1e-9
        and result["min_cash"] >= -1e-9,
        f"стоимость {t['entry_total_cost']:.6f}",
    )

    # M. Комиссии: ручной расчёт.
    result = run_unit(
        [prev, entry, (100, 103.5, 99.9, 103, 1.0)],
        fee=0.001,
    )
    t = result["trades"][0]
    risk_per_unit = 100 * 1.001 - 98.5 * 0.999
    qty = 0.75 / risk_per_unit
    expected = qty * (103 * 0.999 - 100 * 1.001)
    ok &= check(
        "M. Комиссии: результат сделки совпадает с ручным расчётом",
        near(t["net_result"], expected, 1e-8)
        and near(t["fees"], qty * 100 * 0.001 + qty * 103 * 0.001, 1e-8),
        f"{t['net_result']:.8f} vs {expected:.8f}",
    )

    # O. Раздельное проскальзывание входа и выхода.
    result = run_unit(
        [prev, entry, (100, 104, 99.5, 103.5, 1.0)],
        fee=0.001, entry_slippage=0.001, exit_slippage=0.002,
    )
    t = result["trades"][0]
    q = t["quantity"]
    exit_fill = 103.1 * (1 - 0.002)
    ok &= check(
        "O. Проскальзывание входа и выхода считается отдельно",
        t["reason"] == "TARGET"
        and near(t["entry_slippage_cost"], q * 0.1, 1e-8)
        and near(t["exit_slippage_cost"], q * (103.1 - exit_fill), 1e-8),
        f"вход {t['entry_slippage_cost']:.6f}, "
        f"выход {t['exit_slippage_cost']:.6f}",
    )

    # N. Риск 1,5%: убыток по стопу = 0,75; второй вход — от нового equity.
    result = run_unit(
        [
            prev, entry,
            (100, 100.2, 98.0, 98.5, 1.0),
            (98.5, 99, 98, 98.6, 1.0),
        ],
        fee=0.002, entry_slippage=0.002, exit_slippage=0.002,
    )
    t1, t2 = result["trades"][0], result["trades"][1]
    ok &= check(
        "N1. Убыток по стопу равен 1,5% от 50 = 0,75 USDT "
        "(с комиссиями и проскальзыванием)",
        t1["reason"] == "STOP"
        and near(t1["planned_risk"], 0.75)
        and near(t1["net_result"], -0.75),
        f"{t1['net_result']:.6f}",
    )
    ok &= check(
        "N2. Второй вход: риск 1,5% от ТЕКУЩЕГО баланса (49,25)",
        near(t2["cash_before_entry"], 49.25)
        and near(t2["planned_risk"], 0.015 * 49.25),
        f"{t2['planned_risk']:.6f}",
    )
    ok &= check(
        "N3. Бухгалтерия сходится (комиссии, проскальзывание, баланс)",
        accounting_ok(result),
    )

    # Q. Просадка по equity учитывает нереализованный убыток.
    result = run_unit([
        prev,
        (100, 100.2, 99.0, 99.0, 1.0),
        (99, 99.5, 98.8, 98.9, 1.0),
        (98.9, 101, 98.7, 100.5, 1.0),
    ])
    dd = result["metrics"]["max_drawdown_closed"]
    ok &= check(
        "Q. Просадка включает нереализованный убыток "
        "(1,1% при прибыльной сделке)",
        near(dd, 1.1) and result["metrics"]["net_profit"] > 0,
        f"DD {dd:.4f}%",
    )

    # P. Максимальная просадка: ручной пример.
    dd_close, dd_low, dd_hl = calculate_drawdown(
        [55, 44, 60], [54, 40, 58], initial_balance=50
    )
    ok &= check(
        "P. Макс. просадка: 20% по закрытиям, ~27,27% оценка по Low",
        near(dd_close, 20.0) and near(dd_low, (55 - 40) / 55 * 100)
        and dd_hl >= dd_low - 1e-9,
        f"{dd_close:.4f} / {dd_low:.4f} / {dd_hl:.4f}",
    )

    # P2. Тот же пример с High: пик по High, затем падение к Low.
    dd_close, dd_low, dd_hl = calculate_drawdown(
        [55, 44, 60], [54, 40, 58], initial_balance=50,
        equity_high=[56, 50, 61],
    )
    ok &= check(
        "P2. Оценка H→L: пик по High 56, падение к Low 40 = ~28,57%",
        near(dd_close, 20.0)
        and near(dd_low, (55 - 40) / 55 * 100)
        and near(dd_hl, (56 - 40) / 56 * 100),
        f"{dd_close:.4f} / {dd_low:.4f} / {dd_hl:.4f}",
    )

    # R. Equity открытой позиции учитывает расходы на закрытие.
    result = run_unit(
        [
            prev,
            (100, 100.2, 99.0, 99.0, 1.0),
            (99, 99.5, 98.8, 98.9, 1.0),
        ],
        fee=0.001, exit_slippage=0.001,
    )
    q = result["trades"][0]["quantity"]
    expected = 50 - q * 100 * 1.001 + q * 99 * 0.999 * 0.999
    ok &= check(
        "R. Equity открытой позиции = кэш + стоимость закрытия "
        "(с комиссией и проскальзыванием)",
        near(result["equity"]["equity"].iloc[0], expected, 1e-8),
        f"{result['equity']['equity'].iloc[0]:.8f} vs {expected:.8f}",
    )

    # S. Оценка внутрисвечной просадки при закрытии по цели.
    result = run_unit([
        prev, entry, (100, 103.5, 99.0, 103, 1.0),
    ])
    row = result["equity"].iloc[1]
    ok &= check(
        "S. Свеча закрытия по цели: оценка Low учитывает заход к минимуму",
        near(row["equity_low"], 0.5 * 99.0, 1e-5)
        and row["equity"] > row["equity_low"],
        f"low {row['equity_low']:.4f}, close {row['equity']:.4f}",
    )

    # T1. High создаёт новый максимум equity, затем цена падает к Low.
    #     Открытая позиция (0,5 ед.), стоп 98,5, цель 103 не задеты.
    #     equity по High = 0,5*102 = 51, по Low = 0,5*99 = 49,5.
    result = run_unit([
        prev,
        (100, 100, 100, 100, 1.0),
        (100, 102, 99, 99.5, 1.0),
        (99.5, 100, 99.2, 99.8, 1.0),
    ])
    m = result["metrics"]
    row = result["equity"].iloc[1]
    ok &= check(
        "T1a. equity по High свечи = 51, по Low = 49,5",
        near(row["equity_high"], 51.0, 1e-5)
        and near(row["equity_low"], 49.5, 1e-5),
        f"high {row['equity_high']:.4f}, low {row['equity_low']:.4f}",
    )
    ok &= check(
        "T1b. DD по закрытиям 0,5%; DD~Low 1,0%; DD~H→L "
        f"(51 -> 49,5) = {(51 - 49.5) / 51 * 100:.4f}%",
        near(m["max_drawdown_closed"], 0.5, 1e-5)
        and near(m["max_drawdown_intrabar_estimate"], 1.0, 1e-5)
        and near(
            m["max_drawdown_intrabar_high_low_estimate"],
            (51 - 49.5) / 51 * 100, 1e-5,
        ),
        f"{m['max_drawdown_closed']:.4f} / "
        f"{m['max_drawdown_intrabar_estimate']:.4f} / "
        f"{m['max_drawdown_intrabar_high_low_estimate']:.4f}",
    )
    ok &= check(
        "T1c. Порядок оценок: закр. <= Low <= H→L; бухгалтерия сходится",
        m["max_drawdown_closed"]
        <= m["max_drawdown_intrabar_estimate"] + 1e-9
        <= m["max_drawdown_intrabar_high_low_estimate"] + 2e-9
        and accounting_ok(result),
    )

    # T2. Свеча закрытия по стопу: до стопа цена могла дойти до High.
    #     Пик 0,5*102 = 51, итог после стопа 49,25.
    result = run_unit([
        prev,
        (100, 100, 100, 100, 1.0),
        (100, 102, 98, 99, 1.0),
    ])
    m = result["metrics"]
    row = result["equity"].iloc[1]
    ok &= check(
        "T2. Закрытие по стопу: DD~H→L считается от пика по High "
        f"(51 -> 49,25) = {(51 - 49.25) / 51 * 100:.4f}%",
        result["trades"][0]["reason"] == "STOP"
        and near(row["equity_high"], 51.0, 1e-5)
        and near(m["max_drawdown_closed"], 1.5, 1e-5)
        and near(
            m["max_drawdown_intrabar_high_low_estimate"],
            (51 - 49.25) / 51 * 100, 1e-5,
        ),
        f"{m['max_drawdown_intrabar_high_low_estimate']:.4f}",
    )

    return ok


def test_ohlc_validation():
    print("\nПроверка корректности OHLC:")

    ok = True

    def frame(rows):
        data = pd.DataFrame(
            rows, columns=["open", "high", "low", "close"]
        )
        data["timestamp"] = pd.date_range(
            "2024-01-01", periods=len(data), freq="D", tz="UTC"
        )
        return data

    good = [
        (100, 105, 95, 102),
        (102, 106, 99, 101),
        (101, 101, 101, 101),
    ]

    try:
        validate_ohlc(frame(good))
        passed = True
    except ValueError:
        passed = False

    ok &= check("Корректные свечи проходят проверку", passed)

    bad_cases = [
        ("Open = 0", 1, (0, 105, 95, 102), "Open", "строго больше 0"),
        ("Close < 0", 2, (100, 105, 95, -1), "Close", "строго больше 0"),
        ("High < Close", 1, (100, 101, 95, 102), "High", "меньше Close"),
        ("High < Open", 2, (103, 102, 95, 100), "High", "меньше Open"),
        ("Low > Open", 1, (100, 105, 101, 102), "Low", "больше Open"),
        ("Low > Close", 2, (100, 105, 103, 102), "Low", "больше Close"),
        ("High < Low", 1, (100, 90, 95, 92), "High", "меньше Low"),
        ("NaN", 1, (100, float("nan"), 95, 102), "High", "не число"),
    ]

    for name, position, bad_row, word, reason in bad_cases:
        rows = list(good)
        rows[position] = bad_row

        try:
            validate_ohlc(frame(rows))
            message = ""
        except ValueError as error:
            message = str(error)

        ok &= check(
            f"Ошибка найдена: {name} (свеча №{position})",
            f"№{position}" in message
            and word in message
            and reason in message,
            message.replace("\n", " | ")[:140] or "ошибки нет",
        )

    # Ошибка должна останавливать add_indicators (до расчёта индикаторов).
    rows = [(100 + i, 101 + i, 99 + i, 100.5 + i) for i in range(80)]
    rows[40] = (140, 139, 138, 141)

    try:
        add_indicators(frame(rows))
        stopped = False
    except ValueError as error:
        stopped = "№40" in str(error)

    ok &= check(
        "add_indicators останавливается на некорректных данных",
        stopped,
    )

    return ok


def test_adx_boundary():
    print("\nГраница ADX (минимум свечей):")

    ok = True

    rng = np.random.default_rng(3)
    n_total = 60
    close = 100 + np.cumsum(rng.normal(0, 1, n_total))
    high = close + rng.uniform(0.2, 1.0, n_total)
    low = close - rng.uniform(0.2, 1.0, n_total)

    def part(n):
        return (
            pd.Series(high[:n]),
            pd.Series(low[:n]),
            pd.Series(close[:n]),
        )

    def matches_reference(n):
        h, l, c = part(n)
        frame = calculate_adx(h, l, c)
        ref = reference_adx(h.tolist(), l.tolist(), c.tolist())

        return all(
            arrays_match(frame[name].to_numpy(), values)
            for name, values in zip(
                ["PLUS_DI", "MINUS_DI", "DX", "ADX"], ref
            )
        )

    # 28 свечей: ADX уже есть и только на индексе 27.
    h, l, c = part(28)
    frame = calculate_adx(h, l, c)
    valid = frame["ADX"].dropna()
    ok &= check(
        "28 свечей: первый (и единственный) ADX на индексе 27",
        len(valid) == 1 and int(valid.index[0]) == 27,
        f"значений ADX: {len(valid)}",
    )
    ok &= check(
        "28 свечей: DI, DX и ADX совпадают с независимой реализацией",
        matches_reference(28),
    )

    # 27 свечей: ADX ещё нет, но DX уже считается с индекса 14.
    h, l, c = part(27)
    frame = calculate_adx(h, l, c)
    ok &= check(
        "27 свечей: ADX отсутствует полностью",
        frame["ADX"].isna().all(),
        f"значений ADX: {int(frame['ADX'].notna().sum())}",
    )
    ok &= check(
        "27 свечей: DX считается с индекса 14 (раньше — пусто)",
        int(frame["DX"].first_valid_index()) == 14
        and frame["DX"].iloc[14:].notna().all(),
    )
    ok &= check(
        "27 свечей: значения совпадают с независимой реализацией",
        matches_reference(27),
    )

    # 29 свечей: два значения ADX (индексы 27 и 28).
    h, l, c = part(29)
    frame = calculate_adx(h, l, c)
    valid = frame["ADX"].dropna()
    ok &= check(
        "29 свечей: ADX на индексах 27 и 28",
        list(valid.index) == [27, 28] and matches_reference(29),
    )

    # Совсем короткие ряды не должны падать с ошибкой.
    h, l, c = part(14)
    frame = calculate_adx(h, l, c)
    ok &= check(
        "14 свечей: ошибки нет, все значения пусты",
        frame.isna().all().all(),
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

    if n < period + 1:
        return plus_di, minus_di, dx, adx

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

    if n >= 2 * period:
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


def scenario_costs(name):
    costs = SCENARIOS[name]
    return costs["fee"], costs["entry_slippage"], costs["exit_slippage"]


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
    fee, entry_slip, exit_slip = scenario_costs("NORMAL")

    consistent = True
    compared = 0

    for threshold in [None, 25]:
        full = run_backtest(df, threshold, fee, entry_slip, exit_slip)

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
            part = run_backtest(
                part_df, threshold, fee, entry_slip, exit_slip
            )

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

    # 3. Решение о входе не зависит от High/Low/Close свечи входа.
    unchanged = True
    checked = 0

    for threshold in [None, 25]:
        base = run_backtest(df, threshold, fee, entry_slip, exit_slip)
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
                    add_indicators(mod), threshold,
                    fee, entry_slip, exit_slip,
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


def run_self_tests(df):
    print("\n" + "=" * 75)
    print("АВТОТЕСТЫ")
    print("=" * 75)

    ok = True
    ok &= test_engine_rules()
    ok &= test_ohlc_validation()
    ok &= test_adx(df)
    ok &= test_adx_boundary()
    ok &= test_no_lookahead(df)

    print("\nИтог автотестов:", "ВСЕ ПРОЙДЕНЫ" if ok else "ЕСТЬ ОШИБКИ")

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
        f"проскальзывание входа {costs['entry_slippage'] * 100:.2f}%, "
        f"выхода {costs['exit_slippage'] * 100:.2f}%"
    )
    print("=" * 75)

    print("\nИтог (непрерывный тест, баланс не сбрасывался):")
    print(
        f"{'Стратегия':9}| {'Баланс':>8} | {'Чист.приб.':>10} | "
        f"{'Доходн.':>8} | {'DD закр.':>8} | {'DD~Low':>8} | "
        f"{'DD~H→L':>8} | {'Сделок':>6} | {'Отсеяно':>7}"
    )
    print("-" * 92)

    for name, metrics, _ in entries:
        print(
            f"{name:9}| "
            f"{metrics['balance']:8.2f} | "
            f"{metrics['net_profit']:+10.2f} | "
            f"{metrics['return_percent']:+7.1f}% | "
            f"{metrics['max_drawdown_closed']:7.1f}% | "
            f"~{metrics['max_drawdown_intrabar_estimate']:6.1f}% | "
            f"~{metrics['max_drawdown_intrabar_high_low_estimate']:6.1f}% | "
            f"{metrics['trades']:6d} | "
            f"{metrics['filtered']:7d}"
        )

    print("\nКачество сделок:")
    print(
        f"{'Стратегия':9}| {'Win%':>5} | {'PF':>5} | "
        f"{'Ср.приб.':>8} | {'Ср.убыт.':>8} | {'Expect.':>8} | "
        f"{'Exp.R':>6} | {'Худш.R':>6} | {'Дней':>5} | {'Серия-':>6}"
    )
    print("-" * 80)

    for name, metrics, _ in entries:
        print(
            f"{name:9}| "
            f"{metrics['win_rate']:5.1f} | "
            f"{format_pf(metrics['profit_factor']):>5} | "
            f"{metrics['average_win']:+8.3f} | "
            f"{metrics['average_loss']:+8.3f} | "
            f"{metrics['expectancy']:+8.3f} | "
            f"{metrics['expectancy_r']:+6.2f} | "
            f"{metrics['worst_r']:+6.2f} | "
            f"{metrics['average_days']:5.1f} | "
            f"{metrics['max_losing_streak']:6d}"
        )

    print("\nРасходы и доходность по частям (одна кривая equity):")
    print(
        f"{'Стратегия':9}| {'Комисс.':>7} | {'Скольж.вх':>9} | "
        f"{'Скольж.вых':>10} | {'До расх.':>8} | {'Часть 1':>8} | "
        f"{'Часть 2':>8} | {'Часть 3':>8}"
    )
    print("-" * 85)

    for name, metrics, equity in entries:
        parts = segment_returns(equity["equity"])
        part_text = " | ".join(f"{value:+7.1f}%" for value in parts)

        print(
            f"{name:9}| "
            f"{metrics['fees']:7.2f} | "
            f"{metrics['entry_slippage_cost']:9.2f} | "
            f"{metrics['exit_slippage_cost']:10.2f} | "
            f"{metrics['gross_before_costs']:+8.2f} | "
            f"{part_text}"
        )


def save_outputs(results_rows, trade_rows, equity_columns):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    pd.DataFrame(results_rows).to_csv(
        os.path.join(OUTPUT_DIR, "backtest_14_3_1_results.csv"),
        index=False,
    )

    pd.DataFrame(trade_rows).to_csv(
        os.path.join(OUTPUT_DIR, "backtest_14_3_1_trades.csv"),
        index=False,
    )

    equity_frame = pd.DataFrame(equity_columns)
    equity_frame.index.name = "timestamp"
    equity_frame.to_csv(
        os.path.join(OUTPUT_DIR, "backtest_14_3_1_equity.csv")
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
                "Автотесты не пройдены. Тест остановлен: "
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
                costs["entry_slippage"],
                costs["exit_slippage"],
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
    print("Бухгалтерские проверки пройдены для всех прогонов.")
    print("Файлы сохранены в папке:", OUTPUT_DIR)
    print("  backtest_14_3_1_results.csv — сводка")
    print("  backtest_14_3_1_trades.csv  — все сделки")
    print("  backtest_14_3_1_equity.csv  — equity на каждой свече")
    print("\nDD закр.  — просадка equity по закрытиям свечей (с учётом")
    print("            открытой позиции и расходов на её закрытие).")
    print("DD~Low    — ОЦЕНКА: от максимума по закрытиям до equity по Low.")
    print("DD~H→L    — ОЦЕНКА (осторожная): допускает, что внутри свечи цена")
    print("            сначала дошла до High, потом упала к Low. OHLC не")
    print("            показывает порядок движения цены, поэтому «~» значения")
    print("            приблизительные и НЕ являются точной просадкой.")
    print("Худш.R    — худшая сделка в долях планового риска (гэп даёт < -1).")
    print("Мало сделок = низкая статистическая надёжность выводов.")
    print(f"\nBACKTEST {VERSION} ЗАВЕРШЁН")
    print("Историческая симуляция. Реальные сделки не выполнялись.")
    print("Источник данных: OKX.")
    print("=" * 75)


if __name__ == "__main__":
    main()
