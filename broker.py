
import json
from pathlib import Path
from datetime import datetime, timezone

from config import INITIAL_BALANCE, RISK_PER_TRADE

DATA_DIR = Path("data")
STATE_FILE = DATA_DIR / "portfolio.json"

FEE_RATE = 0.001
STOP_LOSS = 0.03
TAKE_PROFIT = 0.06


def load_state():
    DATA_DIR.mkdir(exist_ok=True)

    if STATE_FILE.exists():
        with open(STATE_FILE, "r") as file:
            return json.load(file)

    state = {
        "balance": INITIAL_BALANCE,
        "positions": {},
        "trades": []
    }
    save_state(state)
    return state


def save_state(state):
    DATA_DIR.mkdir(exist_ok=True)

    with open(STATE_FILE, "w") as file:
        json.dump(state, file, indent=4)


def close_position(state, symbol, price, reason):
    position = state["positions"].get(symbol)

    if not position:
        return None

    quantity = position["quantity"]
    gross = quantity * price
    fee = gross * FEE_RATE
    proceeds = gross - fee

    state["balance"] += proceeds

    profit = (
        proceeds
        - position["entry_cost"]
    )

    state["trades"].append({
        "time": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "action": "SELL",
        "reason": reason,
        "price": price,
        "quantity": quantity,
        "fee": fee,
        "profit": profit
    })

    del state["positions"][symbol]
    save_state(state)

    return f"{symbol}: закрытие ({reason}), P/L: {profit:.2f} USDT"


def check_risk_limits(symbol, price):
    state = load_state()
    position = state["positions"].get(symbol)

    if not position:
        return None

    entry = position["entry_price"]

    if price <= entry * (1 - STOP_LOSS):
        return close_position(state, symbol, price, "STOP-LOSS")

    if price >= entry * (1 + TAKE_PROFIT):
        return close_position(state, symbol, price, "TAKE-PROFIT")

    return None


def execute_signal(symbol, signal, price):
    if price <= 0:
        return "Некорректная цена"

    state = load_state()
    position = state["positions"].get(symbol)

    if position:
        risk_result = check_risk_limits(symbol, price)

        if risk_result:
            return risk_result

    if signal == "BUY":

        if position:
            return f"{symbol}: позиция уже открыта"

        risk_amount = state["balance"] * RISK_PER_TRADE
        stop_distance = price * STOP_LOSS

        quantity = risk_amount / stop_distance
        investment = quantity * price
        fee = investment * FEE_RATE
        total_cost = investment + fee

        if total_cost > state["balance"]:
            return f"{symbol}: недостаточно виртуальных средств"

        state["balance"] -= total_cost

        state["positions"][symbol] = {
            "entry_price": price,
            "quantity": quantity,
            "entry_cost": total_cost,
            "stop_loss": price * (1 - STOP_LOSS),
            "take_profit": price * (1 + TAKE_PROFIT)
        }

        state["trades"].append({
            "time": datetime.now(timezone.utc).isoformat(),
            "symbol": symbol,
            "action": "BUY",
            "price": price,
            "quantity": quantity,
            "fee": fee
        })

        save_state(state)

        return (
            f"Виртуальная покупка {symbol}: {price}. "
            f"SL: {price * (1 - STOP_LOSS):.4f}, "
            f"TP: {price * (1 + TAKE_PROFIT):.4f}"
        )

    elif signal == "SELL":

        if not position:
            return f"{symbol}: нет открытой позиции"

        result = close_position(state, symbol, price, "SIGNAL")
        return result or "Нет позиции"

    return f"{symbol}: ожидание (HOLD)"


def get_portfolio():
    state = load_state()

    return {
        "balance": state["balance"],
        "positions": state["positions"],
        "trades": state["trades"]
    }
