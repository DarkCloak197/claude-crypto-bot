
import json
from pathlib import Path
from datetime import datetime, timezone

from config import INITIAL_BALANCE

DATA_DIR = Path("data")
STATE_FILE = DATA_DIR / "portfolio.json"

FEE_RATE = 0.001       # 0.1% виртуальная комиссия
TRADE_SIZE = 0.10      # 10% свободного баланса на сделку


def load_state():
    DATA_DIR.mkdir(exist_ok=True)

    if STATE_FILE.exists():
        with open(STATE_FILE, "r") as file:
            return json.load(file)

    return {
        "balance": INITIAL_BALANCE,
        "positions": {},
        "trades": []
    }


def save_state(state):
    DATA_DIR.mkdir(exist_ok=True)

    with open(STATE_FILE, "w") as file:
        json.dump(state, file, indent=4)


def execute_signal(symbol, signal, price):
    if price <= 0:
        return "Некорректная цена"

    state = load_state()
    position = state["positions"].get(symbol)

    if signal == "BUY":

        if position:
            return f"{symbol}: позиция уже открыта"

        investment = state["balance"] * TRADE_SIZE

        if investment <= 0:
            return "Недостаточно виртуальных средств"

        fee = investment * FEE_RATE
        quantity = (investment - fee) / price

        state["balance"] -= investment

        state["positions"][symbol] = {
            "entry_price": price,
            "quantity": quantity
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
        return f"Виртуальная покупка {symbol}: {price}"

    elif signal == "SELL":

        if not position:
            return f"{symbol}: нет открытой позиции"

        quantity = position["quantity"]
        gross = quantity * price
        fee = gross * FEE_RATE
        proceeds = gross - fee

        state["balance"] += proceeds

        profit = (
            proceeds
            - quantity * position["entry_price"]
        )

        state["trades"].append({
            "time": datetime.now(timezone.utc).isoformat(),
            "symbol": symbol,
            "action": "SELL",
            "price": price,
            "quantity": quantity,
            "fee": fee,
            "profit": profit
        })

        del state["positions"][symbol]

        save_state(state)

        return f"Виртуальная продажа {symbol}. P/L: {profit:.2f} USDT"

    return f"{symbol}: ожидание (HOLD)"


def get_portfolio():
    state = load_state()

    return {
        "balance": state["balance"],
        "positions": state["positions"],
        "trades": state["trades"]
    }
