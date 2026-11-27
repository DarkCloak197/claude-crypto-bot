
from data import get_all_market_data
from indicators import calculate_indicators
from strategy import generate_signal
from broker import execute_signal, get_portfolio


def main():
    print("=" * 40)
    print("CLAUDE CRYPTO BOT")
    print("PAPER TRADING MODE")
    print("=" * 40)

    market_data = get_all_market_data()

    for symbol, df in market_data.items():
        try:
            # Используем только закрытые дневные свечи
            if len(df) < 61:
                print(f"{symbol}: недостаточно данных")
                continue

            df = df.iloc[:-1].copy()

            df = calculate_indicators(df)

            signal = generate_signal(df)

            last = df.iloc[-1]
            price = float(last["close"])

            result = execute_signal(
                symbol,
                signal,
                price
            )

            print(f"\nМонета: {symbol}")
            print(f"Цена: {price:.4f}")
            print(f"Сигнал: {signal}")
            print(result)

        except Exception as error:
            print(f"Ошибка обработки {symbol}: {error}")

    portfolio = get_portfolio()

    print("\n" + "=" * 40)
    print("ВИРТУАЛЬНЫЙ ПОРТФЕЛЬ")
    print(f"Свободный баланс: {portfolio['balance']:.2f} USDT")
    print(f"Открытых позиций: {len(portfolio['positions'])}")
    print(f"Всего записей сделок: {len(portfolio['trades'])}")
    print("=" * 40)


if __name__ == "__main__":
    main()
