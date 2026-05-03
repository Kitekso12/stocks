import os
import pandas as pd
import numpy as np

# Silnik okienkowy
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates # Narzędzie do formatowania dat na wykresie

# Alpaca
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

# Scikit-Learn
from sklearn.ensemble import GradientBoostingRegressor # ZMIANA: Lepszy algorytm dla giełdy
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# 1. Konfiguracja
API_KEY = "TUTAJ_WPISZ_SWOJ_KLUCZ"
API_SECRET = "TUTAJ_WPISZ_SWOJ_SECRET"

Symbol = "NVDA"
Start_Date = "2023-01-01"
End_Date = "2026-04-24"

# 2. Pobranie danych
client = StockHistoricalDataClient(API_KEY, API_SECRET)
request_params = StockBarsRequest(
    symbol_or_symbols=Symbol, timeframe=TimeFrame.Day,
    start=Start_Date, end=End_Date, feed=DataFeed.IEX
)

print("Pobieranie i formatowanie danych...")
bars = client.get_stock_bars(request_params)
df = bars.df.reset_index()
df = df[df["symbol"] == Symbol]

# Ustawienie prawdziwych dat zamiast numerów wierszy
df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None) # Usuwamy strefę czasową dla czystości
df.set_index("timestamp", inplace=True)

# 3. ZAAWANSOWANA INŻYNIERIA CECH (Zmuszamy model do myślenia)
print("Generowanie nowych wskaźników...")
df["return"] = df["close"].pct_change() # Dzisiejsza zmiana %

# Pamięć historyczna (Lagi) - co działo się 1, 2 i 3 dni temu?
df["lag_1_return"] = df["return"].shift(1)
df["lag_2_return"] = df["return"].shift(2)
df["lag_3_return"] = df["return"].shift(3)

# Zmienność i średnie
df["volatility_5d"] = df["return"].rolling(5).std()
df["ma_5_vs_close"] = df["close"].rolling(5).mean() / df["close"] # Stosunek ceny do średniej
df["ma_20_vs_close"] = df["close"].rolling(20).mean() / df["close"]

# 4. NOWY CEL: Przewidujemy JUTRZEJSZY ZYSK/STRATĘ (%), a nie cenę!
df["target_return"] = df["return"].shift(-1) 
df = df.dropna()

# 5. Podział na Pytania (X) i Odpowiedzi (y)
features = [
    "return", "lag_1_return", "lag_2_return", "lag_3_return", 
    "volatility_5d", "ma_5_vs_close", "ma_20_vs_close", "volume"
]
X = df[features]
y = df["target_return"] # Uczymy się przewidywać ZMIANĘ PROCENTOWĄ

# Dzielimy chronologicznie
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# 6. Trening mocniejszego algorytmu (Gradient Boosting)
print("Trenowanie modelu (Gradient Boosting)...")
# Używamy algorytmu, który uczy się na własnych błędach krok po kroku
model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)
model.fit(X_train, y_train)

# 7. Egzamin - Przewidujemy zmianę %
predicted_returns = model.predict(X_test)

# 8. Tłumaczenie procentów z powrotem na Dolary (dla wykresu)
# Aby uzyskać przewidzianą cenę na dzień T, bierzemy PRAWDZIWĄ cenę z dnia T-1 i mnożymy przez przewidziany zwrot
actual_prices = df.loc[X_test.index, "close"]
previous_days_prices = df["close"].shift(1).loc[X_test.index] 

predicted_prices_usd = previous_days_prices * (1 + predicted_returns)

mae_usd = mean_absolute_error(actual_prices, predicted_prices_usd)
print(f"Średni błąd (MAE): ${mae_usd:.2f}")

# 9. Co jutro na giełdzie?
latest_features = X.iloc[-1:].values
latest_actual_price = df["close"].iloc[-1]
pred_tomorrow_return = model.predict(latest_features)[0]
pred_tomorrow_price = latest_actual_price * (1 + pred_tomorrow_return)

print(f"\n---> Przewidywana zmiana % na jutro: {(pred_tomorrow_return * 100):.2f}%")
print(f"---> Przewidywana cena na jutro: ${pred_tomorrow_price:.2f} <---")

# 10. Nowy, lepszy wykres
plt.figure(figsize=(14, 7))
plt.plot(actual_prices.index, actual_prices.values, label="Rzeczywiste Ceny", color="blue", linewidth=1.5)
plt.plot(actual_prices.index, predicted_prices_usd, label="Przewidywania AI (Oparte o %)", color="orange", linestyle="--")

plt.title(f"Przewidywanie cen akcji {Symbol} (Zmodernizowany Model)")
plt.xlabel("Data")
plt.ylabel("Cena ($)")

# Formatowanie dat na osi X
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=2)) # Pokazuj co 2 miesiące
plt.gcf().autofmt_xdate() # Pod kątem, żeby się zmieściły

plt.legend()
plt.grid(True)
print("\n[INFO] W nowym oknie użyj ikony 'Lupy' (powiększenie) lub 'Krzyżyka' (przesuwanie), aby analizować wykres!")
plt.show()